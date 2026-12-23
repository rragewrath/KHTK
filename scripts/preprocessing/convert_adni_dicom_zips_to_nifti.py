#!/usr/bin/env python3
"""Convert LONI IDA ADNI DICOM ZIP archives into canonical NIfTI + JSON pairs via dcm2niix.

Designed for converting the remaining priority longitudinal MCI candidate scans
(default manifest: ``data/manifests/master/priority_308_longitudinal_mci_manifest.csv``)
directly from one or more LONI IDA ``.zip`` archives without unpacking the entire
archive set onto disk at once.

Canonical output layout (matching ``portable_pipeline.py`` and ``mri_batch_executor.py``):
    <output_dir>/<image_id>/volume.nii.gz
    <output_dir>/<image_id>/volume.json

Key properties:
- Indexes all ``.zip`` files (or directories of ``.zip`` files) by numeric ``image_id``.
- Extracts each ``image_id`` into a short temporary directory (avoiding Windows MAX_PATH
  issues and zip-slip), runs ``dcm2niix``, validates the 3D NIfTI + BIDS JSON sidecar,
  atomically moves verified outputs into ``<output_dir>/<image_id>/``, and cleans up temp.
- Supports safe resume (skips already-valid ``volume.nii.gz`` + ``volume.json`` pairs),
  parallel workers, dry-run inventory checks, and optional DICOM retention.
- Writes a 17-column conversion manifest CSV compatible with
  ``ADNI3_baseline_MRI_conversion_manifest_v2.csv`` plus an anonymized aggregate
  ``conversion_summary.json`` (zero participant or image identifiers).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import nibabel as nib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_PATH = (
    REPO_ROOT / "data" / "manifests" / "master" / "priority_308_longitudinal_mci_manifest.csv"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "mri" / "nifti" / "ADNI3_PRIORITY_308"
DEFAULT_CONVERSION_MANIFEST = (
    REPO_ROOT / "results" / "conversion" / "ADNI3_priority_308_conversion_manifest.csv"
)
DEFAULT_SUMMARY_JSON = (
    REPO_ROOT / "results" / "conversion" / "ADNI3_priority_308_conversion_summary.json"
)
MANIFEST_SCHEMA_VERSION = "ADNI3_PRIORITY_308_CONVERSION_V1"

CONVERSION_MANIFEST_COLUMNS: tuple[str, ...] = (
    "subject_id",
    "image_id",
    "series_id",
    "source_dicom_file_count",
    "number_of_frames",
    "conversion_status",
    "nifti_path",
    "json_path",
    "nifti_dimensions",
    "voxel_spacing",
    "orientation",
    "validation_status",
    "warning_summary",
    "output_sha256",
    "warning_count",
    "validation_details",
    "manifest_schema_version",
)

_IMAGE_DIR_RE = re.compile(r"^[Ii](\d{4,})$")
_NUMERIC_DIR_RE = re.compile(r"^(\d{5,})$")
_IMAGE_FILE_RE = re.compile(r"_[Ii](\d{4,})(?:\.[^./\\]+)?$")
_IGNORED_EXTENSIONS = {
    ".xml",
    ".csv",
    ".txt",
    ".json",
    ".pdf",
    ".md",
    ".html",
    ".htm",
    ".png",
    ".jpg",
    ".jpeg",
    ".nii",
    ".gz",
    ".zip",
    ".ds_store",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_image_id(raw: str) -> str:
    cleaned = str(raw).strip()
    if cleaned.startswith(("I", "i")) and cleaned[1:].isdigit():
        return cleaned[1:]
    return cleaned


def _extract_image_id_from_member(member_name: str) -> str | None:
    """Extract numeric ADNI image_id from a ZIP member path."""
    parts = [p for p in member_name.replace("\\", "/").split("/") if p]
    if not parts:
        return None
    if any(p == "__MACOSX" or p.startswith("._") for p in parts):
        return None

    filename = parts[-1]
    ext = Path(filename).suffix.lower()
    if ext in _IGNORED_EXTENSIONS or filename.lower() in {"thumbs.db", ".ds_store"}:
        return None

    # 1. Standard LONI IDA layout: .../I<image_id>/<file>.dcm
    for segment in reversed(parts[:-1]):
        match = _IMAGE_DIR_RE.match(segment)
        if match:
            return match.group(1)

    # 2. Numeric folder name immediately containing DICOMs
    for segment in reversed(parts[:-1]):
        match = _NUMERIC_DIR_RE.match(segment)
        if match:
            return match.group(1)

    # 3. Fallback: ADNI DICOM filename ending with _I<image_id>.dcm
    match = _IMAGE_FILE_RE.search(filename)
    if match:
        return match.group(1)

    return None


def resolve_zip_paths(zip_inputs: Iterable[Path | str]) -> list[Path]:
    """Expand file/directory inputs into a sorted deduplicated list of .zip paths."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in zip_inputs:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"ZIP input path does not exist: {path}")
        if path.is_file():
            if path.suffix.lower() != ".zip":
                raise ValueError(f"Expected a .zip file, got: {path}")
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
        elif path.is_dir():
            for zp in sorted(path.rglob("*.zip")):
                resolved = zp.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)
        else:
            raise ValueError(f"Unsupported ZIP input path: {path}")

    if not found:
        raise FileNotFoundError("No .zip files found in the provided --zips inputs.")
    return found


def index_dicom_zips(zip_inputs: Iterable[Path | str]) -> dict[str, list[tuple[Path, str]]]:
    """Index candidate DICOM ZIP members grouped by numeric image_id."""
    zip_paths = resolve_zip_paths(zip_inputs)
    index: dict[str, list[tuple[Path, str]]] = defaultdict(list)

    for zp in zip_paths:
        with zipfile.ZipFile(zp, "r") as zf:
            for info in zf.infolist():
                if info.is_dir() or info.file_size <= 0:
                    continue
                image_id = _extract_image_id_from_member(info.filename)
                if image_id is not None:
                    index[image_id].append((zp, info.filename))

    return dict(index)


def load_manifest_targets(manifest_path: Path) -> list[dict[str, str]]:
    """Load target image_ids (and optional subject_id/series_id) from CSV or TXT."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    if manifest_path.suffix.lower() == ".txt":
        raw = manifest_path.read_text(encoding="utf-8-sig")
        tokens = [t.strip() for t in re.split(r"[\s,]+", raw) if t.strip()]
        seen: set[str] = set()
        targets: list[dict[str, str]] = []
        for tok in tokens:
            img_id = _normalize_image_id(tok)
            if img_id and img_id not in seen:
                seen.add(img_id)
                targets.append({"image_id": img_id, "subject_id": "", "series_id": ""})
        return targets

    targets = []
    seen = set()
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "image_id" not in reader.fieldnames:
            raise ValueError(
                f"Manifest CSV must contain an 'image_id' column: {manifest_path}"
            )
        for row in reader:
            img_id = _normalize_image_id(row.get("image_id", ""))
            if not img_id or img_id in seen:
                continue
            seen.add(img_id)
            targets.append(
                {
                    "image_id": img_id,
                    "subject_id": str(row.get("subject_id", "")).strip(),
                    "series_id": str(row.get("series_id", "")).strip(),
                }
            )
    return targets


def _format_spacing(zooms: tuple[float, ...]) -> str:
    parts = []
    for z in zooms[:3]:
        if abs(z - round(z)) < 1e-3:
            parts.append(str(int(round(z))))
        else:
            parts.append(f"{z:.4g}")
    return "x".join(parts)


def validate_nifti_and_json(nifti_path: Path, json_path: Path) -> tuple[bool, dict[str, str]]:
    """Validate a converted 3D NIfTI volume and its BIDS JSON sidecar."""
    if not nifti_path.is_file() or nifti_path.stat().st_size == 0:
        return False, {"error": "Missing or empty NIfTI file."}
    if not json_path.is_file() or json_path.stat().st_size == 0:
        return False, {"error": "Missing or empty JSON sidecar."}

    try:
        sidecar = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(sidecar, dict):
            return False, {"error": "JSON sidecar root must be an object."}
    except Exception as exc:
        return False, {"error": f"Unreadable JSON sidecar: {exc}"}

    modality = str(sidecar.get("Modality", "")).strip()
    if modality and modality.upper() != "MR":
        return False, {"error": f"Unexpected JSON Modality={modality!r} (expected 'MR')."}

    try:
        img = nib.load(str(nifti_path))
        shape = tuple(int(v) for v in img.shape)
        if len(shape) != 3 or any(v <= 0 for v in shape):
            return False, {"error": f"Expected 3D NIfTI volume, got shape={shape}."}

        data = np.asanyarray(img.dataobj)
        if not np.all(np.isfinite(data)):
            return False, {"error": "NIfTI volume contains NaN or Inf voxels."}

        zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        if any(not np.isfinite(z) or z <= 0 for z in zooms):
            return False, {"error": f"Invalid voxel spacing: {zooms}."}

        affine = np.asarray(img.affine, dtype=np.float64)
        if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
            return False, {"error": "Invalid or non-finite affine matrix."}

        affine_det = float(np.linalg.det(affine[:3, :3]))
        if not np.isfinite(affine_det) or abs(affine_det) < 1e-8:
            return False, {"error": f"Singular affine matrix (det={affine_det})."}

        orientation = "".join(nib.aff2axcodes(affine))
        dtype_name = str(img.get_data_dtype())
        finite_voxels = int(data.size)
        sha256_hex = sha256_file(nifti_path)
    except Exception as exc:
        return False, {"error": f"Failed to load/validate NIfTI: {exc}"}

    details = (
        f"datatype={dtype_name} | finite_voxels={finite_voxels} | "
        f"orientation={orientation} | affine_det={affine_det:.6g} | "
        f"json_modality={modality or 'UNSPECIFIED'}"
    )
    return True, {
        "nifti_dimensions": "x".join(str(v) for v in shape),
        "voxel_spacing": _format_spacing(zooms),
        "orientation": orientation,
        "output_sha256": sha256_hex,
        "validation_details": details,
        "number_of_frames": str(sidecar.get("NumberOfFrames", "") or ""),
    }


def _parse_dcm2niix_warnings(stdout: str, stderr: str) -> list[str]:
    warnings: list[str] = []
    for line in f"{stdout}\n{stderr}".splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("warning"):
            warnings.append(stripped)
    return warnings


def _relative_display_path(path: Path, base: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _extract_members_to_dir(
    members: list[tuple[Path, str]],
    dest_dir: Path,
) -> int:
    """Extract DICOM members across one or more ZIPs into a flat directory."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[Path, list[str]] = defaultdict(list)
    for zp, member in members:
        grouped[zp].append(member)

    extracted = 0
    for zp, member_names in grouped.items():
        with zipfile.ZipFile(zp, "r") as zf:
            for member in member_names:
                safe_leaf = re.sub(r"[^A-Za-z0-9._-]", "_", Path(member).name)
                if not safe_leaf:
                    safe_leaf = "slice.dcm"
                out_file = dest_dir / f"{extracted:05d}_{safe_leaf}"
                with zf.open(member, "r") as src, out_file.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                extracted += 1
    return extracted


def _atomic_publish_pair(src_nii: Path, src_json: Path, dst_dir: Path) -> tuple[Path, Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp_nii = dst_dir / "volume.nii.gz.tmp"
    tmp_json = dst_dir / "volume.json.tmp"
    final_nii = dst_dir / "volume.nii.gz"
    final_json = dst_dir / "volume.json"

    shutil.copy2(src_nii, tmp_nii)
    shutil.copy2(src_json, tmp_json)
    os.replace(tmp_nii, final_nii)
    os.replace(tmp_json, final_json)
    return final_nii, final_json


def _make_manifest_row(
    *,
    target: dict[str, str],
    dicom_count: int,
    conversion_status: str,
    validation_status: str,
    nifti_path: str = "",
    json_path: str = "",
    nifti_dimensions: str = "",
    voxel_spacing: str = "",
    orientation: str = "",
    warning_summary: str = "None",
    output_sha256: str = "",
    warning_count: int = 0,
    validation_details: str = "",
    number_of_frames: str = "",
) -> dict[str, str]:
    return {
        "subject_id": target.get("subject_id", ""),
        "image_id": target["image_id"],
        "series_id": target.get("series_id", ""),
        "source_dicom_file_count": str(dicom_count),
        "number_of_frames": number_of_frames,
        "conversion_status": conversion_status,
        "nifti_path": nifti_path,
        "json_path": json_path,
        "nifti_dimensions": nifti_dimensions,
        "voxel_spacing": voxel_spacing,
        "orientation": orientation,
        "validation_status": validation_status,
        "warning_summary": warning_summary or "None",
        "output_sha256": output_sha256,
        "warning_count": str(warning_count),
        "validation_details": validation_details,
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
    }


def _process_one_image(
    *,
    target: dict[str, str],
    members: list[tuple[Path, str]] | None,
    output_dir: Path,
    dcm2niix_bin: str,
    overwrite: bool,
    timeout_sec: int,
    temp_root: Path | None,
    keep_dicom_dir: Path | None,
    subprocess_runner: Callable[..., subprocess.CompletedProcess[str]],
) -> tuple[str, dict[str, str]]:
    image_id = target["image_id"]
    case_out_dir = output_dir / image_id
    existing_nii = case_out_dir / "volume.nii.gz"
    existing_json = case_out_dir / "volume.json"
    dicom_count = len(members) if members else 0

    # Resume path: reuse already-verified output if present and not overwriting
    if not overwrite and existing_nii.is_file() and existing_json.is_file():
        ok, meta = validate_nifti_and_json(existing_nii, existing_json)
        if ok:
            return (
                "skipped_existing",
                _make_manifest_row(
                    target=target,
                    dicom_count=dicom_count,
                    conversion_status="CONVERTED",
                    validation_status="PASS",
                    nifti_path=_relative_display_path(existing_nii),
                    json_path=_relative_display_path(existing_json),
                    nifti_dimensions=meta["nifti_dimensions"],
                    voxel_spacing=meta["voxel_spacing"],
                    orientation=meta["orientation"],
                    warning_summary="None",
                    output_sha256=meta["output_sha256"],
                    warning_count=0,
                    validation_details=meta["validation_details"],
                    number_of_frames=meta["number_of_frames"],
                ),
            )

    if not members:
        return (
            "missing_in_zip",
            _make_manifest_row(
                target=target,
                dicom_count=0,
                conversion_status="MISSING_IN_ZIP",
                validation_status="NOT_CONVERTED",
                warning_summary="Image ID not found in provided ZIP archives.",
            ),
        )

    base_tmp = str(temp_root) if temp_root is not None else None
    if temp_root is not None:
        temp_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="adni_dcm_", dir=base_tmp) as work_str:
        work_root = Path(work_str) / image_id
        dicom_dir = work_root / "dicom"
        nifti_tmp_dir = work_root / "nifti"
        nifti_tmp_dir.mkdir(parents=True, exist_ok=True)

        extracted_count = _extract_members_to_dir(members, dicom_dir)

        if keep_dicom_dir is not None:
            saved_dcm_dir = keep_dicom_dir / image_id
            if saved_dcm_dir.exists() and overwrite:
                shutil.rmtree(saved_dcm_dir)
            if not saved_dcm_dir.exists():
                shutil.copytree(dicom_dir, saved_dcm_dir)

        cmd = [
            dcm2niix_bin,
            "-z",
            "y",
            "-b",
            "y",
            "-ba",
            "y",
            "-x",
            "n",
            "-f",
            "volume",
            "-o",
            str(nifti_tmp_dir),
            str(dicom_dir),
        ]

        try:
            proc = subprocess_runner(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return (
                "failed",
                _make_manifest_row(
                    target=target,
                    dicom_count=extracted_count,
                    conversion_status="FAILED_TIMEOUT",
                    validation_status="FAIL",
                    warning_summary=f"dcm2niix timed out after {timeout_sec}s.",
                ),
            )

        warnings = _parse_dcm2niix_warnings(proc.stdout or "", proc.stderr or "")
        warning_text = " | ".join(warnings) if warnings else "None"

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            err_msg = err_tail[-1] if err_tail else f"dcm2niix exited with code {proc.returncode}"
            return (
                "failed",
                _make_manifest_row(
                    target=target,
                    dicom_count=extracted_count,
                    conversion_status="FAILED_DCM2NIIX",
                    validation_status="FAIL",
                    warning_summary=err_msg,
                    warning_count=len(warnings),
                ),
            )

        nii_files = sorted(nifti_tmp_dir.glob("*.nii.gz"))
        if len(nii_files) != 1:
            names = ", ".join(p.name for p in nii_files) or "none"
            status = "FAILED_MULTIPLE_VOLUMES" if len(nii_files) > 1 else "FAILED_NO_OUTPUT"
            return (
                "failed",
                _make_manifest_row(
                    target=target,
                    dicom_count=extracted_count,
                    conversion_status=status,
                    validation_status="FAIL",
                    warning_summary=f"Expected exactly 1 .nii.gz output, found {len(nii_files)}: {names}",
                    warning_count=len(warnings),
                ),
            )

        src_nii = nii_files[0]
        src_json = src_nii.with_name(src_nii.name[:-7] + ".json")
        ok, meta = validate_nifti_and_json(src_nii, src_json)
        if not ok:
            return (
                "failed",
                _make_manifest_row(
                    target=target,
                    dicom_count=extracted_count,
                    conversion_status="FAILED_VALIDATION",
                    validation_status="FAIL",
                    warning_summary=meta.get("error", "Validation failed."),
                    warning_count=len(warnings),
                ),
            )

        final_nii, final_json = _atomic_publish_pair(src_nii, src_json, case_out_dir)

        return (
            "converted_pass",
            _make_manifest_row(
                target=target,
                dicom_count=extracted_count,
                conversion_status="CONVERTED",
                validation_status="PASS",
                nifti_path=_relative_display_path(final_nii),
                json_path=_relative_display_path(final_json),
                nifti_dimensions=meta["nifti_dimensions"],
                voxel_spacing=meta["voxel_spacing"],
                orientation=meta["orientation"],
                warning_summary=warning_text,
                output_sha256=meta["output_sha256"],
                warning_count=len(warnings),
                validation_details=meta["validation_details"],
                number_of_frames=meta["number_of_frames"],
            ),
        )


def resolve_dcm2niix_binary(explicit_path: str | None = None) -> str:
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return str(p)
        resolved = shutil.which(explicit_path)
        if resolved:
            return resolved
        raise FileNotFoundError(
            f"dcm2niix binary not found at '{explicit_path}'. "
            "Install dcm2niix or pass --dcm2niix <path/to/dcm2niix.exe>."
        )
    for candidate in ("dcm2niix", "dcm2niix.exe"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    raise FileNotFoundError(
        "dcm2niix not found on PATH. Install it (e.g. `winget install ChrisRorden.dcm2niix` "
        "or `conda install -c conda-forge dcm2niix` or `apt-get install dcm2niix`) "
        "or pass --dcm2niix <path>."
    )


def convert_zips_to_nifti(
    *,
    zip_inputs: Iterable[Path | str],
    output_dir: Path,
    manifest_path: Path | None = DEFAULT_MANIFEST_PATH,
    all_in_zips: bool = False,
    conversion_manifest_path: Path = DEFAULT_CONVERSION_MANIFEST,
    summary_json_path: Path = DEFAULT_SUMMARY_JSON,
    dcm2niix_bin: str | None = None,
    workers: int = 4,
    overwrite: bool = False,
    dry_run: bool = False,
    timeout_sec: int = 300,
    temp_root: Path | None = None,
    keep_dicom_dir: Path | None = None,
    subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Index DICOM ZIPs, convert target scans via dcm2niix, validate, and write reports."""
    zip_paths = resolve_zip_paths(zip_inputs)
    zip_index = index_dicom_zips(zip_paths)

    manifest_by_id: dict[str, dict[str, str]] = {}
    manifest_targets: list[dict[str, str]] = []
    if manifest_path is not None and manifest_path.is_file():
        manifest_targets = load_manifest_targets(manifest_path)
        manifest_by_id = {t["image_id"]: t for t in manifest_targets}
    elif not all_in_zips:
        raise FileNotFoundError(
            f"Manifest file not found: {manifest_path}. Provide --manifest or pass --all-in-zips."
        )

    if all_in_zips:
        targets = [
            manifest_by_id.get(img_id, {"image_id": img_id, "subject_id": "", "series_id": ""})
            for img_id in sorted(zip_index.keys(), key=lambda s: int(s) if s.isdigit() else s)
        ]
    else:
        targets = manifest_targets

    found_in_zip = sum(1 for t in targets if t["image_id"] in zip_index)
    missing_in_zip = len(targets) - found_in_zip
    extra_in_zip = len(set(zip_index.keys()) - {t["image_id"] for t in targets})

    if dry_run:
        summary: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "dry_run",
            "zip_file_count": len(zip_paths),
            "unique_image_ids_in_zips": len(zip_index),
            "target_count": len(targets),
            "found_in_zip": found_in_zip,
            "missing_in_zip": missing_in_zip,
            "extra_image_ids_in_zips_not_in_manifest": extra_in_zip,
            "converted_pass": 0,
            "skipped_existing": 0,
            "failed": 0,
            "with_warnings": 0,
        }
        if summary_json_path is not None:
            summary_json_path.parent.mkdir(parents=True, exist_ok=True)
            summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    if subprocess_runner is subprocess.run:
        resolved_bin = resolve_dcm2niix_binary(dcm2niix_bin)
    else:
        resolved_bin = dcm2niix_bin or "dcm2niix"

    output_dir.mkdir(parents=True, exist_ok=True)
    max_workers = max(1, int(workers))

    results_by_id: dict[str, tuple[str, dict[str, str]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(
                _process_one_image,
                target=t,
                members=zip_index.get(t["image_id"]),
                output_dir=output_dir,
                dcm2niix_bin=resolved_bin,
                overwrite=overwrite,
                timeout_sec=timeout_sec,
                temp_root=temp_root,
                keep_dicom_dir=keep_dicom_dir,
                subprocess_runner=subprocess_runner,
            ): t["image_id"]
            for t in targets
        }
        completed = 0
        total = len(targets)
        for fut in concurrent.futures.as_completed(future_map):
            img_id = future_map[fut]
            outcome, row = fut.result()
            results_by_id[img_id] = (outcome, row)
            completed += 1
            if completed % 25 == 0 or completed == total:
                print(f"[progress] {completed}/{total} processed", flush=True)

    ordered_rows = [results_by_id[t["image_id"]][1] for t in targets]
    outcomes = [results_by_id[t["image_id"]][0] for t in targets]

    conversion_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with conversion_manifest_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=list(CONVERSION_MANIFEST_COLUMNS),
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()
        writer.writerows(ordered_rows)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "convert",
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "zip_file_count": len(zip_paths),
        "unique_image_ids_in_zips": len(zip_index),
        "target_count": len(targets),
        "found_in_zip": found_in_zip,
        "missing_in_zip": outcomes.count("missing_in_zip"),
        "extra_image_ids_in_zips_not_in_manifest": extra_in_zip,
        "converted_pass": outcomes.count("converted_pass"),
        "skipped_existing": outcomes.count("skipped_existing"),
        "failed": outcomes.count("failed"),
        "with_warnings": sum(1 for r in ordered_rows if int(r["warning_count"] or 0) > 0),
    }

    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert LONI IDA ADNI DICOM ZIP archives into canonical "
            "<output_dir>/<image_id>/volume.nii.gz + volume.json pairs using dcm2niix."
        )
    )
    parser.add_argument(
        "--zips",
        nargs="+",
        required=True,
        help="One or more .zip files and/or directories containing .zip archives.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output NIfTI batch directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=(
            "Candidate manifest CSV (with image_id column) or LONI ID .txt list "
            f"(default: {DEFAULT_MANIFEST_PATH})."
        ),
    )
    parser.add_argument(
        "--all-in-zips",
        action="store_true",
        help="Convert every image_id found inside --zips instead of filtering to --manifest.",
    )
    parser.add_argument(
        "--conversion-manifest",
        type=Path,
        default=DEFAULT_CONVERSION_MANIFEST,
        help=f"Path to write the 17-column conversion manifest CSV (default: {DEFAULT_CONVERSION_MANIFEST}).",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=DEFAULT_SUMMARY_JSON,
        help=f"Path to write the anonymized aggregate summary JSON (default: {DEFAULT_SUMMARY_JSON}).",
    )
    parser.add_argument(
        "--dcm2niix",
        default=None,
        help="Path to dcm2niix executable (auto-detected from PATH if omitted).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel dcm2niix worker threads (default: 4).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-convert even if a valid volume.nii.gz + volume.json already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Index ZIPs and compare against --manifest without extracting or running dcm2niix.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Per-scan dcm2niix timeout in seconds (default: 300).",
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=None,
        help="Optional base temp directory for per-scan DICOM extraction.",
    )
    parser.add_argument(
        "--keep-dicom-dir",
        type=Path,
        default=None,
        help="Optional directory to preserve extracted DICOMs under <dir>/<image_id>/.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = convert_zips_to_nifti(
        zip_inputs=args.zips,
        output_dir=args.output_dir,
        manifest_path=args.manifest,
        all_in_zips=args.all_in_zips,
        conversion_manifest_path=args.conversion_manifest,
        summary_json_path=args.summary_json,
        dcm2niix_bin=args.dcm2niix,
        workers=args.workers,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        timeout_sec=args.timeout,
        temp_root=args.temp_dir,
        keep_dicom_dir=args.keep_dicom_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("failed", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
