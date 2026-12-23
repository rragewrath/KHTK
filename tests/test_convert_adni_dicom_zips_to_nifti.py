from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_fake_dcm2niix_runner(
    *,
    emit_warning: bool = False,
    emit_multiple: bool = False,
    emit_nan: bool = False,
    fail_ids: set[str] | None = None,
    calls: list[str] | None = None,
):
    """Return a fake subprocess runner matching dcm2niix CLI invocation."""
    fail_ids = fail_ids or set()

    def _runner(cmd: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        out_dir = Path(cmd[cmd.index("-o") + 1])
        dicom_dir = Path(cmd[-1])
        # Infer image_id from parent temp dir name or dicom folder
        image_id = dicom_dir.parent.name
        if calls is not None:
            calls.append(image_id)

        if image_id in fail_ids:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=2,
                stdout="",
                stderr="Error: invalid DICOM stream",
            )

        data = np.arange(8 * 10 * 12, dtype=np.int16).reshape((8, 10, 12))
        if emit_nan:
            data = data.astype(np.float32)
            data[0, 0, 0] = np.nan
        affine = np.eye(4, dtype=np.float64)
        img = nib.Nifti1Image(data, affine)
        nib.save(img, str(out_dir / "volume.nii.gz"))
        (out_dir / "volume.json").write_text(
            json.dumps({"Modality": "MR", "SeriesDescription": "MPRAGE"}),
            encoding="utf-8",
        )
        if emit_multiple:
            nib.save(img, str(out_dir / "volume_Eq_1.nii.gz"))
            (out_dir / "volume_Eq_1.json").write_text(
                json.dumps({"Modality": "MR"}),
                encoding="utf-8",
            )

        stdout = "Chris Rorden's dcm2niiX version v1.0.20261029\n"
        if emit_warning:
            stdout += "Warning: Patient Position (0018,5100) not specified (issue 642).\n"
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=stdout,
            stderr="",
        )

    return _runner


def _write_fake_dcm(zf: zipfile.ZipFile, arcname: str, payload: bytes = b"DICM_FAKE") -> None:
    # Write a minimal 132+ byte DICOM-like blob with DICM magic at offset 128
    blob = (b"\x00" * 128) + b"DICM" + payload
    zf.writestr(arcname, blob)


class TestConvertAdniDicomZipsToNifti(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.zip_dir = self.root / "zips"
        self.zip_dir.mkdir()
        self.out_dir = self.root / "nifti_out"
        self.manifest_csv = self.root / "priority_308.csv"
        self.conv_csv = self.root / "conversion_manifest.csv"
        self.summary_json = self.root / "conversion_summary.json"

        with self.manifest_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["image_id", "subject_id", "series_id"],
            )
            writer.writeheader()
            writer.writerow({"image_id": "858854", "subject_id": "941_S_4187", "series_id": "570532"})
            writer.writerow({"image_id": "863643", "subject_id": "003_S_4354", "series_id": "574597"})
            writer.writerow({"image_id": "872882", "subject_id": "041_S_4051", "series_id": "582306"})

        # Create two ZIP parts containing 2 of the 3 manifest images plus 1 extra non-manifest image
        zip1 = self.zip_dir / "ADNI_part1.zip"
        with zipfile.ZipFile(zip1, "w") as zf:
            _write_fake_dcm(zf, "ADNI/941_S_4187/MPRAGE/2017-06-05/I858854/slice_001.dcm")
            _write_fake_dcm(zf, "ADNI/941_S_4187/MPRAGE/2017-06-05/I858854/slice_002.dcm")
            zf.writestr("ADNI/941_S_4187/MPRAGE/2017-06-05/I858854/meta.xml", "<meta/>")
            zf.writestr("__MACOSX/ADNI/941_S_4187/._slice_001.dcm", b"junk")

        zip2 = self.zip_dir / "ADNI_part2.zip"
        with zipfile.ZipFile(zip2, "w") as zf:
            _write_fake_dcm(zf, "ADNI/003_S_4354/MPRAGE/2017-06-13/I863643/slice_001.dcm")
            _write_fake_dcm(zf, "ADNI/999_S_0001/MPRAGE/2018-01-01/I999999/slice_001.dcm")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_index_zips_groups_dicoms_by_numeric_image_id_across_parts(self) -> None:
        from scripts.preprocessing.convert_adni_dicom_zips_to_nifti import (
            index_dicom_zips,
        )

        index = index_dicom_zips([self.zip_dir])
        self.assertEqual(set(index.keys()), {"858854", "863643", "999999"})
        self.assertEqual(len(index["858854"]), 2)
        self.assertEqual(len(index["863643"]), 1)

    def test_convert_manifest_subset_validates_outputs_and_writes_manifest(self) -> None:
        from scripts.preprocessing.convert_adni_dicom_zips_to_nifti import (
            CONVERSION_MANIFEST_COLUMNS,
            convert_zips_to_nifti,
        )

        calls: list[str] = []
        summary = convert_zips_to_nifti(
            zip_inputs=[self.zip_dir],
            output_dir=self.out_dir,
            manifest_path=self.manifest_csv,
            conversion_manifest_path=self.conv_csv,
            summary_json_path=self.summary_json,
            dcm2niix_bin="dcm2niix",
            workers=2,
            subprocess_runner=_make_fake_dcm2niix_runner(emit_warning=True, calls=calls),
        )

        # Only 2 manifest IDs exist in the zips; 872882 is missing; 999999 is excluded by manifest
        self.assertEqual(sorted(calls), ["858854", "863643"])
        self.assertTrue((self.out_dir / "858854" / "volume.nii.gz").is_file())
        self.assertTrue((self.out_dir / "858854" / "volume.json").is_file())
        self.assertTrue((self.out_dir / "863643" / "volume.nii.gz").is_file())
        self.assertFalse((self.out_dir / "999999").exists())

        with self.conv_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
            fieldnames = list(rows[0].keys())

        self.assertEqual(fieldnames, list(CONVERSION_MANIFEST_COLUMNS))
        by_id = {r["image_id"]: r for r in rows}
        self.assertEqual(set(by_id.keys()), {"858854", "863643", "872882"})
        self.assertEqual(by_id["858854"]["conversion_status"], "CONVERTED")
        self.assertEqual(by_id["858854"]["validation_status"], "PASS")
        self.assertEqual(by_id["858854"]["orientation"], "RAS")
        self.assertEqual(by_id["858854"]["nifti_dimensions"], "8x10x12")
        self.assertEqual(by_id["858854"]["warning_count"], "1")
        self.assertIn("Patient Position", by_id["858854"]["warning_summary"])
        self.assertEqual(len(by_id["858854"]["output_sha256"]), 64)
        self.assertEqual(by_id["872882"]["conversion_status"], "MISSING_IN_ZIP")

        # Summary JSON must be anonymized (no subject_id or image_id leaks)
        summary_text = self.summary_json.read_text(encoding="utf-8")
        self.assertNotIn("941_S_4187", summary_text)
        self.assertNotIn("858854", summary_text)
        self.assertEqual(summary["converted_pass"], 2)
        self.assertEqual(summary["missing_in_zip"], 1)

    def test_resume_skips_already_valid_nifti_without_rerunning_dcm2niix(self) -> None:
        from scripts.preprocessing.convert_adni_dicom_zips_to_nifti import (
            convert_zips_to_nifti,
        )

        first_calls: list[str] = []
        convert_zips_to_nifti(
            zip_inputs=[self.zip_dir],
            output_dir=self.out_dir,
            manifest_path=self.manifest_csv,
            conversion_manifest_path=self.conv_csv,
            summary_json_path=self.summary_json,
            dcm2niix_bin="dcm2niix",
            workers=1,
            subprocess_runner=_make_fake_dcm2niix_runner(calls=first_calls),
        )
        self.assertEqual(len(first_calls), 2)

        second_calls: list[str] = []
        summary = convert_zips_to_nifti(
            zip_inputs=[self.zip_dir],
            output_dir=self.out_dir,
            manifest_path=self.manifest_csv,
            conversion_manifest_path=self.conv_csv,
            summary_json_path=self.summary_json,
            dcm2niix_bin="dcm2niix",
            workers=1,
            overwrite=False,
            subprocess_runner=_make_fake_dcm2niix_runner(calls=second_calls),
        )
        self.assertEqual(second_calls, [])
        self.assertEqual(summary["skipped_existing"], 2)

    def test_multiple_volumes_or_nan_fail_closed_without_leaving_partial_outputs(self) -> None:
        from scripts.preprocessing.convert_adni_dicom_zips_to_nifti import (
            convert_zips_to_nifti,
        )

        summary_multi = convert_zips_to_nifti(
            zip_inputs=[self.zip_dir],
            output_dir=self.out_dir,
            manifest_path=self.manifest_csv,
            conversion_manifest_path=self.conv_csv,
            summary_json_path=self.summary_json,
            dcm2niix_bin="dcm2niix",
            workers=1,
            subprocess_runner=_make_fake_dcm2niix_runner(emit_multiple=True),
        )
        self.assertEqual(summary_multi["failed"], 2)
        self.assertFalse((self.out_dir / "858854" / "volume.nii.gz").exists())

        summary_nan = convert_zips_to_nifti(
            zip_inputs=[self.zip_dir],
            output_dir=self.out_dir,
            manifest_path=self.manifest_csv,
            conversion_manifest_path=self.conv_csv,
            summary_json_path=self.summary_json,
            dcm2niix_bin="dcm2niix",
            workers=1,
            subprocess_runner=_make_fake_dcm2niix_runner(emit_nan=True),
        )
        self.assertEqual(summary_nan["failed"], 2)
        self.assertFalse((self.out_dir / "858854" / "volume.nii.gz").exists())

    def test_dry_run_does_not_extract_or_invoke_dcm2niix(self) -> None:
        from scripts.preprocessing.convert_adni_dicom_zips_to_nifti import (
            convert_zips_to_nifti,
        )

        calls: list[str] = []
        summary = convert_zips_to_nifti(
            zip_inputs=[self.zip_dir],
            output_dir=self.out_dir,
            manifest_path=self.manifest_csv,
            conversion_manifest_path=self.conv_csv,
            summary_json_path=self.summary_json,
            dcm2niix_bin="dcm2niix",
            dry_run=True,
            subprocess_runner=_make_fake_dcm2niix_runner(calls=calls),
        )
        self.assertEqual(calls, [])
        self.assertFalse(self.out_dir.exists())
        self.assertEqual(summary["found_in_zip"], 2)
        self.assertEqual(summary["missing_in_zip"], 1)


if __name__ == "__main__":
    unittest.main()
