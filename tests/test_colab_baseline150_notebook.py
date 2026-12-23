"""Verification tests for notebooks/colab_baseline150_preprocessing.ipynb."""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

from scripts.validation.compare_reference_outputs import (
    compare_binary_masks,
    compare_embeddings,
    compare_float_volumes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_baseline150_preprocessing.ipynb"


def _load_code_cells() -> list[str]:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    return ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]


def _extract_functions(cell_source: str, func_names: tuple[str, ...]) -> dict[str, Any]:
    """Extract only specified top-level FunctionDef objects from a notebook cell via AST."""
    tree = ast.parse(cell_source)
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in func_names
    ]
    missing = set(func_names) - {n.name for n in selected}
    if missing:
        raise AssertionError(f"Functions missing from cell: {sorted(missing)}")

    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    from datetime import datetime, timezone

    ns: dict[str, Any] = {
        "Any": Any,
        "Path": Path,
        "datetime": datetime,
        "timezone": timezone,
        "json": json,
        "nib": nib,
        "np": np,
        "os": os,
        "pd": pd,
        "re": re,
        "shutil": shutil,
        "compare_binary_masks": compare_binary_masks,
        "compare_float_volumes": compare_float_volumes,
        "compare_embeddings": compare_embeddings,
    }
    exec(compile(mod, filename="<notebook_cell>", mode="exec"), ns)
    return {name: ns[name] for name in func_names}


class TestColabBaseline150NotebookStructure(unittest.TestCase):
    def test_notebook_exists_and_all_code_cells_parse(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}")
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertEqual(nb.get("metadata", {}).get("accelerator"), "GPU")

        code_cells = _load_code_cells()
        self.assertEqual(len(code_cells), 9, f"Expected 9 code cells, got {len(code_cells)}")
        for idx, src in enumerate(code_cells, start=1):
            self.assertTrue(src.strip(), f"Code cell {idx} is empty")
            ast.parse(src, filename=f"colab_baseline150_cell_{idx}.py")

    def test_notebook_safety_and_configuration_invariants(self) -> None:
        code_cells = _load_code_cells()
        full_source = "\n".join(code_cells)

        # Branch & Drive root
        self.assertIn('BRANCH = "main"', code_cells[0])
        self.assertIn("/content/drive/MyDrive/BTL_Neuroscience_MRI", full_source)

        # Cell 2: Python 3.13 / surfa==0.6.3 compiled extension verification, protected pkg check & full logs
        self.assertIn("surfa==0.6.3", code_cells[1])
        self.assertIn("surfa.image.interp", code_cells[1])
        self.assertIn("surfa.mesh.intersection", code_cells[1])
        self.assertIn("only-if-needed", code_cells[1])
        self.assertIn("protected_before", code_cells[1])
        self.assertIn("protected_after", code_cells[1])
        self.assertIn("res.stdout", code_cells[1])

        # Cell 3: Pinned Hugging Face MedicalNet checkpoint & SHA-256
        self.assertIn("758fe285bc8ab565eb4f9f965810f1d1a3f79491", code_cells[2])
        self.assertIn(
            "61224f9317fcce873366deb3703183e92cc47325b726b69691b33536244e10f4",
            code_cells[2],
        )

        # Cell 4: UTF-8 BOM safe reading for baseline manifests & 3-way merge
        self.assertIn("utf-8-sig", code_cells[3])
        self.assertIn("ADNI3_baseline_MRI_download_manifest_v2.csv", code_cells[3])

        # Cell 8: Opt-in parallel batch execution disabled by default + TF32 off + reconnect & DriveFS policy check
        self.assertIsNotNone(re.search(r"(?m)^RUN_FULL_150\s*=\s*False\b", code_cells[7]))
        self.assertIn("validate_colab_storage_policy", code_cells[7])
        self.assertIn("ThreadPoolExecutor", code_cells[7])
        self.assertIn('NVIDIA_TF32_OVERRIDE', code_cells[7])
        self.assertIn("/content/btl_local_work", code_cells[7])
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        md_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "markdown")
        self.assertIn("Cell 1 → Cell 2 → Cell 4 → Cell 8", md_text)
        self.assertIn("INCOMPLETE_BLOCKED", md_text)

        # Cell 9: strict index integrity on output_sha256
        self.assertIn('set_index("output_sha256", verify_integrity=True)', code_cells[8])

        # Privacy: zero hardcoded ADNI PTIDs anywhere in notebook
        raw_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\b\d{3}_S_\d{4}\b", raw_text))

    def test_cell8_worker_selection_and_atomic_sync_helpers(self) -> None:
        code_cells = _load_code_cells()
        fns = _extract_functions(
            code_cells[7],
            ("choose_worker_count", "choose_gpu_slots", "sync_completed_case_to_drive"),
        )
        choose_worker_count = fns["choose_worker_count"]
        choose_gpu_slots = fns["choose_gpu_slots"]
        sync_fn = fns["sync_completed_case_to_drive"]

        # Worker counts: G4 (96GB, 16 vCPU) -> 8; L4 (23.7GB, 12 vCPU) -> 6; T4 (15.6GB, 2 vCPU) -> 2
        self.assertEqual(choose_worker_count("auto", 16, 96.0), 8)
        self.assertEqual(choose_worker_count("auto", 12, 23.7), 6)
        self.assertEqual(choose_worker_count("auto", 2, 15.6), 2)
        self.assertEqual(choose_worker_count(4, 12, 23.7), 4)

        # GPU slots (~7.5GB/SynthStrip): T4 -> 1, L4 -> 2, G4 -> 6
        self.assertEqual(choose_gpu_slots("auto", 15.6), 1)
        self.assertEqual(choose_gpu_slots("auto", 23.7), 2)
        self.assertEqual(choose_gpu_slots("auto", 96.0), 6)
        self.assertEqual(choose_gpu_slots(3, 96.0), 3)

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "local_case"
            dst = Path(tmp) / "drive_root" / "case_001"
            (src / "medicalnet").mkdir(parents=True)
            (src / "medicalnet" / "embedding.npy").write_bytes(b"test123")
            sync_fn(src, dst)
            self.assertTrue((dst / "medicalnet" / "embedding.npy").is_file())
            self.assertFalse((dst.parent / ".case_001.sync_tmp").exists())


class TestColabBaseline150NotebookLogic(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.code_cells = _load_code_cells()
        cls.load_baseline_150 = staticmethod(_extract_functions(
            cls.code_cells[3], ("load_baseline_150_candidates",)
        )["load_baseline_150_candidates"])
        cls.select_diverse_pilots = staticmethod(_extract_functions(
            cls.code_cells[5], ("select_diverse_pilots",)
        )["select_diverse_pilots"])
        cls.compare_case_with_historical = staticmethod(_extract_functions(
            cls.code_cells[6], ("compare_case_with_historical",)
        )["compare_case_with_historical"])
        cell9_fns = _extract_functions(
            cls.code_cells[8], ("_norm_rid", "export_teammate_tables")
        )
        cls.export_teammate_tables = staticmethod(cell9_fns["export_teammate_tables"])

    def test_cell4_candidate_loading_handles_bom_and_splits_149_plus_1(self) -> None:
        df = self.load_baseline_150(REPO_ROOT)
        self.assertEqual(len(df), 150)
        self.assertEqual(int(df["is_approved"].sum()), 149)
        self.assertEqual(int((~df["is_approved"]).sum()), 1)
        self.assertIn("subject_id", df.columns)
        self.assertFalse(any(c.startswith("\ufeff") for c in df.columns))
        self.assertTrue(df["image_id"].is_unique)
        self.assertTrue(df["subject_id"].is_unique)
        self.assertTrue(df["output_sha256"].is_unique)
        for col, expected in (
            ("series_type", "T1w"),
            ("mri_protocol_phase", "ADNI3"),
            ("acquisition_type", "3D"),
        ):
            self.assertIn(col, df.columns)
            self.assertTrue((df[col] == expected).all(), f"Column {col} did not match {expected}")
        self.assertTrue(
            df["output_sha256"].map(lambda h: bool(re.fullmatch(r"[0-9a-f]{64}", h))).all()
        )

    def test_cell4_candidates_pass_real_run_portable_source_preflight(self) -> None:
        from scripts.portable_pipeline import run_portable_source_preflight
        from scripts.runtime_config import load_runtime_config

        nifti_dir = REPO_ROOT / "data" / "processed" / "mri" / "nifti" / "ADNI3_BASELINE_DOWNLOAD_V1"
        if not nifti_dir.is_dir() or not any(nifti_dir.glob("*/volume.nii.gz")):
            self.skipTest("Heavy local ADNI3_BASELINE_DOWNLOAD_V1 NIfTI volumes not present in clean repo.")

        df = self.load_baseline_150(REPO_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_runtime_config(
                overrides={
                    "repo_root": str(REPO_ROOT),
                    "input_root": str(nifti_dir),
                    "output_root": tmp,
                    "batch_namespace": "test_preflight_ns",
                }
            )
            metrics = run_portable_source_preflight(df.head(2), cfg)
        self.assertEqual(metrics["total"], 2)
        self.assertEqual(metrics["hash_ok"], 2)
        self.assertEqual(metrics["header_ok"], 2)
        self.assertEqual(metrics["metadata_ok"], 2)

    def test_cell6_selects_4_distinct_diverse_pilots_without_id_leak(self) -> None:
        nifti_dir = REPO_ROOT / "data" / "processed" / "mri" / "nifti" / "ADNI3_BASELINE_DOWNLOAD_V1"
        if not nifti_dir.is_dir() or not any(nifti_dir.glob("*/volume.nii.gz")):
            self.skipTest("Heavy local ADNI3_BASELINE_DOWNLOAD_V1 NIfTI volumes not present in clean repo.")

        candidates_150 = self.load_baseline_150(REPO_ROOT)
        pilot_df, slots = self.select_diverse_pilots(REPO_ROOT, candidates_150)

        self.assertEqual(len(pilot_df), 4)
        self.assertEqual(len(slots), 4)
        self.assertTrue(pilot_df["is_approved"].all())
        self.assertEqual(pilot_df["image_id"].nunique(), 4)
        self.assertEqual(
            [s["slot"] for s in slots],
            [
                "pilot_01_nominal_208_iso",
                "pilot_02_pc3_handedness",
                "pilot_03_anisotropic_spacing",
                "pilot_04_enhanced_multiframe",
            ],
        )
        self.assertEqual(slots[0]["native_shape"], "208x240x256")
        self.assertIsNone(slots[0]["handedness_correction"])
        self.assertEqual(slots[1]["handedness_correction"], "PC3")
        self.assertFalse(np.allclose(slots[2]["native_zooms_mm"], [1.0, 1.0, 1.0], atol=0.02))
        self.assertTrue(slots[3]["is_enhanced_multiframe"])

        # Privacy: no participant IDs, image IDs, or case keys leaked in anonymous slot dicts
        serialized = json.dumps(slots)
        self.assertIsNone(re.search(r"\b\d{3}_S_\d{4}\b", serialized))
        for _, row in pilot_df.iterrows():
            self.assertNotIn(str(row["subject_id"]), serialized)
            self.assertNotIn(str(row["image_id"]), serialized)
            self.assertNotIn(str(row["case_key"]), serialized)

    def test_cell7_historical_comparison_reads_5_trees_and_pca_matrix(self) -> None:
        proc = REPO_ROOT / "data" / "processed"
        if not (proc / "mri" / "additional_volume_candidates_unclassified" / "cases").is_dir():
            self.skipTest("Heavy local historical preprocessed NIfTI trees not present in clean repo.")

        pca_doc = json.loads(
            (REPO_ROOT / "data" / "processed" / "metadata" / "derived" / "pca_transform_manifest_149.json").read_text(
                encoding="utf-8"
            )
        )
        pca_rec = pca_doc["records"][0]
        ck = str(pca_rec["case_key"])

        with tempfile.TemporaryDirectory() as tmp:
            sample_root = Path(tmp) / "sample_case"
            (sample_root / "synthstrip").mkdir(parents=True)
            (sample_root / "pca_r04").mkdir(parents=True)
            (sample_root / "zscore_crop").mkdir(parents=True)
            (sample_root / "medicalnet").mkdir(parents=True)

            shutil.copy2(
                proc / "mri" / "additional_volume_candidates_unclassified" / "cases" / ck / "synthstrip" / "stripped.nii.gz",
                sample_root / "synthstrip" / "stripped.nii.gz",
            )
            shutil.copy2(
                proc / "brain_masks" / "additional_mask_candidates_unclassified" / "cases" / ck / "synthstrip" / "brain_mask.nii.gz",
                sample_root / "synthstrip" / "brain_mask.nii.gz",
            )
            shutil.copy2(
                proc / "mri" / "fixed_crop_v2" / "cases" / ck / "preprocessed.nii.gz",
                sample_root / "zscore_crop" / "preprocessed.nii.gz",
            )
            shutil.copy2(
                proc / "brain_masks" / "fixed_crop_v2" / "cases" / ck / "cropped_brain_mask.nii.gz",
                sample_root / "zscore_crop" / "cropped_brain_mask.nii.gz",
            )
            shutil.copy2(
                proc / "embeddings" / "cases" / ck / "embedding.npy",
                sample_root / "medicalnet" / "embedding.npy",
            )
            np.save(
                sample_root / "pca_r04" / "r04_subject_to_fixed_ras.npy",
                np.asarray(pca_rec["subject_to_fixed_ras_4x4"], dtype=np.float64),
            )

            report = self.compare_case_with_historical(
                repo_root=REPO_ROOT,
                sample_root=sample_root,
                case_key=ck,
                pca_record=pca_rec,
                slot_label="pilot_01_nominal_208_iso",
            )

        self.assertTrue(report["affine_all_match"])
        self.assertAlmostEqual(report["synthstrip_mask_dice"], 1.0, places=9)
        self.assertAlmostEqual(report["cropped_mask_dice"], 1.0, places=9)
        self.assertAlmostEqual(report["pca_4x4_max_abs_diff"], 0.0, places=12)
        self.assertAlmostEqual(report["preprocessed_rel_l2"], 0.0, places=12)
        self.assertAlmostEqual(report["embedding_cosine_similarity"], 1.0, places=9)
        self.assertFalse(report["historical_resample_nifti_available"])
        self.assertEqual(report["status"], "COMPUTED")

        # Privacy: no case_key or SHA-256 hashes in comparison output
        serialized = json.dumps(report)
        self.assertNotIn(ck, serialized)
        self.assertIsNone(re.search(r"[0-9a-f]{64}", serialized))

    def test_cell9_export_matches_teammate_schemas(self) -> None:
        candidates_150 = self.load_baseline_150(REPO_ROOT)
        hist_idx = pd.read_csv(
            REPO_ROOT / "data" / "processed" / "embeddings" / "derived" / "embedding_index_149.csv",
            dtype=str,
            keep_default_na=False,
        )
        hist_idx["source_sha256"] = hist_idx["source_sha256"].str.strip().str.lower()
        sha_to_ck = dict(zip(hist_idx["source_sha256"], hist_idx["case_key"]))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            batch_root = tmp_path / "batch_baseline150_v2"
            export_dir = tmp_path / "_exports"
            for _, row in candidates_150.iterrows():
                img_id = str(row["image_id"]).strip()
                sha = str(row["output_sha256"]).strip().lower()
                med_dir = batch_root / img_id / "medicalnet"
                med_dir.mkdir(parents=True)
                if sha in sha_to_ck:
                    shutil.copy2(
                        REPO_ROOT / "data" / "processed" / "embeddings" / "cases" / sha_to_ck[sha] / "embedding.npy",
                        med_dir / "embedding.npy",
                    )
                else:
                    # 150th pending case synthetic finite embedding
                    np.save(med_dir / "embedding.npy", np.linspace(0.1, 1.0, 512, dtype=np.float32))

            summary = self.export_teammate_tables(
                repo_root=REPO_ROOT,
                batch_root=batch_root,
                candidates_150=candidates_150,
                export_dir=export_dir,
            )

            self.assertEqual(summary["exported_150_rows"], 150)
            self.assertEqual(summary["exported_149_rows"], 149)
            self.assertEqual(summary["merged_survival_rows"], 149)
            self.assertEqual(summary["merged_survival_columns"], 522)
            self.assertTrue(summary["split_manifest_rid_and_event_aligned"])
            self.assertFalse(summary["participant_identifiers_included"])

            # Verify teammate 2 schema (mri_oof_cv.py)
            df_150 = pd.read_csv(export_dir / "embedding_features_150.csv")
            df_149 = pd.read_csv(export_dir / "embedding_features_149.csv")
            idx_149 = pd.read_csv(export_dir / "mri_index_149.csv")
            self.assertEqual(len(df_150), 150)
            self.assertEqual(len(df_149), 149)
            self.assertEqual(list(idx_149.columns), ["image_id", "RID"])
            self.assertEqual(len(idx_149), 149)
            mat_149 = np.load(export_dir / "embedding_matrix_149.npy", allow_pickle=False)
            hist_mat_149 = np.load(
                REPO_ROOT / "data" / "processed" / "embeddings" / "derived" / "embedding_matrix_149.npy",
                allow_pickle=False,
            )
            self.assertEqual(mat_149.shape, (149, 512))
            self.assertTrue(np.array_equal(mat_149, hist_mat_149))

            # Verify teammate 1 schema (deepsurv_mlp/fusion/inputs.py)
            merged = pd.read_csv(export_dir / "adni_mci_survival_mri_merged.csv", dtype={"RID": "string"})
            emb_cols = [f"embedding_{i:03d}" for i in range(512)]
            expected_cols = [
                "RID", "time", "event", "outcome_type",
                "AGE", "SEX", "EDU", "MMSE", "ADAS13", "FAQ", *emb_cols,
            ]
            self.assertEqual(list(merged.columns), expected_cols)
            self.assertEqual(len(merged), 149)
            self.assertTrue(np.isfinite(merged[emb_cols].to_numpy(dtype=float)).all())

            # Verify exact alignment with survival_5fold_split_manifest.csv
            split = pd.read_csv(
                REPO_ROOT / "data" / "processed" / "metadata" / "derived" / "survival_5fold_split_manifest.csv",
                dtype={"RID": "string"},
            )
            fold1 = split[split["fold"] == 1].set_index("RID")
            merged_idx = merged.set_index("RID")
            self.assertTrue(fold1.index.sort_values().equals(merged_idx.index.sort_values()))
            self.assertTrue(
                np.array_equal(
                    merged_idx.loc[fold1.index, "event"].astype(int).to_numpy(),
                    fold1["event"].astype(int).to_numpy(),
                )
            )


if __name__ == "__main__":
    unittest.main()
