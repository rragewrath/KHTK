from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_longitudinal_survival import _make_synthetic_timeline


def _make_synthetic_synthseg_csv(tl_df: pd.DataFrame, seed: int = 77) -> pd.DataFrame:
    """Create realistic synthetic SynthSeg 2.0 32-structure volumes correlated with AD severity."""
    rng = np.random.default_rng(seed)
    mri_rows = tl_df[tl_df["mask_mri"] == 1].copy()
    rows = []
    seen = set()
    for r in mri_rows.itertuples(index=False):
        cid = str(r.mri_image_id)
        if not cid or cid in seen:
            continue
        seen.add(cid)
        ev = float(r.patient_event_ad)
        t_m = float(r.months_from_first_mci)
        tiv = float(1500_000.0 + rng.normal(0, 120_000.0))
        # Converters have smaller hippocampus & larger ventricles, worsening over time
        atrophy = 0.22 * ev + 0.004 * ev * t_m + rng.normal(0, 0.05)
        l_hipp = max(1500.0, 4200.0 * (1.0 - atrophy) * (tiv / 1500_000.0))
        r_hipp = max(1500.0, 4300.0 * (1.0 - atrophy) * (tiv / 1500_000.0))
        l_vent = max(5000.0, 18000.0 * (1.0 + 1.4 * atrophy) * (tiv / 1500_000.0))
        r_vent = max(5000.0, 17500.0 * (1.0 + 1.4 * atrophy) * (tiv / 1500_000.0))
        l_inf_v = max(400.0, 1000.0 * (1.0 + 2.0 * atrophy) * (tiv / 1500_000.0))
        r_inf_v = max(400.0, 1000.0 * (1.0 + 2.0 * atrophy) * (tiv / 1500_000.0))
        l_cort = max(120000.0, 235000.0 * (1.0 - 0.3 * atrophy) * (tiv / 1500_000.0))
        r_cort = max(120000.0, 236000.0 * (1.0 - 0.3 * atrophy) * (tiv / 1500_000.0))

        rows.append(
            {
                "image_id": cid,
                "output_namespace": "batch_full_cohort_v1",
                "vol_2_left_cerebral_white_matter": 220000.0 * (tiv / 1500_000.0),
                "vol_3_left_cerebral_cortex": l_cort,
                "vol_4_left_lateral_ventricle": l_vent,
                "vol_5_left_inferior_lateral_ventricle": l_inf_v,
                "vol_7_left_cerebellum_white_matter": 15000.0,
                "vol_8_left_cerebellum_cortex": 52000.0,
                "vol_10_left_thalamus": 7000.0,
                "vol_11_left_caudate": 3500.0,
                "vol_12_left_putamen": 4800.0,
                "vol_13_left_pallidum": 1700.0,
                "vol_14_3rd_ventricle": 1800.0 * (1.0 + atrophy),
                "vol_15_4th_ventricle": 1900.0,
                "vol_16_brain_stem": 21000.0,
                "vol_17_left_hippocampus": l_hipp,
                "vol_18_left_amygdala": 1700.0 * (1.0 - atrophy),
                "vol_24_csf": 1400.0 * (1.0 + atrophy),
                "vol_26_left_accumbens_area": 550.0,
                "vol_28_left_ventral_dc": 4000.0,
                "vol_41_right_cerebral_white_matter": 221000.0 * (tiv / 1500_000.0),
                "vol_42_right_cerebral_cortex": r_cort,
                "vol_43_right_lateral_ventricle": r_vent,
                "vol_44_right_inferior_lateral_ventricle": r_inf_v,
                "vol_46_right_cerebellum_white_matter": 15100.0,
                "vol_47_right_cerebellum_cortex": 52500.0,
                "vol_49_right_thalamus": 7050.0,
                "vol_50_right_caudate": 3550.0,
                "vol_51_right_putamen": 4850.0,
                "vol_52_right_pallidum": 1720.0,
                "vol_53_right_hippocampus": r_hipp,
                "vol_54_right_amygdala": 1750.0 * (1.0 - atrophy),
                "vol_58_right_accumbens_area": 560.0,
                "vol_60_right_ventral_dc": 4050.0,
                "total_intracranial_mm3": tiv,
            }
        )
    return pd.DataFrame(rows)


class TestSynthSegSurvivalPipeline(unittest.TestCase):
    def test_extract_biomarkers_normalizes_by_tiv_and_computes_causal_atrophy_rates(self) -> None:
        from scripts.longitudinal_survival.synthseg_features import (
            SYNTHSEG_ALL_FEATURE_COLS,
            attach_causal_synthseg_features,
            load_synthseg_biomarker_table,
        )

        tl_df, _ = _make_synthetic_timeline(n_patients=30, seed=11)
        ss_df = _make_synthetic_synthseg_csv(tl_df, seed=22)

        with tempfile.TemporaryDirectory() as tmp:
            ss_csv = Path(tmp) / "synthseg.csv"
            ss_df.to_csv(ss_csv, index=False)
            bio_map = load_synthseg_biomarker_table(ss_csv)

        self.assertEqual(len(bio_map), len(ss_df))
        # Check causal atrophy rate computation: mutating a later MRI must NOT change earlier event rates
        enriched_a = attach_causal_synthseg_features(tl_df, bio_map)
        for col in SYNTHSEG_ALL_FEATURE_COLS:
            self.assertIn(col, enriched_a.columns)

        # Find a patient with >= 2 MRIs and mutate their 2nd MRI dramatically
        mri_counts = tl_df[tl_df["mask_mri"] == 1].groupby("RID").size()
        long_rid = int(mri_counts[mri_counts >= 2].index[0])
        mri_ids = tl_df[(tl_df["RID"] == long_rid) & (tl_df["mask_mri"] == 1)].sort_values("event_order")["mri_image_id"].tolist()
        bio_map_mut = {k: dict(v) for k, v in bio_map.items()}
        bio_map_mut[mri_ids[1]]["hipp_total_rel"] *= 0.1
        enriched_b = attach_causal_synthseg_features(tl_df, bio_map_mut)

        first_a = enriched_a[enriched_a["RID"] == long_rid].sort_values("event_order").iloc[0]
        first_b = enriched_b[enriched_b["RID"] == long_rid].sort_values("event_order").iloc[0]
        for col in SYNTHSEG_ALL_FEATURE_COLS:
            self.assertAlmostEqual(float(first_a[col]), float(first_b[col]), places=9)

    def test_fold_synthseg_preprocessor_fits_only_on_train_fold(self) -> None:
        from scripts.longitudinal_survival.synthseg_features import (
            FoldSynthSegPreprocessor,
            attach_causal_synthseg_features,
            load_synthseg_biomarker_table,
        )

        tl_df, _ = _make_synthetic_timeline(n_patients=24, seed=13)
        ss_df = _make_synthetic_synthseg_csv(tl_df, seed=29)
        with tempfile.TemporaryDirectory() as tmp:
            ss_csv = Path(tmp) / "synthseg.csv"
            ss_df.to_csv(ss_csv, index=False)
            bio_map = load_synthseg_biomarker_table(ss_csv)

        enr = attach_causal_synthseg_features(tl_df, bio_map)
        tr = enr[enr["RID"] < 1018].copy()
        va = enr[(enr["RID"] >= 1018) & (enr["RID"] < 99999)].copy()
        va["hipp_total_rel"] = 999.0

        prep = FoldSynthSegPreprocessor().fit(tr)
        x_tr_before = prep.transform_dataframe(tr).to_numpy()
        _ = prep.transform_dataframe(va)
        x_tr_after = prep.transform_dataframe(tr).to_numpy()
        np.testing.assert_allclose(x_tr_before, x_tr_after, atol=0.0)
        self.assertTrue(np.all(np.isfinite(x_tr_before)))

    def test_end_to_end_synthseg_benchmark_runner_with_shuffled_control(self) -> None:
        from scripts.longitudinal_survival.run_synthseg_experiment import run_synthseg_suite

        tl_df, _ = _make_synthetic_timeline(n_patients=45, seed=31)
        ss_df = _make_synthetic_synthseg_csv(tl_df, seed=37)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tl_csv = root / "timeline.csv"
            ss_csv = root / "synthseg.csv"
            tl_df.to_csv(tl_csv, index=False)
            ss_df.to_csv(ss_csv, index=False)

            summary = run_synthseg_suite(
                timeline_csv=tl_csv,
                synthseg_csv=ss_csv,
                output_dir=root / "out",
                epochs=5,
                n_boot=20,
                seed=42,
                device="cpu",
            )
            self.assertFalse(summary["participant_identifiers_included"])
            mri_models = summary["cohorts"]["mri_present"]["models"]
            self.assertIn("cox_tv_mri_only_synthseg", mri_models)
            self.assertIn("cox_tv_clin_plus_synthseg", mri_models)
            self.assertIn("cox_tv_clin_plus_synthseg_shuffled_ctrl", mri_models)
            self.assertIn("cox_tv_basic_clin_plus_synthseg", mri_models)
            # Synthetic converters had strong hippocampal atrophy -> MRI-only C-index should be > 0.65
            self.assertGreater(mri_models["cox_tv_mri_only_synthseg"]["td_cindex_mean"], 0.65)
            self.assertTrue((root / "out" / "synthseg_benchmark_table.csv").is_file())


if __name__ == "__main__":
    unittest.main()
