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


class TestDynamicClinicalSurvival(unittest.TestCase):
    def test_causal_dynamic_clinical_features_have_zero_future_leakage(self) -> None:
        from scripts.longitudinal_survival.dynamic_clinical import (
            DYNAMIC_TRAJECTORY_COLS,
            build_causal_dynamic_clinical_features,
        )

        tl_df, _ = _make_synthetic_timeline(n_patients=25, seed=17)
        feat_a = build_causal_dynamic_clinical_features(tl_df)
        for col in DYNAMIC_TRAJECTORY_COLS:
            self.assertIn(col, feat_a.columns)

        # Pick a patient with >= 3 events and severely mutate the LAST visit's clinical scores
        vc = tl_df.groupby("RID").size()
        target_rid = int(vc[vc >= 3].index[0])
        tl_mut = tl_df.copy()
        last_idx = tl_mut[tl_mut["RID"] == target_rid].sort_values("event_order").index[-1]
        tl_mut.loc[last_idx, "MMSCORE"] = 1.0
        tl_mut.loc[last_idx, "TOTAL13"] = 85.0
        tl_mut.loc[last_idx, "CDRSB"] = 18.0
        tl_mut.loc[last_idx, "FAQTOTAL"] = 30.0

        feat_b = build_causal_dynamic_clinical_features(tl_mut)
        sub_a = feat_a[feat_a["RID"] == target_rid].sort_values("event_order").iloc[:-1]
        sub_b = feat_b[feat_b["RID"] == target_rid].sort_values("event_order").iloc[:-1]

        # Every single earlier visit MUST be bit-identical
        for col in DYNAMIC_TRAJECTORY_COLS:
            np.testing.assert_allclose(
                sub_a[col].to_numpy(dtype=np.float64),
                sub_b[col].to_numpy(dtype=np.float64),
                atol=1e-12,
                equal_nan=True,
            )

    def test_breslow_calibration_and_ipcw_brier_score_are_well_behaved(self) -> None:
        from scripts.longitudinal_survival.dynamic_clinical import (
            compute_landmark_brier_and_ibs,
            estimate_breslow_survival_probs,
        )

        rng = np.random.default_rng(42)
        n = 120
        risk = rng.normal(0.0, 1.0, size=n)
        # Higher risk -> shorter time
        t = np.exp(3.2 - 0.8 * risk + rng.normal(0, 0.3, size=n))
        c = rng.uniform(12.0, 72.0, size=n)
        obs_t = np.minimum(t, c)
        ev = (t <= c).astype(np.int32)

        horizons = [12.0, 24.0, 36.0]
        probs = estimate_breslow_survival_probs(
            train_times=obs_t[:80],
            train_events=ev[:80],
            train_risks=risk[:80],
            eval_risks=risk[80:],
            horizons=horizons,
        )
        self.assertEqual(probs.shape, (40, 3))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
        # Survival probability must be monotonically non-increasing across horizons
        self.assertTrue(np.all(probs[:, 0] >= probs[:, 1] - 1e-8))
        self.assertTrue(np.all(probs[:, 1] >= probs[:, 2] - 1e-8))

        metrics = compute_landmark_brier_and_ibs(
            train_times=obs_t[:80],
            train_events=ev[:80],
            eval_times=obs_t[80:],
            eval_events=ev[80:],
            eval_surv_probs=probs,
            horizons=horizons,
        )
        self.assertTrue(0.0 <= metrics["ibs"] <= 0.35)
        for h in horizons:
            self.assertTrue(0.0 <= metrics["brier_by_horizon"][f"{int(h)}m"] <= 0.35)

    def test_end_to_end_dynamic_clinical_benchmark_runner(self) -> None:
        from scripts.longitudinal_survival.run_dynamic_clinical_benchmark import (
            run_dynamic_clinical_5fold_suite,
        )

        tl_df, _ = _make_synthetic_timeline(n_patients=45, seed=55)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tl_csv = root / "timeline.csv"
            tl_df.to_csv(tl_csv, index=False)

            summary = run_dynamic_clinical_5fold_suite(
                timeline_csv=tl_csv,
                output_dir=root / "out",
                epochs=5,
                n_boot=20,
                seed=42,
                device="cpu",
            )
            self.assertFalse(summary["participant_identifiers_included"])
            for m in (
                "cox_baseline_static",
                "cox_tv_current_only",
                "cox_tv_dynamic_engineered",
                "deepsurv_dynamic_mlp",
                "gru_attn_dynamic",
            ):
                self.assertIn(m, summary["models"])
                self.assertTrue(0.0 <= summary["models"][m]["td_cindex_mean"] <= 1.0)
                self.assertTrue(0.0 <= summary["models"][m]["lm12_ibs_mean"] <= 0.5)
            self.assertTrue((root / "out" / "dynamic_clinical_hazard_ratios.csv").is_file())


if __name__ == "__main__":
    unittest.main()
