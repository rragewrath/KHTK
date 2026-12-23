from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_synthetic_timeline(n_patients: int = 50, seed: int = 123) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a realistic synthetic longitudinal MCI timeline + 512D MRI embeddings."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    emb_rows: list[dict] = []
    img_counter = 100000

    for idx in range(n_patients):
        rid = 1000 + idx
        # Higher latent severity -> higher risk of earlier AD conversion
        severity = rng.normal(0.0, 1.0)
        event_ad = 1 if (severity + rng.normal(0, 0.7) > 0.5) else 0
        n_visits = int(rng.integers(2, 6))
        visit_months = sorted([0.0] + list(np.cumsum(rng.uniform(5.0, 13.0, size=n_visits - 1))))
        total_time = float(visit_months[-1] + rng.uniform(3.0, 12.0))

        age = float(72.0 + rng.normal(0, 6.0))
        sex = float(rng.choice([1.0, 2.0]))
        edu = float(rng.integers(12, 20))
        has_long_mri = (idx % 3 == 0)

        for k, m_t in enumerate(visit_months):
            is_last = k == len(visit_months) - 1
            t_stop = total_time if is_last else float(visit_months[k + 1])
            ev_int = event_ad if is_last else 0

            # Mix of CLIN_AND_MRI, CLIN_ONLY, and MRI_ONLY events
            if k == 0 and (idx % 2 == 0 or has_long_mri):
                mod, mask_c, mask_m = "CLIN_AND_MRI", 1, 1
            elif has_long_mri and k == 1:
                mod, mask_c, mask_m = "MRI_ONLY", 0, 1
            elif has_long_mri and k == 2:
                mod, mask_c, mask_m = "CLIN_AND_MRI", 1, 1
            else:
                mod, mask_c, mask_m = "CLIN_ONLY", 1, 0

            mri_id = ""
            if mask_m == 1:
                img_counter += 1
                mri_id = f"I{img_counter}"
                vec = rng.normal(loc=0.15 * severity, scale=1.0, size=512).astype(np.float32)
                emb_rows.append({"image_id": mri_id, **{f"embedding_{d:03d}": float(vec[d]) for d in range(512)}})

            rows.append(
                {
                    "RID": rid,
                    "in_original_1154_survival_cohort": True,
                    "event_order": k + 1,
                    "event_date": f"2020-01-{min(28, k + 1):02d}",
                    "months_from_first_mci": round(float(m_t), 4),
                    "t_start": round(float(m_t), 4),
                    "t_stop": round(float(t_stop), 4),
                    "event_interval": int(ev_int),
                    "patient_event_ad": int(event_ad),
                    "patient_time_months": round(float(total_time), 4),
                    "censor_reason": "AD_CONVERSION" if event_ad else "RIGHT_CENSORED",
                    "event_modality": mod,
                    "mask_clin": mask_c,
                    "mask_mri": mask_m,
                    "delta_t_clin_months": 0.0 if mask_c else 6.0,
                    "delta_t_mri_months": 0.0 if mask_m else (6.0 if k > 0 else np.nan),
                    "mri_image_id": mri_id,
                    "mri_scan_count_at_event": mask_m,
                    "all_mri_image_ids": mri_id,
                    "mri_batch_folder": "ADNI3_PRIORITY_308" if mask_m else "",
                    "mri_nearest_dx": "MCI" if mask_m else "",
                    "dxsum_diagnosis": "MCI" if mask_c else "",
                    "MMSCORE": float(27.0 - 2.0 * severity - 0.05 * m_t + rng.normal(0, 0.8)) if mask_c else np.nan,
                    "TOTAL13": float(14.0 + 4.0 * severity + 0.1 * m_t + rng.normal(0, 1.5)) if mask_c else np.nan,
                    "TOTSCORE": float(9.0 + 2.5 * severity + rng.normal(0, 1.0)) if mask_c else np.nan,
                    "CDRSB": float(1.5 + 0.8 * severity + rng.normal(0, 0.3)) if mask_c else np.nan,
                    "CDGLOBAL": 0.5 if mask_c else np.nan,
                    "FAQTOTAL": float(3.0 + 2.5 * severity + rng.normal(0, 1.0)) if mask_c else np.nan,
                    "age_at_mci_baseline": age,
                    "sex": sex,
                    "education_years": edu,
                }
            )

    # Add 1 zero-followup patient to confirm split builder filters it out cleanly
    rows.append({**rows[0], "RID": 99999, "event_order": 1, "t_start": 0.0, "t_stop": 0.0, "patient_time_months": 0.0, "event_interval": 0, "patient_event_ad": 0})
    return pd.DataFrame(rows), pd.DataFrame(emb_rows)


class TestLongitudinalSurvivalPipeline(unittest.TestCase):
    def test_patient_5fold_splits_disjoint_and_stratified(self) -> None:
        from scripts.longitudinal_survival.splits import build_patient_5fold_splits

        tl_df, _ = _make_synthetic_timeline(n_patients=50)
        split_df, summary = build_patient_5fold_splits(tl_df, n_splits=5, seed=42)

        # Zero-followup patient excluded
        self.assertNotIn(99999, set(split_df["RID"]))
        self.assertEqual(len(split_df), 50)
        self.assertTrue(split_df["RID"].is_unique)
        self.assertEqual(set(split_df["fold"].unique()), {0, 1, 2, 3, 4})

        # Deterministic across calls
        split_df_2, _ = build_patient_5fold_splits(tl_df, n_splits=5, seed=42)
        pd.testing.assert_frame_equal(split_df, split_df_2)

        # Every fold gets events and summary leaks no RIDs
        for fold_info in summary["folds"]:
            self.assertGreater(fold_info["n_patients"], 0)
            self.assertGreater(fold_info["n_ad_events"], 0)
        self.assertNotIn("1000", json.dumps(summary))

    def test_fold_clinical_preprocessor_fits_only_on_training_fold(self) -> None:
        from scripts.longitudinal_survival.dataset import FoldClinicalPreprocessor

        tl_df, _ = _make_synthetic_timeline(n_patients=20)
        train_df = tl_df[tl_df["RID"] < 1015].copy()
        val_df_a = tl_df[(tl_df["RID"] >= 1015) & (tl_df["RID"] < 99999)].copy()
        val_df_b = val_df_a.copy()
        val_df_b.loc[val_df_b["mask_clin"] == 1, "TOTAL13"] = 9999.0

        prep_a = FoldClinicalPreprocessor().fit(train_df)
        prep_b = FoldClinicalPreprocessor().fit(train_df)
        x_train_a = prep_a.transform_events(train_df)
        x_train_b = prep_b.transform_events(train_df)

        np.testing.assert_allclose(x_train_a, x_train_b, atol=0.0)
        self.assertTrue(np.all(np.isfinite(x_train_a)))

        # Transforming val with extreme value does not mutate training statistics
        x_val_b = prep_a.transform_events(val_df_b)
        self.assertTrue(np.all(np.isfinite(x_val_b)))
        np.testing.assert_allclose(prep_a.transform_events(train_df), x_train_a, atol=0.0)

    def test_counting_process_cindex_uses_only_causal_risk_at_event_time(self) -> None:
        from scripts.longitudinal_survival.metrics import (
            compute_counting_process_cindex,
            counting_process_cox_loss,
        )

        # Patient 1 has AD event at t=10 (interval [0, 10), risk=2.0)
        # Patient 2 is at risk past t=10: interval [0, 12) risk=0.5, then FUTURE interval [12, 30) risk=99.0!
        # Causal C-index at t=10 MUST compare 2.0 vs 0.5 (= 1.0 concordant), ignoring future risk 99.0 at t>=12.
        t_start = np.array([0.0, 0.0, 12.0])
        t_stop = np.array([10.0, 12.0, 30.0])
        event = np.array([1, 0, 0])
        risk = np.array([2.0, 0.5, 99.0])

        cidx = compute_counting_process_cindex(t_start, t_stop, event, risk)
        self.assertAlmostEqual(cidx, 1.0, places=9)

        # Verify differentiable counting-process Cox loss ignores future interval [12, 30) for event at t=10
        risk_t = torch.tensor([2.0, 0.5, 99.0], requires_grad=True)
        loss = counting_process_cox_loss(
            risk_t,
            torch.tensor(t_start, dtype=torch.float32),
            torch.tensor(t_stop, dtype=torch.float32),
            torch.tensor(event, dtype=torch.float32),
        )
        loss.backward()
        # Exact expected loss: -(2.0 - log(exp(2.0) + exp(0.5)))
        expected = -(2.0 - np.log(np.exp(2.0) + np.exp(0.5)))
        self.assertAlmostEqual(float(loss.item()), float(expected), places=5)
        self.assertAlmostEqual(float(risk_t.grad[2].item()), 0.0, places=7)

    def test_longitudinal_gru_attention_is_strictly_causal_and_handles_all_modalities(self) -> None:
        from scripts.longitudinal_survival.models import LongitudinalMultimodalSurvivalNet

        torch.manual_seed(7)
        model = LongitudinalMultimodalSurvivalNet(
            clin_dim=18,
            mri_dim=512,
            hidden_dim=32,
            use_mri=True,
            dropout=0.0,
        )
        model.eval()

        # Batch of 2 patients, 4 time steps
        clin = torch.randn(2, 4, 18)
        mri = torch.randn(2, 4, 512)
        mask_clin = torch.tensor([[1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]])
        mask_mri = torch.tensor([[1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]])
        valid_mask = torch.tensor([[True, True, True, True], [True, True, True, False]])

        with torch.no_grad():
            risk_a = model(clin, mri, mask_clin, mask_mri, valid_mask)
            # Perturb ONLY future step t=3; steps t=0,1,2 MUST be bit-identical (strict causality!)
            clin_b = clin.clone()
            mri_b = mri.clone()
            clin_b[:, 3, :] += 50.0
            mri_b[:, 3, :] -= 50.0
            risk_b = model(clin_b, mri_b, mask_clin, mask_mri, valid_mask)

        self.assertEqual(tuple(risk_a.shape), (2, 4))
        self.assertTrue(torch.all(torch.isfinite(risk_a)))
        torch.testing.assert_close(risk_a[:, :3], risk_b[:, :3], atol=1e-6, rtol=0.0)

    def test_end_to_end_synthetic_5fold_runner_clinical_and_multimodal(self) -> None:
        from scripts.longitudinal_survival.run_longitudinal_experiment import (
            run_longitudinal_5fold_benchmark,
        )

        tl_df, emb_df = _make_synthetic_timeline(n_patients=40, seed=99)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tl_csv = root / "timeline.csv"
            emb_csv = root / "embeddings.csv"
            tl_df.to_csv(tl_csv, index=False)
            emb_df.to_csv(emb_csv, index=False)

            res_clin = run_longitudinal_5fold_benchmark(
                timeline_csv=tl_csv,
                output_dir=root / "out_clin",
                mode="clinical_only",
                n_splits=5,
                seed=42,
                epochs=5,
                device="cpu",
            )
            self.assertIn("cox_baseline", res_clin["models"])
            self.assertIn("cox_time_varying", res_clin["models"])
            self.assertIn("longitudinal_gru_attention", res_clin["models"])
            for m_stats in res_clin["models"].values():
                self.assertTrue(0.0 <= m_stats["td_cindex_mean"] <= 1.0)
            self.assertFalse(res_clin["participant_identifiers_included"])

            res_mm = run_longitudinal_5fold_benchmark(
                timeline_csv=tl_csv,
                embeddings_csv=emb_csv,
                output_dir=root / "out_mm",
                mode="multimodal",
                n_splits=5,
                seed=42,
                epochs=5,
                device="cpu",
            )
            self.assertIn("longitudinal_gru_attention_multimodal", res_mm["models"])
            mm_cidx = res_mm["models"]["longitudinal_gru_attention_multimodal"]["td_cindex_mean"]
            self.assertTrue(0.0 <= mm_cidx <= 1.0)

    def test_fold_mri_pca_fits_only_on_training_embeddings_and_residual_gated_is_causal(self) -> None:
        from scripts.longitudinal_survival.dataset import FoldMriPreprocessor
        from scripts.longitudinal_survival.models import ResidualGatedMultimodalSurvivalNet

        rng = np.random.default_rng(7)
        train_embs = {f"I{1000 + i}": rng.normal(size=512).astype(np.float32) for i in range(40)}
        val_embs = {f"I{2000 + i}": rng.normal(loc=50.0, size=512).astype(np.float32) for i in range(10)}

        mri_prep = FoldMriPreprocessor(n_components=16, l2_normalize=True).fit(list(train_embs.values()))
        z_tr = mri_prep.transform_dict(train_embs)
        z_val = mri_prep.transform_dict(val_embs)
        self.assertEqual(next(iter(z_tr.values())).shape, (16,))
        self.assertEqual(next(iter(z_val.values())).shape, (16,))
        self.assertTrue(np.all(np.isfinite(np.stack(list(z_tr.values())))))
        self.assertTrue(np.all(np.isfinite(np.stack(list(z_val.values())))))

        torch.manual_seed(11)
        model = ResidualGatedMultimodalSurvivalNet(
            clin_dim=17,
            mri_dim=16,
            hidden_dim=32,
            use_mri=True,
            dropout=0.0,
        )
        model.eval()
        clin = torch.randn(2, 4, 17)
        mri = torch.randn(2, 4, 16)
        mc = torch.tensor([[1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]])
        mm = torch.tensor([[1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]])
        vm = torch.tensor([[True, True, True, True], [True, True, True, False]])

        with torch.no_grad():
            r_a = model(clin, mri, mc, mm, vm)
            clin_b = clin.clone()
            mri_b = mri.clone()
            clin_b[:, 3, :] += 100.0
            mri_b[:, 3, :] -= 100.0
            r_b = model(clin_b, mri_b, mc, mm, vm)

        self.assertEqual(tuple(r_a.shape), (2, 4))
        torch.testing.assert_close(r_a[:, :3], r_b[:, :3], atol=1e-6, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
