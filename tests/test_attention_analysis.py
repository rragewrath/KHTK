"""Kiểm tra phép đo bước 8 bằng ma trận nhỏ và mô hình khởi tạo ngẫu nhiên."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Attention analysis requires PyTorch.") from exc

from deepsurv_mlp.multimodal_deepsurv import MultimodalDeepSurv, MultimodalRiskNet
from deepsurv_mlp.fusion.inputs import FusionSplit
from scripts.modeling import attention_analysis as analysis


class AttentionAnalysisTest(unittest.TestCase):
    def test_histograms_include_endpoints_and_use_both_modalities(self):
        weights = np.array([[0., 1.], [.95, .05], [.95, .05]])
        rows = analysis.distribution(weights)
        for name, expected in [("mri", 2 / 3), ("clinical", 1 / 3)]:
            fractions = [row["fraction"] for row in rows if row["source"] == name]
            self.assertEqual(len(fractions), 10)
            self.assertAlmostEqual(sum(fractions), 1)
            self.assertAlmostEqual(fractions[0], expected)
            self.assertAlmostEqual(fractions[-1], 1 - expected)

    def test_stability_matches_people_within_seeds(self):
        weights = np.array([[.1, .5, .9], [.9, .5, .1]])
        risk = np.array([[-2., 0., 1.], [-8., 3., 7.]])
        summary, pairs = analysis.seed_stability(weights, risk)
        self.assertEqual(len(pairs), 1)
        self.assertAlmostEqual(summary["rho_weight"], -1)
        self.assertAlmostEqual(summary["rho_risk"], 1)
        self.assertAlmostEqual(summary["switch_fraction"], 2 / 3)
        self.assertAlmostEqual(summary["mean_person_sd"], .8 / 3)
        with self.assertRaises(ValueError):
            analysis.seed_stability(weights[:1], risk[:1])
        with self.assertRaises(ValueError):
            analysis.seed_stability(weights, risk[:, :2])

    def test_rank_ties_and_undefined_pairs(self):
        weights = np.array([[.2, .2, .6], [.4, .4, .9], [.5, .5, .5]])
        stats, pairs = analysis.seed_stability(weights, np.ones_like(weights))
        self.assertEqual(len(pairs), 3)
        self.assertAlmostEqual(stats["rho_weight"], 1)
        self.assertEqual(stats["valid_weight_pairs"], 1)
        self.assertEqual(stats["valid_risk_pairs"], 0)
        self.assertTrue(np.isnan(stats["rho_risk"]))
        self.assertEqual(stats["switch_fraction"], 0)

    def test_agreement_and_baseline_exclude_the_same_ties(self):
        w = np.array([.1, .4, .5, .7, .9])
        result = analysis.weight_alignment(w, 1 - w, w)
        self.assertAlmostEqual(result["rho_gap"], 1)
        self.assertAlmostEqual(result["rho_clinical"], 1)
        self.assertAlmostEqual(result["rho_mri"], 1)
        self.assertEqual(result["agreement"], 1)
        self.assertEqual(result["always_clinical"], .5)
        self.assertEqual(result["n_comparable"], 4)
        reverse = analysis.weight_alignment(w, w, 1 - w)
        self.assertEqual(reverse["agreement"], 0)
        self.assertAlmostEqual(reverse["rho_gap"], -1)
        tied = analysis.weight_alignment(w, w, w)
        self.assertTrue(np.isnan(tied["agreement"]))
        self.assertTrue(np.isnan(tied["always_clinical"]))

    def test_masking_changes_only_the_named_branch_before_the_encoder(self):
        # Trọng số 50/50, mạng tuyến tính sau fusion. Chỉ đầu vào lâm sàng có tín hiệu.
        split = FusionSplit(rid=np.arange(4), clinical=np.array([[3.], [2.], [1.], [0.]]),
                            mri=np.zeros((4, 1)), time=np.array([8., 16., 26., 48.]),
                            event=np.array([1, 0, 1, 0]))
        model = MultimodalDeepSurv("attention", clinical_dim=1, mri_dim=1, embedding_dim=1)
        model.model_ = MultimodalRiskNet(1, 1, fusion="attention", embedding_dim=1, hidden=())
        with torch.no_grad():
            for parameter in model.model_.parameters():
                parameter.zero_()
            model.model_.encoders.clinical_encoder.weight.fill_(1)
            model.model_.head.net[0].weight.fill_(1)
        model.best_epoch_ = 0
        model._fit_baseline(split, split.time, split.event)
        stats, rows, _, _ = analysis.analyze_fit(model, split, split)
        changes = {row["condition"]: row for row in rows}
        self.assertAlmostEqual(stats["c_index"], 1)
        self.assertAlmostEqual(changes["mask_clinical"]["c_index_drop"], .5)
        for condition in ("mask_mri", "uniform"):
            self.assertEqual(changes[condition]["mean_abs_risk_change"], 0)
            self.assertEqual(changes[condition]["ibs_increase"], 0)
        np.testing.assert_array_equal(split.clinical[:, 0], [3., 2., 1., 0.])

    def test_uniform_matches_equal_logits_without_changing_original_model(self):
        torch.manual_seed(6)
        rng = np.random.default_rng(6)
        x = (rng.normal(size=(5, 2)), rng.normal(size=(5, 1)))
        for method in analysis.MODELS:
            with self.subTest(method=method):
                model = MultimodalDeepSurv(method, clinical_dim=2, mri_dim=1, embedding_dim=3)
                model.model_ = MultimodalRiskNet(2, 1, fusion=method, embedding_dim=3)
                before = model.predict_risk(x)
                fixed = analysis.uniform_copy(model)
                fixed_risk = fixed.predict_risk(x)
                np.testing.assert_array_equal(model.predict_risk(x), before)
                with torch.no_grad():
                    for p in model.model_.fusion.parameters():
                        p.zero_()
                np.testing.assert_allclose(model.predict_weights(x), .5)
                np.testing.assert_allclose(fixed_risk, model.predict_risk(x), atol=1e-7)


if __name__ == "__main__":
    unittest.main()
