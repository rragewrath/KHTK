"""Kiểm tra KL, che nguồn và ghép cặp bằng dữ liệu giả."""

import math
import unittest

import numpy as np
import pandas as pd

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Regularized attention requires PyTorch.") from exc

from deepsurv_mlp.fusion.regularization import attention_kl, drop_modality
from deepsurv_mlp.multimodal_deepsurv import MultimodalDeepSurv
from scripts.modeling import run_regularized_attention as experiment


class RegularizationTest(unittest.TestCase):
    def test_drop_one_source_per_row_without_rescaling_or_changing_rng(self):
        c = torch.full((4096, 3), 2.)
        m = torch.full((4096, 5), 3.)
        rng = torch.Generator().manual_seed(42)
        original = torch.random.get_rng_state()
        masked_c, masked_m, complete = drop_modality(c, m, .2, generator=rng)
        self.assertTrue(torch.equal(original, torch.random.get_rng_state()))
        self.assertTrue((c == 2).all() and (m == 3).all())
        hidden_c = (masked_c == 0).all(dim=1)
        hidden_m = (masked_m == 0).all(dim=1)
        self.assertFalse((hidden_c & hidden_m).any())
        self.assertTrue(torch.equal(complete, ~(hidden_c | hidden_m)))
        torch.testing.assert_close(masked_c[~hidden_c], c[~hidden_c])
        torch.testing.assert_close(masked_m[~hidden_m], m[~hidden_m])
        for mask in (hidden_c, hidden_m):
            self.assertAlmostEqual(mask.float().mean().item(), .1, delta=.02)
        a, b, keep = drop_modality(c, m, 0, generator=rng)
        self.assertTrue(keep.all())
        torch.testing.assert_close(a, c)
        torch.testing.assert_close(b, m)

    def test_kl_uses_unmasked_denominator_and_has_gradients(self):
        w = torch.tensor([[.5, .5], [.8, .2], [1., 0.]], dtype=torch.float64, requires_grad=True)
        loss = attention_kl(w, torch.tensor([True, True, False]))
        self.assertAlmostEqual(loss.item(), (.8 * math.log(1.6) + .2 * math.log(.4)) / 2)
        self.assertAlmostEqual(attention_kl(w[:1]).item(), 0)
        self.assertAlmostEqual(attention_kl(w[2:]).item(), math.log(2))
        loss.backward()
        self.assertTrue(torch.isfinite(w.grad).all())
        self.assertTrue((w.grad[2] == 0).all())
        self.assertGreater(w.grad[1, 0], w.grad[1, 1])
        empty = attention_kl(w, torch.zeros(3, dtype=torch.bool))
        self.assertEqual(empty.item(), 0)
        self.assertTrue((torch.autograd.grad(empty, w)[0] == 0).all())

    def test_invalid_settings(self):
        for value in (-1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                MultimodalDeepSurv(attention_lambda=value)
        for value in (-1, np.nan, 1., 1.1):
            with self.assertRaises(ValueError):
                MultimodalDeepSurv(modality_dropout=value)
        with self.assertRaises(ValueError):
            MultimodalDeepSurv("early", attention_lambda=.1)
        for args in (["--attention-lambda", "0"], ["--modality-dropout", "0"], ["--workers", "0"]):
            with self.assertRaises(ValueError):
                experiment.settings(experiment.parse_args(args))

    def test_paired_changes_match_fold_not_row_order_and_handle_undefined_ranks(self):
        rows = []
        for fold in (1, 2):
            for variant in ("control", "kl", "dropout", "combined"):
                delta = .01 if variant == "kl" else 0
                rows.append(dict(fold=fold, variant=variant, model="residual",
                                 c_index=fold / 3 + delta, ibs_0_36m=.1 - delta,
                                 mean_person_sd=.1 - delta, mri_sd=.2,
                                 rho_weight=np.nan if fold == 2 else .1 + delta, rho_risk=.9,
                                 switch_fraction=.3, agreement=.5, rho_gap=.2))
        df = pd.DataFrame(rows).sample(frac=1, random_state=17)
        changes, summary = experiment.paired_changes(df)
        self.assertEqual(len(changes), 6)
        kl = summary.set_index("variant").loc["kl"]
        self.assertAlmostEqual(kl.delta_c_index, .01)
        self.assertEqual(kl.c_higher, 2)
        self.assertEqual(kl.ibs_lower, 2)
        self.assertEqual(kl.sd_lower, 2)
        self.assertEqual(kl.rho_defined, 1)
        self.assertEqual(kl.rho_higher, 1)
        with self.assertRaises(ValueError):
            experiment.paired_changes(df.iloc[1:])
        with self.assertRaises(ValueError):
            experiment.paired_changes(pd.concat([df, df.iloc[:1]]))


if __name__ == "__main__":
    unittest.main()
