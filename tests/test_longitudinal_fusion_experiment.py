"""Partition, early-stopping and paired inference checks for the fusion experiment."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from scripts.longitudinal_survival.fusion import run_experiment as exp
from scripts.longitudinal_survival.metrics import compute_counting_process_cindex


class FusionExperimentTest(unittest.TestCase):
    def test_patient_partitions_are_disjoint_exhaustive_and_repeatable(self):
        split = pd.DataFrame({"RID": range(100), "fold": np.arange(100) % 5,
                              "patient_event_ad": np.arange(100) % 2})
        held = []
        for fold in range(5):
            tr, val, test = exp.split_fold(split, fold)
            self.assertEqual((tr, val, test), exp.split_fold(split.sample(frac=1, random_state=8), fold))
            self.assertEqual([len(tr), len(val), len(test)], [64, 16, 20])
            self.assertEqual(tr | val | test, set(split.RID))
            held.extend(test)
        self.assertCountEqual(held, split.RID)
        with self.assertRaises(ValueError):
            exp.split_fold(pd.concat([split, split.iloc[:1]]), 0)

    def test_best_validation_state_is_restored(self):
        torch.manual_seed(8)
        inputs = {name: torch.randn(4, 2, exp.MODEL[name + "_dim"])
                  for name in ("clin", "medicalnet", "synthseg")}
        for name in ("mask_clin", "mask_medicalnet", "mask_synthseg", "valid_mask"):
            inputs[name] = torch.ones(4, 2, dtype=torch.bool)
        y = SimpleNamespace(valid_mask=np.ones((4, 2), bool), t_start=np.zeros((4, 2)),
                            t_stop=np.ones((4, 2)), event_interval=np.ones((4, 2)))
        batch = SimpleNamespace(model_inputs=lambda: inputs, timeline=y, cox_loss=lambda risk: risk.square().mean())
        with patch.object(exp, "compute_counting_process_cindex", side_effect=[0.7, 0.68, 0.69, 0.7]):
            model, best, history = exp.fit_model("attention", 0, batch, batch, max_epochs=8, patience=2)
            expected, _, _ = exp.fit_model("attention", 0, batch, batch, max_epochs=1)
        self.assertEqual((best, len(history)), (1, 3))
        self.assertFalse(model.training)
        torch.testing.assert_close(model.state_dict(), expected.state_dict())

    def test_paired_bootstrap_matches_explicit_patient_resampling_with_ties(self):
        y = SimpleNamespace(
            rids=list(range(5)),
            valid_mask=np.array([[1, 0], [1, 1], [1, 0], [1, 0], [1, 1]], dtype=bool),
            t_start=np.array([[0, 0], [0, 1], [0, 0], [0, 0], [0, 2]]),
            t_stop=np.array([[2, 0], [1, 3], [2, 0], [4, 0], [2, 4]]),
            event_interval=np.array([[1, 1], [0, 1], [0, 0], [1, 0], [0, 1]]),
        )
        mean = np.array([[2, 9], [1, 1], [2, 9], [1, 9], [0, 2]])
        attn = np.array([[1, 9], [2, 2], [0, 9], [2, 9], [1, 1]])
        delta, draws = exp.paired_td_bootstrap(y, mean, attn, seed=8, draws=40)

        def explicit(idx):
            def score(risks):
                return compute_counting_process_cindex(*(
                    a[idx][y.valid_mask[idx]] for a in (y.t_start, y.t_stop, y.event_interval, risks)
                ))
            return score(attn) - score(mean)

        self.assertAlmostEqual(delta, explicit(np.arange(5)))
        counts = np.random.default_rng(8).multinomial(5, np.full(5, 0.2), size=40)
        expected = [explicit(np.repeat(np.arange(5), c)) for c in counts]
        np.testing.assert_allclose(draws, expected, atol=1e-12, equal_nan=True)


if __name__ == "__main__":
    unittest.main()
