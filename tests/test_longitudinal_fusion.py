"""Synthetic checks for visit-level clinical, MedicalNet and SynthSeg fusion."""
from __future__ import annotations

from itertools import product
import math
import unittest

import numpy as np
import pandas as pd
import torch

from scripts.longitudinal_survival.dataset import BASE_FEATURE_COLS, FoldClinicalPreprocessor
from scripts.longitudinal_survival.fusion import (
    MODALITIES,
    MaskedModalityFusion,
    assemble_fusion_sequences,
    fit_fusion_synthseg,
)
from scripts.longitudinal_survival.synthseg_features import SYNTHSEG_CROSS_SECTIONAL_COLS


class MaskedModalityFusionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.layer = MaskedModalityFusion(clin_dim=3, medicalnet_dim=4, synthseg_dim=2, hidden_dim=6)
        self.features = [torch.randn(2, 4, d) for d in (3, 4, 2)]
        self.present = torch.tensor(list(product([False, True], repeat=3))).reshape(2, 4, 3)
        self.valid = torch.ones(2, 4, dtype=torch.bool)

    def test_all_eight_source_combinations_and_order(self):
        self.assertEqual(MODALITIES, ("clinical", "medicalnet", "synthseg"))
        masks = self.present.float().unbind(-1)
        z, w = self.layer(*self.features, *masks, self.valid, return_weights=True)
        self.assertEqual(z.shape, (2, 4, 6))
        self.assertEqual(w.shape, (2, 4, 3))
        torch.testing.assert_close(self.layer(*self.features, *masks, self.valid), z)
        torch.testing.assert_close(w.sum(-1), self.present.any(-1).float())
        self.assertTrue(torch.all(w[~self.present] == 0))
        self.assertTrue(torch.all(w[self.present] > 0))
        self.assertTrue(torch.all(z[0, 0] == 0))
        for b, t in product(range(2), range(4)):
            ids = self.present[b, t].nonzero().flatten().tolist()
            if len(ids) == 1:
                i = ids[0]
                token = torch.tanh(self.layer.encoders[MODALITIES[i]](self.features[i][b, t]))
                torch.testing.assert_close(z[b, t], token)
                self.assertEqual(w[b, t, i].item(), 1.)

    def test_exact_scaled_dot_product_on_two_and_three_sources(self):
        z, w = self.layer(*self.features, *self.present.unbind(-1), self.valid, return_weights=True)
        for t in (2, 3):
            ids = self.present[1, t].nonzero().flatten().tolist()
            masked = torch.zeros(3, 6)
            for i in ids:
                masked[i] = torch.tanh(self.layer.encoders[MODALITIES[i]](self.features[i][1, t]))
            q = self.layer.query(masked.flatten())
            expected = torch.softmax((masked[ids] @ q) / math.sqrt(6), dim=0)
            torch.testing.assert_close(w[1, t, ids], expected)
            torch.testing.assert_close(z[1, t], expected @ masked[ids])

    def test_padding_overrides_flags_and_missing_nan_has_zero_gradient(self):
        self.valid[1, -1] = False
        active = self.present & self.valid.unsqueeze(-1)
        args = (*self.present.unbind(-1), self.valid)
        expected = self.layer(*self.features, *args, return_weights=True)
        dirty = [x.masked_fill(~m.unsqueeze(-1), float("nan")).requires_grad_()
                 for x, m in zip(self.features, active.unbind(-1))]
        z, w = self.layer(*dirty, *args, return_weights=True)
        torch.testing.assert_close((z, w), expected)
        self.assertTrue(torch.all(z[1, -1] == 0))
        self.assertTrue(torch.all(w[1, -1] == 0))
        z.square().sum().backward()
        for x, m in zip(dirty, active.unbind(-1)):
            self.assertTrue(torch.all(x.grad[~m] == 0))
            self.assertTrue(torch.isfinite(x.grad).all())
        for param in self.layer.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0.)

    def test_zero_is_observed_and_empty_batch_rows_are_safe_in_backward(self):
        zeros = [torch.zeros_like(x) for x in self.features]
        full = [self.valid] * 3
        _, w = self.layer(*zeros, *full, self.valid, return_weights=True)
        self.assertTrue(torch.all(w > 0))
        z, w = self.layer(*zeros, *full, ~self.valid, return_weights=True)
        self.assertTrue(torch.all(z == 0))
        self.assertTrue(torch.all(w == 0))
        (z.sum() + w.sum()).backward()
        for param in self.layer.parameters():
            self.assertTrue(torch.all(param.grad == 0))

    def test_no_future_or_other_patient_influence(self):
        args = [self.valid] * 4
        z, w = self.layer(*self.features, *args, return_weights=True)
        for x in self.features:
            x[1] = 100.
            x[0, 2:] = -100.
        z2, w2 = self.layer(*self.features, *args, return_weights=True)
        torch.testing.assert_close(z[0, :2], z2[0, :2])
        torch.testing.assert_close(w[0, :2], w2[0, :2])

    def test_rejects_misaligned_or_invalid_inputs(self):
        with self.assertRaises(ValueError):
            MaskedModalityFusion(clin_dim=0)
        c, m, s = self.features
        masks = [self.valid] * 4
        with self.assertRaisesRegex(ValueError, "medicalnet"):
            self.layer(c, m[:, :-1], s, *masks)
        with self.assertRaisesRegex(ValueError, "masks"):
            self.layer(c, m, s, self.valid.unsqueeze(-1), *masks[1:])
        with self.assertRaisesRegex(ValueError, "binary"):
            self.layer(c, m, s, self.valid.float() * 0.5, *masks[1:])
        with self.assertRaisesRegex(ValueError, "dtype"):
            self.layer(c, m, s.double(), *masks)


class FusionSequenceBatchTest(unittest.TestCase):
    def setUp(self):
        # Visit 2 of the first patient carries old biomarkers but has no scan.
        # Visit 3 has a MedicalNet vector only, patient 2 has SynthSeg only.
        self.events = pd.DataFrame([
            dict(RID=rid, event_order=k, months_from_first_mci=k, mri_image_id=image,
                 mask_clin=clin, mask_mri=int(bool(image)), t_start=k, t_stop=k+1,
                 event_interval=0, patient_time_months=4., patient_event_ad=0,
                 **dict.fromkeys(BASE_FEATURE_COLS, float(k)))
            for rid, k, image, clin in [(1, 0, "I1", 1), (1, 1, "", 1),
                                         (1, 2, "I2", 0), (2, 0, "3", 0)]
        ]).sample(frac=1, random_state=1)
        self.med = {"I1": np.ones(4), "I2": np.zeros(4)}
        self.bio = {f"I{i}": dict.fromkeys(SYNTHSEG_CROSS_SECTIONAL_COLS, float(i)) for i in (1, 3)}
        self.clin_prep = FoldClinicalPreprocessor(include_mri_time_delta=False).fit(self.events)
        self.ss_prep = fit_fusion_synthseg(self.events, self.bio)

    def test_scaler_counts_only_current_scans_in_training(self):
        # The two actual scans have values 1 and 3. Both later visits of
        # patient 1 carry value 1, but must not change the training statistics.
        col = SYNTHSEG_CROSS_SECTIONAL_COLS[0]
        self.assertEqual(self.ss_prep.means_[col], 2.0)
        self.assertEqual(self.ss_prep.stds_[col], 1.0)
        train = self.events.loc[self.events.RID == 1]
        prep = fit_fusion_synthseg(train, self.bio)
        self.assertEqual(prep.means_[col], 1.0)

    def test_current_scan_only_and_aligned_masks(self):
        batch = assemble_fusion_sequences(
            self.events, self.clin_prep, medicalnet_lookup=self.med, medicalnet_dim=4,
            synthseg_biomarkers=self.bio, synthseg_preprocessor=self.ss_prep,
        )
        self.assertEqual(batch.timeline.rids, [1, 2])
        inputs = batch.model_inputs()
        self.assertEqual(inputs["synthseg"].shape, (2, 3, 15))
        self.assertEqual(inputs["valid_mask"].tolist(), [[True, True, True], [True, False, False]])
        self.assertEqual(inputs["mask_medicalnet"].tolist(), [[1, 0, 1], [0, 0, 0]])
        self.assertEqual(inputs["mask_synthseg"].tolist(), [[1, 0, 0], [1, 0, 0]])
        self.assertTrue(torch.all(inputs["synthseg"][~inputs["mask_synthseg"]] == 0))
        self.assertLess(inputs["synthseg"][0, 0, 0].item(), 0.)
        self.assertGreater(inputs["synthseg"][1, 0, 0].item(), 0.)
        layer = MaskedModalityFusion(clin_dim=17, medicalnet_dim=4)
        z, w = layer(**inputs, return_weights=True)
        self.assertEqual(z.shape, (2, 3, 48))
        torch.testing.assert_close(w[0, 1:], torch.tensor([[1., 0., 0.], [0., 1., 0.]]))
        torch.testing.assert_close(w[1, 0], torch.tensor([0., 0., 1.]))
        self.assertTrue(torch.all(w[1, 1:] == 0))

    def test_optional_sources_and_incomplete_configuration(self):
        batch = assemble_fusion_sequences(self.events, self.clin_prep)
        inputs = batch.model_inputs()
        z, w = MaskedModalityFusion(clin_dim=17)(**inputs, return_weights=True)
        self.assertEqual(inputs["medicalnet"].shape[-1], 512)
        torch.testing.assert_close(w[..., 0], inputs["mask_clin"])
        self.assertTrue(torch.all(w[..., 1:] == 0))
        self.assertTrue(torch.all(z[inputs["mask_clin"] == 0] == 0))
        with self.assertRaisesRegex(ValueError, "both SynthSeg"):
            assemble_fusion_sequences(self.events, self.clin_prep, synthseg_biomarkers=self.bio)
        with self.assertRaisesRegex(ValueError, "unique"):
            assemble_fusion_sequences(pd.concat([self.events, self.events]), self.clin_prep)


if __name__ == "__main__":
    unittest.main()
