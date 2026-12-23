"""End-to-end tests of masked visit fusion, causal GRU risk and Cox intervals."""
from __future__ import annotations

from itertools import product
import unittest

import numpy as np
import torch

from scripts.longitudinal_survival.dataset import PaddedSequenceBatch
from scripts.longitudinal_survival.fusion import (
    MODALITIES,
    FusionGRUSurvivalNet,
    FusionSequenceBatch,
    MaskedAttentionFusion,
    MaskedMeanFusion,
    MaskedModalityFusion,
)


def make_model(method):
    torch.manual_seed(42)
    return FusionGRUSurvivalNet(
        fusion=method, clin_dim=3, medicalnet_dim=4, synthseg_dim=2, hidden_dim=8,
    ).eval()


class FusionGRUTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(30)
        self.features = [torch.randn(2, 4, d) for d in (3, 4, 2)]
        self.valid = torch.ones(2, 4, dtype=torch.bool)
        self.present = torch.tensor(list(product([False, True], repeat=3))).reshape(2, 4, 3)

    def test_mean_all_availability_patterns(self):
        layer = MaskedMeanFusion(clin_dim=3, medicalnet_dim=4, synthseg_dim=2, hidden_dim=8)
        fused, w = layer(*self.features, *self.present.unbind(-1), self.valid, return_weights=True)
        for b, t in product(range(2), range(4)):
            ids = self.present[b, t].nonzero().flatten().tolist()
            expected = torch.zeros(3)
            if ids:
                expected[ids] = 1 / len(ids)
                tokens = [torch.tanh(layer.encoders[MODALITIES[i]](self.features[i][b, t]))
                          for i in ids]
                torch.testing.assert_close(fused[b, t], torch.stack(tokens).mean(0))
            else:
                self.assertTrue(fused[b, t].eq(0).all())
            torch.testing.assert_close(w[b, t], expected)

    def test_paired_initialization_and_uniform_attention_match_mean(self):
        mean, attn = make_model("mean"), make_model("attention")
        self.assertIs(MaskedModalityFusion, MaskedAttentionFusion)
        state = attn.state_dict()
        for key, value in mean.state_dict().items():
            torch.testing.assert_close(value, state[key], rtol=0, atol=0)
        self.assertEqual(set(state) - set(mean.state_dict()), {"fusion.query.weight", "fusion.query.bias"})
        torch.nn.init.zeros_(attn.fusion.query.weight)
        torch.nn.init.zeros_(attn.fusion.query.bias)
        args = (*self.features, *self.present.unbind(-1), self.valid)
        torch.testing.assert_close(mean(*args, return_weights=True), attn(*args, return_weights=True))

    def test_no_future_or_cross_patient_influence(self):
        for method in ("mean", "attention"):
            model = make_model(method)
            full = model(*self.features, *self.present.unbind(-1), self.valid, return_weights=True)
            for t in (1, 2, 3):
                first = [x[:1, :t] for x in (*self.features, *self.present.unbind(-1), self.valid)]
                prefix = model(*first, return_weights=True)
                torch.testing.assert_close(prefix, tuple(x[:1, :t] for x in full))

    def test_empty_visits_do_not_advance_gru_and_padding_has_zero_risk(self):
        # Patient 0 has an empty visit between true observations. Patient 1 is all padding.
        present = self.present.clone()
        present[0] = torch.tensor([[0, 0, 0], [1, 1, 1], [0, 0, 0], [0, 1, 1]])
        self.valid[1] = False
        for method in ("mean", "attention"):
            model = make_model(method)
            args = (*self.features, *present.unbind(-1), self.valid)
            risk, weights = model(*args, return_weights=True)
            self.assertEqual(risk.shape, (2, 4))
            self.assertEqual(weights.shape, (2, 4, 3))
            self.assertTrue(risk[1].eq(0).all() and weights[1].eq(0).all())
            self.assertEqual(risk[0, 0].item(), 0.)
            self.assertTrue(weights[0, [0, 2]].eq(0).all())
            self.assertEqual(risk[0, 1].item(), risk[0, 2].item())
            compact = model(*(x[:1, [1, 3]] for x in args))
            torch.testing.assert_close(risk[:1, [1, 3]], compact)

    def test_missing_nan_and_padding_do_not_affect_risk_or_gradient(self):
        self.valid[1, 3] = False
        active = self.present & self.valid.unsqueeze(-1)
        masks = (*self.present.unbind(-1), self.valid)
        for method in ("mean", "attention"):
            model = make_model(method)
            clean = model(*self.features, *masks)
            dirty = [x.masked_fill(~m.unsqueeze(-1), float("nan")).requires_grad_()
                     for x, m in zip(self.features, active.unbind(-1))]
            risk = model(*dirty, *masks)
            torch.testing.assert_close(risk, clean)
            risk.sum().backward()
            for x, m in zip(dirty, active.unbind(-1)):
                self.assertTrue(torch.isfinite(x.grad).all() and x.grad[~m].eq(0).all())
            self.assertEqual(risk[1, -1].item(), 0.)

    def test_invalid_configuration(self):
        with self.assertRaisesRegex(ValueError, "fusion"):
            make_model("max")
        with self.assertRaisesRegex(ValueError, "num_heads"):
            FusionGRUSurvivalNet(fusion="mean", clin_dim=3, hidden_dim=7, num_heads=4)


class FusionCoxTest(unittest.TestCase):
    def setUp(self):
        # At t=2 only (0,0) and (1,1) are at risk. The padded slot has a
        # deliberately non-empty interval and event to catch accidental use.
        rng = np.random.default_rng(13)
        valid = np.array([[True, False], [True, True]])
        timeline = PaddedSequenceBatch(
            rids=[1, 2], clin=rng.normal(size=(2, 2, 3)).astype("f"),
            mri=rng.normal(size=(2, 2, 4)).astype("f"),
            mask_clin=valid.astype("f"), mask_mri=valid.astype("f"), valid_mask=valid,
            t_start=np.array([[0, 0], [0, 1]], dtype="f"),
            t_stop=np.array([[2, 3], [1, 3]], dtype="f"),
            event_interval=np.array([[1, 1], [0, 0]], dtype="f"),
            months=np.array([[0, 0], [0, 1]], dtype="f"),
            patient_time=np.array([2, 3]), patient_event=np.array([1, 0]),
            mri_matched_events=3, mri_total_events=3,
        )
        self.batch = FusionSequenceBatch(timeline, rng.normal(size=(2, 2, 2)).astype("f"), valid)

    def test_exact_cox_loss_padding_and_no_events(self):
        risk = torch.tensor([[1., 100.], [15., 2.]], requires_grad=True)
        loss = self.batch.cox_loss(risk)
        torch.testing.assert_close(loss, torch.logsumexp(torch.tensor([1., 2.]), 0) - 1.)
        loss.backward()
        self.assertEqual(risk.grad[0, 1].item(), 0.)
        self.assertEqual(risk.grad[1, 0].item(), 0.)
        self.batch.timeline.event_interval.fill(0)
        self.assertEqual(self.batch.cox_loss(risk).item(), 0.)
        with self.assertRaisesRegex(ValueError, "risk"):
            self.batch.cox_loss(risk.flatten())

    def test_cox_gradient_reaches_encoders_gru_temporal_attention_and_query(self):
        inputs = self.batch.model_inputs()
        for method in ("mean", "attention"):
            model = make_model(method).train()
            risk = model(**inputs)
            self.batch.cox_loss(risk).backward()
            modules = [*model.fusion.encoders.values(), model.gru, model.attn, model.risk_head]
            if method == "attention":
                modules.append(model.fusion.query)
            for module in modules:
                grads = [p.grad for p in module.parameters()]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
                self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.)


if __name__ == "__main__":
    unittest.main()
