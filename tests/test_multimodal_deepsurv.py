"""Small CPU tests of training and checkpointing, using only synthetic inputs."""
import tempfile
import unittest
from dataclasses import replace

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Multimodal DeepSurv requires PyTorch.") from exc

from deepsurv_mlp.deepsurv import DeepSurv, cox_ph_loss
from deepsurv_mlp.fusion.inputs import FusionSplit
from deepsurv_mlp.fusion.regularization import attention_kl, drop_modality
from deepsurv_mlp.multimodal_deepsurv import FUSIONS, MultimodalDeepSurv, MultimodalRiskNet


def synthetic_split(seed):
    rng = np.random.default_rng(seed)
    return FusionSplit(
        rid=np.arange(8) + 10 * seed,
        clinical=rng.normal(size=(8, 4)).astype("float32"),
        mri=rng.normal(size=(8, 3)).astype("float32"),
        time=np.array([1, 2, 2, 3, 6, 9, 12, 18], dtype=float),
        event=np.array([1, 1, 0, 1, 0, 0, 1, 0]),
    )


class MultimodalDeepSurvTest(unittest.TestCase):
    def setUp(self):
        self.train = synthetic_split(0)
        self.val = synthetic_split(1)

    def test_joint_training_and_survival(self):
        for method in FUSIONS:
            with self.subTest(method=method):
                torch.manual_seed(3)
                initial = MultimodalRiskNet(4, 3, fusion=method, embedding_dim=5)
                model = MultimodalDeepSurv(method, embedding_dim=5, seed=3, max_epochs=5)
                model.fit(self.train, self.val)
                # The optimizer must update both branches, the fusion layer and the head.
                before = initial.state_dict()
                for name, param in model.model_.named_parameters():
                    self.assertFalse(torch.equal(param, before[name]), name)
                self.assertFalse(model.model_.training)
                risk = model.predict_risk(self.val)
                self.assertEqual(risk.shape, (8,))
                loss = cox_ph_loss(torch.from_numpy(risk), torch.from_numpy(self.val.time),
                                   torch.from_numpy(self.val.event))
                self.assertAlmostEqual(loss.item(), min(model.history_["val_loss"]), places=5)
                np.testing.assert_array_equal(model.baseline_times_, [1, 2, 3, 12])
                survival = model.predict_survival(self.val, [0, 2, 4, 12])
                self.assertEqual(survival.shape, (8, 4))
                np.testing.assert_allclose(survival[:, 0], 1)
                self.assertTrue(np.all((survival >= 0) & (survival <= 1)))
                self.assertTrue(np.all(np.diff(survival, axis=1) <= 0))
                np.testing.assert_allclose(model.predict_event_prob(self.val, 12), 1 - survival[:, -1])

    def test_checkpoint_and_unlabelled_prediction(self):
        features = (self.val.clinical, self.val.mri)
        for method in FUSIONS:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                model = MultimodalDeepSurv(method, embedding_dim=6, hidden=(4, 2), max_epochs=3)
                model.fit(self.train, self.val)
                model.save(tmp)
                loaded = MultimodalDeepSurv.load(tmp)
                self.assertEqual(loaded.fusion, method)
                np.testing.assert_allclose(loaded.predict_risk(features), model.predict_risk(self.val))
                np.testing.assert_allclose(loaded.predict_survival(features, [1, 6, 12]),
                                           model.predict_survival(self.val, [1, 6, 12]))
                weights = loaded.predict_weights(features)
                if method == "early":
                    self.assertIsNone(weights)
                else:
                    np.testing.assert_allclose(weights, model.predict_weights(self.val))
                    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-6)

    def test_early_stopping_and_train_only_baseline(self):
        val = replace(self.val, time=self.val.time + 100)
        model = MultimodalDeepSurv(lr=0, max_epochs=10, patience=2).fit(self.train, val)
        self.assertEqual(model.best_epoch_, 0)
        self.assertEqual(len(model.history_["val_loss"]), 3)
        np.testing.assert_array_equal(model.baseline_times_, [1, 2, 3, 12])

    def test_rejects_invalid_inputs(self):
        model = MultimodalDeepSurv(max_epochs=2)
        with self.assertRaisesRegex(ValueError, "overlap"):
            model.fit(self.train, self.train)
        with self.assertRaisesRegex(ValueError, "at least one event"):
            model.fit(replace(self.train, event=np.zeros(8)), self.val)
        with self.assertRaisesRegex(ValueError, "feature count"):
            model.fit(self.train, replace(self.val, mri=self.val.mri[:, :2]))
        with self.assertRaisesRegex(ValueError, "fusion"):
            MultimodalDeepSurv(fusion="unknown")

    def test_combined_objective_only_affects_training(self):
        model = MultimodalDeepSurv("attention", dropout=0., attention_lambda=.35,
                                   modality_dropout=.4, seed=15, max_epochs=3)
        model.fit(self.train, self.val)
        val_risk = model.predict_risk(self.val)
        val_loss = cox_ph_loss(torch.from_numpy(val_risk), torch.from_numpy(self.val.time),
                               torch.from_numpy(self.val.event))
        self.assertAlmostEqual(val_loss.item(), min(model.history_["val_loss"]), places=5)
        features = model._feature_tensor(self.train)
        time = torch.from_numpy(self.train.time).float()
        event = torch.from_numpy(self.train.event).float()
        model.model_.train()
        state = model._mask_rng.get_state()
        c, m = torch.split(features, model.model_.input_dims, dim=1)
        c, m, present = drop_modality(c, m, .4, generator=model._mask_rng)
        risk, weights = model.model_(c, m, return_weights=True)
        expected = cox_ph_loss(risk, time, event) + .35 * attention_kl(weights, present)
        model._mask_rng.set_state(state)
        torch.testing.assert_close(model._training_loss(features, time, event), expected)
        np.testing.assert_array_equal(model.predict_risk(self.val), val_risk)

    def test_regularized_models_repeat_and_round_trip(self):
        for method in ("attention", "additive", "residual"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                model = MultimodalDeepSurv(method, attention_lambda=.1, modality_dropout=.2,
                                           seed=11, max_epochs=4)
                model.fit(self.train, self.val)
                before = model.predict_weights(self.val)
                survival = model.predict_survival(self.val, [1, 6, 12])
                model.fit(self.train, self.val)
                np.testing.assert_array_equal(model.predict_weights(self.val), before)
                model.save(tmp)
                restored = MultimodalDeepSurv.load(tmp)
                self.assertEqual((restored.attention_lambda, restored.modality_dropout), (.1, .2))
                np.testing.assert_array_equal(restored.predict_weights(self.val), before)
                np.testing.assert_array_equal(restored.predict_survival(self.val, [1, 6, 12]), survival)

    def test_original_clinical_deepsurv_still_round_trips(self):
        for hidden in ((), (4,)):
            with self.subTest(hidden=hidden), tempfile.TemporaryDirectory() as tmp:
                m = DeepSurv(hidden=hidden, max_epochs=2)
                m.fit(self.train.clinical, self.train.time, self.train.event)
                m.save(tmp)
                restored = DeepSurv.load(tmp)
                np.testing.assert_allclose(m.predict_risk(self.val.clinical),
                                           restored.predict_risk(self.val.clinical))


if __name__ == "__main__":
    unittest.main()
