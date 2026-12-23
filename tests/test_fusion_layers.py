"""Kiểm thử các lớp fusion trên dữ liệu giả, không cần ảnh ADNI."""
import math
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Fusion layers require PyTorch.") from exc

from deepsurv_mlp.fusion.additive_attention import AdditiveAttentionFusion
from deepsurv_mlp.fusion.attention_fusion import AttentionFusion
from deepsurv_mlp.fusion.early_fusion import EarlyFusion
from deepsurv_mlp.fusion.encoders import ModalityEncoders
from deepsurv_mlp.fusion.gated_fusion import GatedFusion
from deepsurv_mlp.fusion.global_weighted_fusion import GlobalWeightedFusion
from deepsurv_mlp.fusion.mean_fusion import MeanFusion
from deepsurv_mlp.fusion.residual_attention import ResidualAttentionFusion


LAYERS = (EarlyFusion, MeanFusion, GlobalWeightedFusion, GatedFusion, AttentionFusion,
          AdditiveAttentionFusion, ResidualAttentionFusion)


class FusionLayersTest(unittest.TestCase):
    def test_mean_splits_inputs_and_gradients_equally(self):
        layer = MeanFusion(3)
        c = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        m = torch.randn_like(c, requires_grad=True)
        fused, weights = layer(c, m, return_weights=True)
        torch.testing.assert_close(fused, (c + m) / 2)
        torch.testing.assert_close(weights, c.new_full((2, 2), .5))
        self.assertEqual(list(layer.parameters()), [])
        fused.sum().backward()
        for x in (c, m):
            torch.testing.assert_close(x.grad, torch.full_like(x, .5))

    def test_global_starts_at_mean_and_learns_one_shared_ratio(self):
        layer = GlobalWeightedFusion(3).double()
        c = torch.tensor([[1., 2., 3.], [2., 5., 6.]], dtype=torch.float64)
        m = torch.zeros_like(c)
        self.assertEqual(sum(p.numel() for p in layer.parameters()), 1)
        torch.testing.assert_close(layer(c, m), MeanFusion(3)(c, m))
        optimizer = torch.optim.SGD(layer.parameters(), lr=.1)
        (layer(c, m) - c).square().mean().backward()
        optimizer.step()
        _, weights = layer(c, m, return_weights=True)
        self.assertGreater(weights[0, 0].item(), .5)
        torch.testing.assert_close(weights[0], weights[1])
        with torch.no_grad():
            layer.logit.fill_(math.log(3))
        fused, weights = layer(c, m, return_weights=True)
        torch.testing.assert_close(weights, c.new_tensor([[.75, .25], [.75, .25]]))
        torch.testing.assert_close(fused, .75 * c + .25 * m)

    def test_early_fusion_preserves_column_order(self):
        c = torch.tensor([[1., 2.]])
        m = torch.tensor([[3., 4.]])
        layer = EarlyFusion(2)
        fused, weights = layer(c, m, return_weights=True)
        torch.testing.assert_close(fused, torch.tensor([[1., 2., 3., 4.]]))
        self.assertEqual(layer.output_dim, 4)
        self.assertIsNone(weights)
        self.assertEqual(sum(p.numel() for p in layer.parameters()), 0)

    def test_gate_uses_both_inputs_and_complementary_weights(self):
        layer = GatedFusion(1)
        with torch.no_grad():
            layer.gate.weight.copy_(torch.tensor([[math.log(3), -math.log(3)]]))
            layer.gate.bias.zero_()
        c = torch.tensor([[1.], [0.], [1.]])
        m = torch.tensor([[0.], [1.], [1.]])
        fused, weights = layer(c, m, return_weights=True)
        torch.testing.assert_close(weights, torch.tensor([[.75, .25], [.25, .75], [.5, .5]]))
        torch.testing.assert_close(fused, torch.tensor([[.75], [.75], [1.]]))

    def test_attention_matches_pytorch_scaled_dot_product(self):
        c = torch.tensor([[1., 0.], [2., -1.], [0., 0.]])
        m = torch.tensor([[0., 1.], [3., 1.], [0., 0.]])
        layer = AttentionFusion(2)
        fused, weights = layer(c, m, return_weights=True)
        query = layer.query(torch.cat((c, m), dim=1))[:, None, :]
        tokens = torch.stack((c, m), dim=1)
        expected = torch.nn.functional.scaled_dot_product_attention(query, tokens, tokens)
        torch.testing.assert_close(fused, expected[:, 0, :])
        torch.testing.assert_close(weights[2], torch.tensor([.5, .5]))
        torch.testing.assert_close(fused, weights[:, :1] * c + weights[:, 1:] * m)

    def test_additive_attention_scores_each_source_with_the_same_query(self):
        layer = AdditiveAttentionFusion(2).double()
        c = torch.tensor([[1., 2.], [3., -1.]], dtype=torch.float64)
        m = torch.tensor([[-2., 0.], [3., -1.]], dtype=torch.float64)
        with torch.no_grad():
            layer.score.weight.copy_(c.new_tensor([[2., -1.]]))
        q = layer.query(torch.cat((c, m), dim=1))
        scores = [2 * torch.tanh(z[:, 0] + q[:, 0]) - torch.tanh(z[:, 1] + q[:, 1])
                  for z in (c, m)]
        expected = torch.stack(scores, dim=1).softmax(dim=1)
        fused, weights = layer(c, m, return_weights=True)
        torch.testing.assert_close(weights, expected)
        torch.testing.assert_close(weights[1], c.new_tensor([.5, .5]))
        torch.testing.assert_close(fused, expected[:, :1] * c + expected[:, 1:] * m)

    def test_residual_preserves_early_fusion_when_attention_is_uniform(self):
        layer = ResidualAttentionFusion(2)
        c, m = torch.randn(3, 2), torch.randn(3, 2)
        with torch.no_grad():
            layer.query.weight.zero_()
            layer.query.bias.zero_()
        self.assertEqual(layer.output_dim, 4)
        torch.testing.assert_close(layer(c, m), EarlyFusion(2)(c, m))

    def test_residual_uses_softmax_before_adding_the_skip_connection(self):
        layer = ResidualAttentionFusion(1)
        c, m = torch.tensor([[2.], [1.]]), torch.tensor([[1.], [2.]])
        with torch.no_grad():
            layer.query.weight.zero_()
            layer.query.bias.fill_(math.log(3))
        fused, weights = layer(c, m, return_weights=True)
        torch.testing.assert_close(weights, torch.tensor([[.75, .25], [.25, .75]]))
        torch.testing.assert_close(fused, torch.tensor([[2.5, .75], [.75, 2.5]]))

    def test_each_person_is_independent_of_batch_composition(self):
        c, m = torch.randn(5, 3), torch.randn(5, 3)
        for cls in LAYERS:
            with self.subTest(layer=cls.__name__):
                layer = cls(3)
                fused, weights = layer(c, m, return_weights=True)
                self.assertEqual(fused.shape, (5, layer.output_dim))
                torch.testing.assert_close(fused, layer(c, m))
                single, one_weight = layer(c[:1], m[:1], return_weights=True)
                torch.testing.assert_close(single, fused[:1])
                if cls is not EarlyFusion:
                    self.assertEqual(weights.shape, (5, 2))
                    self.assertTrue((weights >= 0).all())
                    torch.testing.assert_close(weights.sum(1), torch.ones(5))
                    torch.testing.assert_close(one_weight, weights[:1])

    def test_gradients_reach_encoders_and_fusion_parameters(self):
        for cls in LAYERS:
            with self.subTest(layer=cls.__name__):
                encoders = ModalityEncoders()
                layer = cls()
                c, m = encoders(torch.randn(6, 9), torch.randn(6, 5))
                out = layer(c, m)
                out.square().mean().backward()
                for module in (encoders, layer):
                    for p in module.parameters():
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(p.grad.isfinite().all())
                        self.assertGreater(p.grad.norm().item(), 0)

    def test_rejects_invalid_shapes_and_types(self):
        for cls in LAYERS:
            with self.subTest(layer=cls.__name__):
                with self.assertRaises(ValueError):
                    cls(0)
                layer = cls(3)
                c = torch.ones(4, 3)
                for m in (torch.ones(1, 3), torch.ones(4, 2), c.unsqueeze(1), c.double()):
                    with self.assertRaises(ValueError):
                        layer(c, m)
                with self.assertRaises(ValueError):
                    layer(c[:, :2], c[:, :2])
                with self.assertRaises(ValueError):
                    layer(c.long(), c.long())


if __name__ == "__main__":
    unittest.main()
