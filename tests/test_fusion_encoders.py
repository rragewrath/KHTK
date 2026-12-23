"""Kiểm thử encoder bằng dữ liệu giả, không cần tải ảnh ADNI."""
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Fusion encoders require PyTorch.") from exc

from deepsurv_mlp.fusion.encoders import ModalityEncoders
from deepsurv_mlp.fusion.inputs import FusionSplit


class ModalityEncodersTest(unittest.TestCase):
    def test_default_shapes_and_branch_independence(self):
        model = ModalityEncoders()
        clinical, mri = torch.randn(4, 9), torch.randn(4, 5)
        c, m = model(clinical, mri)
        self.assertEqual(torch.stack((c, m), dim=1).shape, (4, 2, 8))
        torch.testing.assert_close(c, model(clinical, mri + 1)[0])
        torch.testing.assert_close(m, model(clinical + 1, mri)[1])

    def test_split_infers_pca_width_and_preserves_single_row(self):
        split = FusionSplit(
            rid=np.array(["001"]),
            clinical=np.ones((1, 9), dtype=np.float32),
            mri=np.ones((1, 10), dtype=np.float32),
            time=np.array([12.0]),
            event=np.array([1]),
        )
        model = ModalityEncoders.from_split(split, embedding_dim=4).double()
        c, m = model.encode_split(split)
        for output in (c, m):
            self.assertEqual(output.shape, (1, 4))
            self.assertEqual(output.dtype, torch.float64)
            self.assertTrue(output.requires_grad)

    def test_gradients_reach_both_branches(self):
        model = ModalityEncoders()
        c, m = model(torch.ones(3, 9), torch.ones(3, 5))
        (c + m).sum().backward()
        for layer in (model.clinical_encoder, model.mri_encoder):
            for param in layer.parameters():
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_rejects_incompatible_inputs(self):
        model = ModalityEncoders()
        for c_shape, m_shape in [((3, 8), (3, 5)), ((3, 9), (3, 10)),
                                 ((3, 9), (2, 5)), ((3, 9), (3, 1, 5))]:
            with self.subTest(clinical=c_shape, mri=m_shape), self.assertRaises(ValueError):
                model(torch.zeros(c_shape), torch.zeros(m_shape))
        with self.assertRaises(ValueError):
            ModalityEncoders(embedding_dim=0)


if __name__ == "__main__":
    unittest.main()
