"""Học một cổng sigmoid cho từng người từ cả hai nguồn dữ liệu."""

import torch
from torch import Tensor, nn

from ._base import FusionBase


class GatedFusion(FusionBase):
    """Cổng g quyết định trọng số lâm sàng. MRI nhận trọng số 1 - g."""

    def __init__(self, embedding_dim: int = 8):
        super().__init__(embedding_dim)
        self.gate = nn.Linear(2 * embedding_dim, 1)

    def _fuse(self, z_clinical: Tensor, z_mri: Tensor) -> tuple[Tensor, Tensor]:
        joined = torch.cat((z_clinical, z_mri), dim=1)
        g = torch.sigmoid(self.gate(joined))  # (N, 1)
        weights = torch.cat((g, 1 - g), dim=1)
        fused = g * z_clinical + (1 - g) * z_mri
        return fused, weights
