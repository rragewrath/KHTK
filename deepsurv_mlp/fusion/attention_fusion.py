"""Scaled dot-product attention giữa hai nguồn dữ liệu của cùng một người."""

import math

import torch
from torch import Tensor, nn

from ._base import FusionBase


class AttentionFusion(FusionBase):
    """Một query học từ cả hai nhánh, hai key/value là hai vector sau encoder.

    Softmax chạy trên hai nguồn của từng người. Mỗi hàng có hai trọng số
    theo thứ tự lâm sàng, MRI. Trọng số không biểu diễn vị trí vùng não.
    """

    def __init__(self, embedding_dim: int = 8):
        super().__init__(embedding_dim)
        self.query = nn.Linear(2 * embedding_dim, embedding_dim)
        self.scale = 1.0 / math.sqrt(embedding_dim)

    def _scores(self, tokens: Tensor, query: Tensor) -> Tensor:
        return (tokens * query.unsqueeze(1)).sum(dim=-1) * self.scale

    def _combine(self, tokens: Tensor, weights: Tensor) -> Tensor:
        return (tokens * weights.unsqueeze(-1)).sum(dim=1)

    def _fuse(self, z_clinical: Tensor, z_mri: Tensor) -> tuple[Tensor, Tensor]:
        tokens = torch.stack((z_clinical, z_mri), dim=1)  # (N, 2, D)
        query = self.query(torch.cat((z_clinical, z_mri), dim=1))  # (N, D)
        weights = torch.softmax(self._scores(tokens, query), dim=1)  # (N, 2)
        return self._combine(tokens, weights), weights
