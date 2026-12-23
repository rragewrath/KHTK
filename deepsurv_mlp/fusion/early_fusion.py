"""Ghép cột hai vector sau encoder để làm đối chứng cho các lớp có trọng số."""

import torch
from torch import Tensor

from ._base import FusionBase


class EarlyFusion(FusionBase):
    """Giữ nguyên thứ tự [lâm sàng, MRI], từ hai vector D thành một vector 2D."""

    def __init__(self, embedding_dim: int = 8):
        super().__init__(embedding_dim)
        self.output_dim = 2 * embedding_dim

    def _fuse(self, z_clinical: Tensor, z_mri: Tensor) -> tuple[Tensor, None]:
        return torch.cat((z_clinical, z_mri), dim=1), None
