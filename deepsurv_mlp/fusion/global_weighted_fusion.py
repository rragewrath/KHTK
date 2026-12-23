"""Đối chứng học một tỷ lệ kết hợp dùng chung cho mọi người trong một mô hình."""
import torch
from torch import Tensor, nn

from ._base import FusionBase


class GlobalWeightedFusion(FusionBase):
    """Một logit duy nhất cho tỷ lệ lâm sàng, khởi tạo hai nhánh bằng nhau."""

    def __init__(self, embedding_dim: int = 8):
        super().__init__(embedding_dim)
        self.logit = nn.Parameter(torch.zeros(()))

    def _fuse(self, z_clinical: Tensor, z_mri: Tensor) -> tuple[Tensor, Tensor]:
        clinical_weight = self.logit.sigmoid().to(z_clinical)
        mri_weight = 1 - clinical_weight
        fused = clinical_weight * z_clinical + mri_weight * z_mri
        weights = torch.stack((clinical_weight, mri_weight)).expand(z_clinical.shape[0], 2)
        return fused, weights
