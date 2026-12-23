"""Đối chứng chia đều trọng số giữa hai nguồn dữ liệu."""
from torch import Tensor

from ._base import FusionBase


class MeanFusion(FusionBase):
    """Giữ trọng số 1/2 cho mỗi nhánh trong cả huấn luyện và dự báo."""

    def _fuse(self, z_clinical: Tensor, z_mri: Tensor) -> tuple[Tensor, Tensor]:
        weights = z_clinical.new_full((z_clinical.shape[0], 2), 0.5)
        return (z_clinical + z_mri) * 0.5, weights
