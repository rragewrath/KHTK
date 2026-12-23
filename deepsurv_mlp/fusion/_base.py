"""Giao diện chung cho các lớp kết hợp hai đầu ra của ModalityEncoders."""
from abc import ABC, abstractmethod

from torch import Tensor, nn


class FusionBase(nn.Module, ABC):
    """Nhận hai ma trận (N, D) cùng thứ tự RID, trả về (N, output_dim).

    Với return_weights=True, kết quả là (fused, weights). Hai cột của
    weights lần lượt ứng với lâm sàng và MRI. Early Fusion trả về None
    ở vị trí weights vì phép ghép cột không có trọng số.
    """

    def __init__(self, embedding_dim: int = 8):
        super().__init__()
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive.")
        self.embedding_dim = embedding_dim
        self.output_dim = embedding_dim

    def forward(
        self, z_clinical: Tensor, z_mri: Tensor, *, return_weights: bool = False
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        if z_clinical.ndim != 2 or z_clinical.shape[1] != self.embedding_dim:
            raise ValueError(f"Expected clinical embeddings of shape (N, {self.embedding_dim}).")
        if z_mri.shape != z_clinical.shape:
            raise ValueError("Clinical and MRI embeddings must have the same shape (N, D).")
        if z_clinical.device != z_mri.device or z_clinical.dtype != z_mri.dtype:
            raise ValueError("Both embeddings must have the same device and dtype.")
        if not z_clinical.is_floating_point():
            raise ValueError("Embeddings must be floating-point tensors.")

        fused, weights = self._fuse(z_clinical, z_mri)
        return (fused, weights) if return_weights else fused

    @abstractmethod
    def _fuse(self, z_clinical: Tensor, z_mri: Tensor) -> tuple[Tensor, Tensor | None]:
        """Kết hợp từng cặp vector của cùng một người."""
