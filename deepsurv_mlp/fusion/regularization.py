"""Regularization của attention khi huấn luyện trên hai nguồn đã chuẩn hóa."""

import math

import torch
from torch import Tensor

MASK_SEED_OFFSET = 1_000_000


def validate_regularization(attention_lambda: float, modality_dropout: float) -> None:
    if not math.isfinite(attention_lambda) or attention_lambda < 0:
        raise ValueError("attention_lambda must be finite and nonnegative.")
    if not 0 <= modality_dropout < 1:
        raise ValueError("modality_dropout must be in [0, 1).")


def drop_modality(clinical: Tensor, mri: Tensor, probability: float, *,
                  generator: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
    """Che tối đa một nguồn cho mỗi hàng. Trả thêm cờ giữ đủ cả hai nguồn."""
    draw = torch.rand(len(clinical), device=clinical.device, generator=generator)
    mask_c = draw < probability / 2
    mask_m = (draw >= probability / 2) & (draw < probability)
    # Vector 0 là mốc trung bình train. Giữ nguyên thang đo của nhánh còn lại.
    return (clinical.masked_fill(mask_c[:, None], 0),
            mri.masked_fill(mask_m[:, None], 0), draw >= probability)


def attention_kl(weights: Tensor, complete: Tensor | None = None) -> Tensor:
    """KL(w || [0.5, 0.5]) trung bình trên các hàng còn đủ hai nguồn."""
    log_ratio = (2 * weights).clamp_min(torch.finfo(weights.dtype).tiny).log()
    penalty = (weights * log_ratio).sum(dim=1)
    if complete is None:
        return penalty.mean()
    # Batch bị che toàn bộ vẫn học bằng Cox loss.
    return (penalty * complete).sum() / complete.sum().clamp_min(1)
