"""Shared encoding and mask handling for a single visit at a time."""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn

from ..synthseg_features import SYNTHSEG_ALL_FEATURE_COLS

MODALITIES = ("clinical", "medicalnet", "synthseg")


class MaskedFusionBase(nn.Module, ABC):
    """Encode (B, T, D_i) inputs into (B, T, 3, H) without mixing visits.

    Mask order is always clinical, MedicalNet, SynthSeg. A zero-valued
    feature vector can be observed. Availability comes only from masks.
    """

    def __init__(
        self,
        *,
        clin_dim: int,
        medicalnet_dim: int = 512,
        synthseg_dim: int = len(SYNTHSEG_ALL_FEATURE_COLS),
        hidden_dim: int = 48,
    ) -> None:
        super().__init__()
        dims = (clin_dim, medicalnet_dim, synthseg_dim)
        if min(*dims, hidden_dim) < 1:
            raise ValueError("All input dimensions and hidden_dim must be positive.")
        self.hidden_dim = self.output_dim = hidden_dim
        self.encoders = nn.ModuleDict({
            name: nn.Linear(dim, hidden_dim) for name, dim in zip(MODALITIES, dims)
        })

    def forward(
        self,
        clin: Tensor,
        medicalnet: Tensor,
        synthseg: Tensor,
        mask_clin: Tensor,
        mask_medicalnet: Tensor,
        mask_synthseg: Tensor,
        valid_mask: Tensor,
        *,
        return_weights: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Return fused visits, optionally with per-source weights (B, T, 3)."""
        if valid_mask.ndim != 2:
            raise ValueError("valid_mask must have shape (B, T).")
        masks = (mask_clin, mask_medicalnet, mask_synthseg, valid_mask)
        if any(m.shape != valid_mask.shape or m.device != clin.device for m in masks):
            raise ValueError("All masks must match (B, T) and the input device.")
        flags = torch.stack(masks, dim=-1)
        if flags.dtype != torch.bool and not ((flags == 0) | (flags == 1)).all():
            raise ValueError("Masks must be binary (0 or 1).")
        flags = flags.bool()
        available = flags[..., :-1] & flags[..., -1:]

        tokens = []
        for name, x, present in zip(MODALITIES, (clin, medicalnet, synthseg), available.unbind(-1)):
            encoder = self.encoders[name]
            if x.shape != (*valid_mask.shape, encoder.in_features):
                raise ValueError(f"{name} must have shape (B, T, {encoder.in_features}).")
            if not x.is_floating_point() or x.device != clin.device or x.dtype != clin.dtype:
                raise ValueError("Features must share a floating-point dtype and device.")
            absent = ~present.unsqueeze(-1)
            # Zero before Linear for finite gradients even with NaN placeholders,
            # then again after encoding so the bias of a missing source cannot leak.
            clean = x.masked_fill(absent, 0.0)
            z = torch.tanh(encoder(clean))
            tokens.append(z.masked_fill(absent, 0.0))

        fused, weights = self._fuse(torch.stack(tokens, dim=-2), available)
        return (fused, weights) if return_weights else fused

    @abstractmethod
    def _fuse(self, tokens: Tensor, available: Tensor) -> tuple[Tensor, Tensor]:
        """Combine only the available sources at the same visit."""
