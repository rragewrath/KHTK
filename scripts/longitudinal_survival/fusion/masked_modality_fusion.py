"""Uniform and learned weighting over observed sources at each visit."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..synthseg_features import SYNTHSEG_ALL_FEATURE_COLS
from .base import MODALITIES, MaskedFusionBase


def masked_softmax(scores: Tensor, available: Tensor) -> Tensor:
    """Normalize the final axis. Empty rows have zero mass and zero gradient."""
    logits = scores.masked_fill(~available, -torch.inf)
    # softmax([-inf, ... , -inf]) would produce NaNs, including in backward.
    logits = logits.masked_fill(~available.any(dim=-1, keepdim=True), 0.0)
    return logits.softmax(dim=-1).masked_fill(~available, 0.0)


class MaskedMeanFusion(MaskedFusionBase):
    """Equal weights for observed sources, zero for missing sources and padding."""

    def _fuse(self, tokens: Tensor, available: Tensor) -> tuple[Tensor, Tensor]:
        count = available.sum(dim=-1, keepdim=True).clamp_min(1)
        weights = available.to(tokens.dtype) / count
        return (weights.unsqueeze(-1) * tokens).sum(dim=-2), weights


class MaskedAttentionFusion(MaskedFusionBase):
    """Learn one query per visit from the three masked encoder outputs.

    The last axis of the returned weights follows MODALITIES. When only one
    source is available it receives weight 1. Padding and empty visits return
    exactly zero for both the fused representation and all three weights.
    """

    def __init__(
        self,
        *,
        clin_dim: int,
        medicalnet_dim: int = 512,
        synthseg_dim: int = len(SYNTHSEG_ALL_FEATURE_COLS),
        hidden_dim: int = 48,
    ) -> None:
        super().__init__(clin_dim=clin_dim, medicalnet_dim=medicalnet_dim,
                         synthseg_dim=synthseg_dim, hidden_dim=hidden_dim)
        self.query = nn.Linear(len(MODALITIES) * self.hidden_dim, self.hidden_dim)
        self.scale = 1.0 / math.sqrt(self.hidden_dim)

    def _fuse(self, tokens: Tensor, available: Tensor) -> tuple[Tensor, Tensor]:
        query = self.query(tokens.flatten(start_dim=-2))
        scores = (tokens * query.unsqueeze(-2)).sum(dim=-1) * self.scale
        weights = masked_softmax(scores, available)
        fused = (weights.unsqueeze(-1) * tokens).sum(dim=-2)
        return fused, weights


# Keep the original step-2 import working.
MaskedModalityFusion = MaskedAttentionFusion
