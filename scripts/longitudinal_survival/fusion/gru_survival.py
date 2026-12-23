"""Causal GRU survival after visit-level fusion of the three input streams."""
from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn

from ..models import CausalSelfAttentionBlock
from ..synthseg_features import SYNTHSEG_ALL_FEATURE_COLS
from .masked_modality_fusion import MaskedAttentionFusion, MaskedMeanFusion


class FusionGRUSurvivalNet(nn.Module):
    """Return one log-risk per interval, optionally with visit-level modality weights.

    Both variants use the same unidirectional GRU, causal temporal attention
    and linear risk head. Only the rule for combining sources differs.
    """

    def __init__(
        self,
        *,
        fusion: Literal["mean", "attention"],
        clin_dim: int,
        medicalnet_dim: int = 32,
        synthseg_dim: int = len(SYNTHSEG_ALL_FEATURE_COLS),
        hidden_dim: int = 48,
        num_heads: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if fusion not in ("mean", "attention"):
            raise ValueError("fusion must be 'mean' or 'attention'.")
        if hidden_dim < 1 or num_heads < 1 or hidden_dim % num_heads:
            raise ValueError("hidden_dim must be positive and divisible by positive num_heads.")

        # Initialize shared parameters before the extra query projection.
        # Resetting the seed before each variant then pairs all common weights.
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.attn = CausalSelfAttentionBlock(hidden_dim, num_heads=num_heads, dropout=dropout)
        self.risk_head = nn.Linear(hidden_dim, 1)
        layer = MaskedMeanFusion if fusion == "mean" else MaskedAttentionFusion
        self.fusion = layer(
            clin_dim=clin_dim, medicalnet_dim=medicalnet_dim,
            synthseg_dim=synthseg_dim, hidden_dim=hidden_dim,
        )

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
        """Use features and masks only. No outcomes or future visits enter the risk."""
        fused, weights = self.fusion(
            clin, medicalnet, synthseg, mask_clin, mask_medicalnet, mask_synthseg,
            valid_mask, return_weights=True,
        )
        # A zero input still updates a GRU through its biases. Compact observed
        # visits per patient so empty slots cannot change the hidden state.
        observed = weights.ne(0).any(dim=-1)
        positions = torch.arange(fused.size(1), device=fused.device)
        packed_mask = positions.unsqueeze(0) < observed.sum(dim=1, keepdim=True)
        packed = torch.zeros_like(fused)
        packed[packed_mask] = fused[observed]

        history, _ = self.gru(packed)
        states = self.attn(history, packed_mask)
        scores = self.risk_head(states).squeeze(-1)

        # Restore original Cox intervals. At a real visit with no new source
        # keep the last available risk. Padding and pre-observation risk are zero.
        last = observed.long().cumsum(dim=1) - 1
        risk = scores.gather(1, last.clamp_min(0))
        risk = risk.masked_fill(~valid_mask.bool() | (last < 0), 0.0)
        return (risk, weights) if return_weights else risk
