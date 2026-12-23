"""Strictly causal Longitudinal Multimodal GRU + Attention Survival model."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttentionBlock(nn.Module):
    """Single-head or multi-head strictly causal self-attention over visit history."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            num_heads = 1
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, H), valid_mask: (B, T) bool
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # (B, T, Nh, Dh)
        q = q.transpose(1, 2)  # (B, Nh, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, Nh, T, T)

        # Strictly causal mask: position t can ONLY attend to keys <= t
        causal_mask = torch.tril(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device)
        )  # (T, T)
        key_valid = valid_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
        allowed = causal_mask.unsqueeze(0).unsqueeze(0) & key_valid
        # Always allow self-attention on diagonal to avoid all-masked NaN on padded rows
        eye = torch.eye(seq_len, dtype=torch.bool, device=x.device).unsqueeze(0).unsqueeze(0)
        allowed = allowed | eye

        scores = scores.masked_fill(~allowed, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, dim)
        out = self.dropout(self.proj(out))
        return self.norm(x + out)


class LongitudinalMultimodalSurvivalNet(nn.Module):
    """Time-aware, modality-masked, strictly causal GRU + Attention DeepSurv network.

    Handles arbitrary sequences of CLIN_AND_MRI, CLIN_ONLY, and MRI_ONLY events
    and emits a causal log-hazard risk score at every event step t.
    """

    def __init__(
        self,
        *,
        clin_dim: int,
        mri_dim: int = 512,
        hidden_dim: int = 64,
        use_mri: bool = False,
        num_heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.use_mri = bool(use_mri)
        self.hidden_dim = int(hidden_dim)

        self.clin_encoder = nn.Sequential(
            nn.Linear(clin_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if self.use_mri:
            self.mri_encoder = nn.Sequential(
                nn.Linear(mri_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            fusion_in = hidden_dim * 2 + 2
        else:
            self.mri_encoder = None
            fusion_in = hidden_dim + 1

        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.attn = CausalSelfAttentionBlock(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.risk_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        clin: torch.Tensor,
        mri: torch.Tensor,
        mask_clin: torch.Tensor,
        mask_mri: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        mc = mask_clin.unsqueeze(-1)  # (B, T, 1)
        h_clin = self.clin_encoder(clin) * mc

        if self.use_mri and self.mri_encoder is not None:
            mm = mask_mri.unsqueeze(-1)  # (B, T, 1)
            h_mri = self.mri_encoder(mri) * mm
            fused_in = torch.cat([h_clin, h_mri, mc, mm], dim=-1)
        else:
            fused_in = torch.cat([h_clin, mc], dim=-1)

        z = self.fusion(fused_in)
        g, _ = self.gru(z)
        u = self.attn(g, valid_mask)
        risk = self.risk_head(u).squeeze(-1)  # (B, T)
        return risk
