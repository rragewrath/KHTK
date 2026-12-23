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


class ResidualGatedMultimodalSurvivalNet(nn.Module):
    """Clinical-anchored Residual Gated Causal GRU+Attention Survival model.

    Keeps a linear clinical residual skip + causal GRU+Attention clinical backbone
    (preserving strong baseline/landmark-0m and dynamic clinical performance), and
    adds a strictly causal, low-variance gated MRI residual branch that only activates
    once a patient has observed at least one MRI scan (never leaking MRI availability
    into the clinical branch).
    """

    def __init__(
        self,
        *,
        clin_dim: int,
        mri_dim: int = 32,
        hidden_dim: int = 48,
        use_mri: bool = True,
        mri_only: bool = False,
        num_heads: int = 4,
        dropout: float = 0.3,
        mri_dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.use_mri = bool(use_mri)
        self.mri_only = bool(mri_only)

        if not self.mri_only:
            self.clin_skip = nn.Linear(clin_dim, 1)
            self.clin_encoder = nn.Sequential(
                nn.Linear(clin_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.clin_gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
            self.clin_attn = CausalSelfAttentionBlock(hidden_dim, num_heads=num_heads, dropout=dropout)
            self.clin_head = nn.Linear(hidden_dim, 1)
        else:
            self.clin_skip = None

        if self.use_mri:
            mri_h = max(16, hidden_dim // 2)
            self.mri_encoder = nn.Sequential(
                nn.Linear(mri_dim, mri_h),
                nn.LayerNorm(mri_h),
                nn.GELU(),
                nn.Dropout(mri_dropout),
            )
            self.mri_gru = nn.GRU(mri_h, mri_h, num_layers=1, batch_first=True)
            self.mri_head = nn.Linear(mri_h, 1)
            # Initialize gate small (~0.12) so MRI acts as a smooth residual over clinical
            self.mri_gate_logit = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
        else:
            self.mri_encoder = None

    def forward(
        self,
        clin: torch.Tensor,
        mri: torch.Tensor,
        mask_clin: torch.Tensor,
        mask_mri: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not self.mri_only and self.clin_skip is not None:
            mc = mask_clin.unsqueeze(-1)
            # Causal carry-forward of clinical features across MRI_ONLY steps
            # using masked encoder + unidirectional GRU
            h_c = self.clin_encoder(clin) * mc
            g_c, _ = self.clin_gru(h_c)
            u_c = self.clin_attn(g_c, valid_mask)
            r_clin = self.clin_head(u_c).squeeze(-1) + self.clin_skip(clin).squeeze(-1) * mask_clin
        else:
            r_clin = torch.zeros(clin.shape[:2], dtype=clin.dtype, device=clin.device)

        if self.use_mri and self.mri_encoder is not None:
            mm = mask_mri.unsqueeze(-1)
            h_m = self.mri_encoder(mri) * mm
            g_m, _ = self.mri_gru(h_m)
            r_mri = self.mri_head(g_m).squeeze(-1)
            has_seen_mri = (torch.cumsum(mask_mri, dim=1) > 0.5).to(clin.dtype)
            if self.mri_only:
                return r_mri * has_seen_mri
            gate = torch.sigmoid(self.mri_gate_logit)
            return r_clin + gate * has_seen_mri * r_mri

        return r_clin
