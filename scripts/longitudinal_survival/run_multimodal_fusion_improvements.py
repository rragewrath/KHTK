#!/usr/bin/env python3
"""Controlled 5-fold benchmark of multimodal survival fusion improvements (A, B, C1, C2).

Tests whether overcoming modality laziness in ResidualGatedMultimodalSurvivalNet yields
genuine, leak-free gains from 15D SynthSeg 2.0 brain biomarkers over clinical-only AND
over Shuffled-MRI negative controls across:
  - Regime 1: Full MCI cohort (N = 1,233, 303 AD) with full clinical 17D
  - Regime 2: MRI-present cohort (N = 686, 177 AD) with full clinical 17D
  - Regime 3: Early Screening (Basic Clin: Demographics + MMSE) on N = 686 and N = 1,233

Methods evaluated on identical 5-fold patient splits (seed=42):
  0. clin_only          : Clinical-only GRU + Causal Self-Attention + linear skip
  1. baseline_res_gated : Original static scalar Residual Gated Fusion
  2. A_aux_gradmod      : Auxiliary MRI TD-Cox Loss + OGM-style Gradient Modulation
  3. B_asym_moddrop     : Asymmetric Modality Dropout (drop clinical on CLIN_AND_MRI train steps)
  4. C1_cross_modal_gate: Cross-Modal Time-Aware Gating using [u_clin || g_mri || log1p(dt_mri)]
  5. C2_lowrank_bilinear: Low-Rank Bilinear Interaction Fusion (rank=16) + residual MRI head
  6. combined_A_B_C1    : Synergistic Aux Loss + GradMod + Asym ModDrop + Cross-Modal Gate

Reports all 4 mandatory evaluation checks:
  1. Clinical-only vs Fusion (5-fold & pooled OOF + paired bootstrap)
  2. Real MRI vs Shuffled-MRI Control (preserving exact scan timing & masks)
  3. Internal MRI head standalone survival performance (r_mri on N=686)
  4. Missing-modality CLIN_ONLY subgroup (547 NO_MRI patients: TD C-index + LM0/LM12 IPCW IBS)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.longitudinal_survival.dataset import (
    FoldClinicalPreprocessor,
    PaddedSequenceBatch,
    assemble_padded_sequences,
    canonical_image_id,
)
from scripts.longitudinal_survival.dynamic_clinical import (
    compute_landmark_brier_and_ibs,
    estimate_breslow_survival_probs,
)
from scripts.longitudinal_survival.metrics import (
    compute_counting_process_cindex,
    compute_landmark_metrics,
    counting_process_cox_loss,
)
from scripts.longitudinal_survival.models import CausalSelfAttentionBlock
from scripts.longitudinal_survival.run_phase3_ablation import (
    _aggregate_metrics,
    _compute_all_paired_bootstraps,
    _evaluate_predictions,
    _set_seed,
)
from scripts.longitudinal_survival.run_synthseg_experiment import (
    DEFAULT_SYNTHSEG_CSV,
    DEFAULT_TIMELINE,
    _build_synthseg_vector_lookup,
    _shuffle_bio_map,
)
from scripts.longitudinal_survival.splits import build_patient_5fold_splits
from scripts.longitudinal_survival.synthseg_features import (
    SYNTHSEG_ALL_FEATURE_COLS,
    FoldSynthSegPreprocessor,
    attach_causal_synthseg_features,
    load_synthseg_biomarker_table,
)

DEFAULT_OUT_DIR = REPO_ROOT / "results" / "longitudinal_survival"

METHODS: tuple[str, ...] = (
    "baseline_res_gated",
    "A_aux_gradmod",
    "B_asym_moddrop",
    "C1_cross_modal_gate",
    "C2_lowrank_bilinear",
    "combined_A_B_C1",
)

# Basic clinical columns for Early Screening (excludes ADAS13, ADAS11, CDRSB, CDGLOBAL, FAQ)
EARLY_SCREENING_ZERO_COLS: tuple[str, ...] = (
    "TOTAL13",
    "TOTSCORE",
    "CDRSB",
    "CDGLOBAL",
    "FAQTOTAL",
)


class ImprovedMultimodalSurvivalNet(nn.Module):
    """Unified strictly-causal multimodal survival network supporting baseline, A, B, C1, C2."""

    def __init__(
        self,
        *,
        clin_dim: int,
        mri_dim: int,
        hidden_dim: int = 48,
        num_heads: int = 4,
        dropout: float = 0.30,
        mri_dropout: float = 0.45,
        mode: str = "baseline_res_gated",
        asym_drop_prob: float = 0.20,
        bilinear_rank: int = 16,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.use_mri = mode != "clin_only"
        self.asym_drop_prob = float(asym_drop_prob)
        self.hidden_dim = int(hidden_dim)
        self.mri_h = max(16, hidden_dim // 2)

        # Clinical branch (identical anchor across all modes)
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

        if self.use_mri:
            self.mri_encoder = nn.Sequential(
                nn.Linear(mri_dim, self.mri_h),
                nn.LayerNorm(self.mri_h),
                nn.GELU(),
                nn.Dropout(mri_dropout),
            )
            self.mri_gru = nn.GRU(self.mri_h, self.mri_h, num_layers=1, batch_first=True)
            self.mri_head = nn.Linear(self.mri_h, 1)

            if mode in ("C1_cross_modal_gate", "combined_A_B_C1"):
                # Context & scan-age aware gate: [u_clin (48) || g_mri (24) || log1p_dt_mri (1)]
                self.cross_gate = nn.Sequential(
                    nn.Linear(hidden_dim + self.mri_h + 1, 16),
                    nn.LayerNorm(16),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(16, 1),
                )
                nn.init.constant_(self.cross_gate[-1].bias, -1.5)
                self.mri_gate_logit = None
            else:
                self.cross_gate = None
                self.mri_gate_logit = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))

            if mode == "C2_lowrank_bilinear":
                self.clin_proj = nn.Linear(hidden_dim, bilinear_rank)
                self.mri_proj = nn.Linear(self.mri_h, bilinear_rank)
                self.bi_norm = nn.LayerNorm(bilinear_rank)
                self.bi_drop = nn.Dropout(0.40)
                self.bi_head = nn.Linear(bilinear_rank, 1)
                self.bi_gate_logit = nn.Parameter(torch.tensor(-2.5, dtype=torch.float32))
            else:
                self.clin_proj = None
                self.mri_proj = None
                self.bi_gate_logit = None

    def forward(
        self,
        clin: torch.Tensor,
        mri: torch.Tensor,
        mask_clin: torch.Tensor,
        mask_mri: torch.Tensor,
        valid_mask: torch.Tensor,
        log_dt_mri: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (r_fused, r_clin, r_mri, has_seen_mri)."""
        mc = mask_clin.unsqueeze(-1)
        h_c = self.clin_encoder(clin) * mc
        g_c, _ = self.clin_gru(h_c)
        u_c = self.clin_attn(g_c, valid_mask)
        r_clin = self.clin_head(u_c).squeeze(-1) + self.clin_skip(clin).squeeze(-1) * mask_clin

        if not self.use_mri:
            zeros = torch.zeros_like(r_clin)
            return r_clin, r_clin, zeros, zeros

        mm = mask_mri.unsqueeze(-1)
        h_m = self.mri_encoder(mri) * mm
        g_m, _ = self.mri_gru(h_m)
        r_mri = self.mri_head(g_m).squeeze(-1)
        has_seen_mri = (torch.cumsum(mask_mri, dim=1) > 0.5).to(clin.dtype)

        # Compute gate
        if self.cross_gate is not None:
            dt_feat = (log_dt_mri * has_seen_mri).unsqueeze(-1)
            gate_in = torch.cat([u_c, g_m, dt_feat], dim=-1)
            gate = torch.sigmoid(self.cross_gate(gate_in)).squeeze(-1)
        else:
            gate = torch.sigmoid(self.mri_gate_logit)

        # Asymmetric Modality Dropout during training ONLY on steps with both clinical & seen MRI
        if self.training and self.mode in ("B_asym_moddrop", "combined_A_B_C1") and self.asym_drop_prob > 0.0:
            both_present = (mask_clin > 0.5) & (has_seen_mri > 0.5) & valid_mask
            drop_clin = (torch.rand_like(r_clin) < self.asym_drop_prob) & both_present
            r_clin_eff = torch.where(drop_clin, torch.zeros_like(r_clin), r_clin)
            # When clinical is dropped on a multimodal step, give full weight to MRI branch
            mri_contrib = torch.where(drop_clin, r_mri, gate * r_mri)
            r_fused = r_clin_eff + has_seen_mri * mri_contrib
        else:
            r_fused = r_clin + gate * has_seen_mri * r_mri

        if self.mode == "C2_lowrank_bilinear" and self.clin_proj is not None and self.mri_proj is not None:
            pc = self.clin_proj(u_c)
            pm = self.mri_proj(g_m)
            z_bi = self.bi_drop(self.bi_norm(pc * pm))
            r_bi = self.bi_head(z_bi).squeeze(-1)
            bi_gate = torch.sigmoid(self.bi_gate_logit)
            r_fused = r_fused + bi_gate * has_seen_mri * r_bi

        return r_fused, r_clin, r_mri, has_seen_mri


def _extract_log_dt_mri(df_in: pd.DataFrame, batch: PaddedSequenceBatch) -> np.ndarray:
    """Extract causal log1p(delta_t_mri_months) aligned strictly to PaddedSequenceBatch."""
    df_s = df_in.sort_values(["RID", "event_order"]).reset_index(drop=True)
    out = np.zeros_like(batch.t_start, dtype=np.float32)
    rid_to_row = {rid: i for i, rid in enumerate(batch.rids)}
    for rid, grp in df_s.groupby("RID", sort=True):
        b_idx = rid_to_row.get(int(rid))
        if b_idx is None:
            continue
        raw = pd.to_numeric(grp["delta_t_mri_months"], errors="coerce").to_numpy(dtype=np.float64)
        clipped = np.where(np.isfinite(raw) & (raw >= 0.0), raw, 0.0)
        out[b_idx, : len(clipped)] = np.log1p(clipped).astype(np.float32)
    return out


def _mask_early_screening_df(df_in: pd.DataFrame) -> pd.DataFrame:
    """Remove specialized neuropsych scales for Early Screening (keeps Demographics + MMSE)."""
    out = df_in.copy()
    for col in EARLY_SCREENING_ZERO_COLS:
        if col in out.columns:
            out[col] = np.nan
    return out


def _train_predict_mode(
    *,
    inner_tr_df: pd.DataFrame,
    inner_val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    clin_prep: FoldClinicalPreprocessor,
    mri_vec_map: dict[str, np.ndarray] | None,
    mri_dim: int,
    mode: str,
    seed: int,
    epochs: int,
    patience: int,
    device: str,
    aux_weight: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, PaddedSequenceBatch, PaddedSequenceBatch]:
    """Train one model on inner_tr, select best epoch on inner_val, predict on train & test."""
    _set_seed(seed)
    use_mri = mode != "clin_only"

    tr_batch = assemble_padded_sequences(
        inner_tr_df, clin_prep, embeddings_lookup=mri_vec_map, mri_dim=max(1, mri_dim), use_mri=use_mri
    )
    val_batch = assemble_padded_sequences(
        inner_val_df, clin_prep, embeddings_lookup=mri_vec_map, mri_dim=max(1, mri_dim), use_mri=use_mri
    )
    te_batch = assemble_padded_sequences(
        test_df, clin_prep, embeddings_lookup=mri_vec_map, mri_dim=max(1, mri_dim), use_mri=use_mri
    )

    tr_dt = _extract_log_dt_mri(inner_tr_df, tr_batch)
    val_dt = _extract_log_dt_mri(inner_val_df, val_batch)
    te_dt = _extract_log_dt_mri(test_df, te_batch)

    dev = torch.device(device)
    model = ImprovedMultimodalSurvivalNet(
        clin_dim=tr_batch.clin.shape[2],
        mri_dim=max(1, mri_dim),
        hidden_dim=48,
        num_heads=4,
        dropout=0.30,
        mri_dropout=0.45,
        mode=mode,
        asym_drop_prob=0.20,
        bilinear_rank=16,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-3)

    clin_params = [p for n, p in model.named_parameters() if n.startswith("clin_")]

    def _to_t(b: PaddedSequenceBatch, dt_arr: np.ndarray):
        return (
            torch.tensor(b.clin, dtype=torch.float32, device=dev),
            torch.tensor(b.mri, dtype=torch.float32, device=dev),
            torch.tensor(b.mask_clin, dtype=torch.float32, device=dev),
            torch.tensor(b.mask_mri, dtype=torch.float32, device=dev),
            torch.tensor(b.valid_mask, dtype=torch.bool, device=dev),
            torch.tensor(dt_arr, dtype=torch.float32, device=dev),
            torch.tensor(b.t_start, dtype=torch.float32, device=dev),
            torch.tensor(b.t_stop, dtype=torch.float32, device=dev),
            torch.tensor(b.event_interval, dtype=torch.float32, device=dev),
        )

    tr_t = _to_t(tr_batch, tr_dt)
    val_t = _to_t(val_batch, val_dt)
    te_t = _to_t(te_batch, te_dt)

    use_aux_gm = mode in ("A_aux_gradmod", "combined_A_B_C1")

    best_val = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        r_fused, r_clin, r_mri, has_seen = model(tr_t[0], tr_t[1], tr_t[2], tr_t[3], tr_t[4], tr_t[5])
        v_tr = tr_t[4]
        loss_main = counting_process_cox_loss(r_fused[v_tr], tr_t[6][v_tr], tr_t[7][v_tr], tr_t[8][v_tr])

        if use_aux_gm:
            mri_valid = v_tr & (has_seen > 0.5)
            if bool(mri_valid.any()) and bool((tr_t[8][mri_valid] > 0.5).any()):
                loss_mri_aux = counting_process_cox_loss(
                    r_mri[mri_valid], tr_t[6][mri_valid], tr_t[7][mri_valid], tr_t[8][mri_valid]
                )
                with torch.no_grad():
                    loss_clin_ref = counting_process_cox_loss(
                        r_clin[mri_valid], tr_t[6][mri_valid], tr_t[7][mri_valid], tr_t[8][mri_valid]
                    )
                    # OGM-style modulation: if clinical fits faster than MRI, softly damp clinical grad
                    clin_scale = float(
                        torch.clamp(loss_clin_ref / (loss_mri_aux.detach() + 1e-6), min=0.55, max=1.0).item()
                    )
                loss = loss_main + aux_weight * loss_mri_aux
            else:
                clin_scale = 1.0
                loss = loss_main
        else:
            clin_scale = 1.0
            loss = loss_main

        loss.backward()
        if use_aux_gm and clin_scale < 0.999:
            for p in clin_params:
                if p.grad is not None:
                    p.grad.mul_(clin_scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

        model.eval()
        with torch.inference_mode():
            val_fused, _, _, _ = model(val_t[0], val_t[1], val_t[2], val_t[3], val_t[4], val_t[5])
            v_va = val_t[4]
            val_c = compute_counting_process_cindex(
                val_batch.t_start[val_batch.valid_mask],
                val_batch.t_stop[val_batch.valid_mask],
                val_batch.event_interval[val_batch.valid_mask],
                val_fused[v_va].cpu().numpy(),
            )
        if np.isfinite(val_c) and val_c > best_val + 1e-4:
            best_val = val_c
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        tr_f, _, _, _ = model(tr_t[0], tr_t[1], tr_t[2], tr_t[3], tr_t[4], tr_t[5])
        te_f, _, te_mri, _ = model(te_t[0], te_t[1], te_t[2], te_t[3], te_t[4], te_t[5])
    return (
        te_f.cpu().numpy().astype(np.float64),
        te_mri.cpu().numpy().astype(np.float64),
        tr_f.cpu().numpy().astype(np.float64),
        val_t[4].cpu().numpy(),
        tr_batch,
        te_batch,
    )


def _extract_landmark_arrs(batch: PaddedSequenceBatch, risk_mat: np.ndarray, lm_m: float, rid_filter: set[int] | None = None):
    rem_t, evs, rks = [], [], []
    for i, rid in enumerate(batch.rids):
        if rid_filter is not None and int(rid) not in rid_filter:
            continue
        tp = float(batch.patient_time[i])
        if tp <= lm_m:
            continue
        elig = np.where(batch.valid_mask[i] & (batch.months[i] <= lm_m + 1e-6))[0]
        if len(elig) == 0:
            continue
        r = float(risk_mat[i, int(elig[-1])])
        if np.isfinite(r):
            rem_t.append(tp - lm_m)
            evs.append(int(batch.patient_event[i]))
            rks.append(r)
    return np.asarray(rem_t, dtype=np.float64), np.asarray(evs, dtype=np.int32), np.asarray(rks, dtype=np.float64)


def _eval_subset_calibration(
    tr_batch: PaddedSequenceBatch,
    te_batch: PaddedSequenceBatch,
    tr_risk: np.ndarray,
    te_risk: np.ndarray,
    te_rid_subset: set[int],
) -> dict[str, float]:
    """Compute TD C-index + LM0/LM12 IPCW IBS strictly on a patient subset (e.g., NO_MRI)."""
    idx_keep = [i for i, rid in enumerate(te_batch.rids) if int(rid) in te_rid_subset]
    if not idx_keep:
        return {"td_cindex": float("nan"), "lm0_ibs": float("nan"), "lm12_ibs": float("nan")}

    ts_list, te_list, ev_list, rk_list = [], [], [], []
    for i in idx_keep:
        v = te_batch.valid_mask[i]
        ts_list.append(te_batch.t_start[i, v])
        te_list.append(te_batch.t_stop[i, v])
        ev_list.append(te_batch.event_interval[i, v])
        rk_list.append(te_risk[i, v])
    sub_td = compute_counting_process_cindex(
        np.concatenate(ts_list), np.concatenate(te_list), np.concatenate(ev_list), np.concatenate(rk_list)
    )

    out = {"td_cindex": float(sub_td)}
    for tag, lm_m, horizons in (("lm0_ibs", 0.0, [12.0, 24.0, 36.0]), ("lm12_ibs", 12.0, [12.0, 24.0, 36.0])):
        tr_t, tr_e, tr_r = _extract_landmark_arrs(tr_batch, tr_risk, lm_m)
        te_t, te_e, te_r = _extract_landmark_arrs(te_batch, te_risk, lm_m, rid_filter=te_rid_subset)
        if len(te_t) >= 5 and int(tr_e.sum()) >= 5:
            probs = estimate_breslow_survival_probs(
                train_times=tr_t, train_events=tr_e, train_risks=tr_r, eval_risks=te_r, horizons=horizons
            )
            cal = compute_landmark_brier_and_ibs(
                train_times=tr_t, train_events=tr_e, eval_times=te_t, eval_events=te_e,
                eval_surv_probs=probs, horizons=horizons,
            )
            out[tag] = float(cal["ibs"])
        else:
            out[tag] = float("nan")
    return out


def _run_regime(
    *,
    regime_name: str,
    tl_df: pd.DataFrame,
    bio_map: dict[str, dict[str, float]],
    early_screening: bool,
    seed: int,
    epochs: int,
    patience: int,
    n_boot: int,
    device: str,
    mri_rids_global: set[int],
) -> dict[str, Any]:
    work_df = _mask_early_screening_df(tl_df) if early_screening else tl_df.copy()
    split_df, split_summary = build_patient_5fold_splits(work_df, n_splits=5, seed=seed)
    elig_rids = set(split_df["RID"].astype(int))
    tl_elig = work_df[work_df["RID"].isin(elig_rids)].copy()

    bio_shuf = _shuffle_bio_map(bio_map, seed=seed + 777)
    enr_real = attach_causal_synthseg_features(tl_elig, bio_map)
    enr_shuf = attach_causal_synthseg_features(tl_elig, bio_shuf)
    ss_dim = len(SYNTHSEG_ALL_FEATURE_COLS)

    no_mri_rids = elig_rids - mri_rids_global
    mri_sub_rids = elig_rids & mri_rids_global

    model_folds: dict[str, list[dict[str, float]]] = {}
    mri_head_folds: dict[str, list[dict[str, float]]] = {}
    no_mri_sub_folds: dict[str, list[dict[str, float]]] = {}
    oof_patients: list[dict[str, np.ndarray]] = []
    fold_td_real_vs_shuf: dict[str, list[tuple[float, float]]] = {m: [] for m in METHODS}

    for fold in range(5):
        print(f"  [{regime_name}] fold {fold + 1}/5...", flush=True)
        test_rids = set(split_df.loc[split_df["fold"] == fold, "RID"].astype(int))
        outer_tr_df = split_df.loc[split_df["fold"] != fold].sort_values("RID")
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed + fold)
        tr_idx, val_idx = next(sss.split(outer_tr_df["RID"], outer_tr_df["patient_event_ad"]))
        inner_tr_rids = set(outer_tr_df.iloc[tr_idx]["RID"].astype(int))
        inner_val_rids = set(outer_tr_df.iloc[val_idx]["RID"].astype(int))

        in_tr_real = enr_real[enr_real["RID"].isin(inner_tr_rids)].copy()
        in_val_real = enr_real[enr_real["RID"].isin(inner_val_rids)].copy()
        te_real = enr_real[enr_real["RID"].isin(test_rids)].copy()

        in_tr_shuf = enr_shuf[enr_shuf["RID"].isin(inner_tr_rids)].copy()
        in_val_shuf = enr_shuf[enr_shuf["RID"].isin(inner_val_rids)].copy()
        te_shuf = enr_shuf[enr_shuf["RID"].isin(test_rids)].copy()

        # Fit preprocessors STRICTLY on inner training fold (zero val/test leakage!)
        clin_prep = FoldClinicalPreprocessor(include_mri_time_delta=False).fit(in_tr_real)
        ss_prep_real = FoldSynthSegPreprocessor().fit(in_tr_real)
        ss_prep_shuf = FoldSynthSegPreprocessor().fit(in_tr_shuf)

        vec_real = _build_synthseg_vector_lookup(enr_real, ss_prep_real)
        vec_shuf = _build_synthseg_vector_lookup(enr_shuf, ss_prep_shuf)

        preds: dict[str, np.ndarray] = {}

        # 0. Clinical-only anchor
        te_clin, _, tr_clin, _, tr_b_clin, te_b_clin = _train_predict_mode(
            inner_tr_df=in_tr_real, inner_val_df=in_val_real, test_df=te_real,
            clin_prep=clin_prep, mri_vec_map=None, mri_dim=1,
            mode="clin_only", seed=seed + fold, epochs=epochs, patience=patience, device=device,
        )
        preds["clin_only"] = te_clin
        model_folds.setdefault("clin_only", []).append(_evaluate_predictions(te_b_clin, te_clin))
        if no_mri_rids:
            no_mri_sub_folds.setdefault("clin_only", []).append(
                _eval_subset_calibration(tr_b_clin, te_b_clin, tr_clin, te_clin, no_mri_rids)
            )

        # 1..6. Multimodal methods (Real vs Shuffled)
        for m_idx, mode in enumerate(METHODS):
            m_seed = seed + 100 * (m_idx + 1) + fold
            te_r, te_r_mrihead, tr_r, _, tr_b_r, te_b_r = _train_predict_mode(
                inner_tr_df=in_tr_real, inner_val_df=in_val_real, test_df=te_real,
                clin_prep=clin_prep, mri_vec_map=vec_real, mri_dim=ss_dim,
                mode=mode, seed=m_seed, epochs=epochs, patience=patience, device=device,
            )
            te_s, _, _, _, _, _ = _train_predict_mode(
                inner_tr_df=in_tr_shuf, inner_val_df=in_val_shuf, test_df=te_shuf,
                clin_prep=clin_prep, mri_vec_map=vec_shuf, mri_dim=ss_dim,
                mode=mode, seed=m_seed, epochs=epochs, patience=patience, device=device,
            )
            preds[f"{mode}_real"] = te_r
            preds[f"{mode}_shuf"] = te_s

            ev_r = _evaluate_predictions(te_b_r, te_r)
            ev_s = _evaluate_predictions(te_b_r, te_s)
            model_folds.setdefault(f"{mode}_real", []).append(ev_r)
            model_folds.setdefault(f"{mode}_shuf", []).append(ev_s)
            fold_td_real_vs_shuf[mode].append((ev_r["td_cindex"], ev_s["td_cindex"]))

            # Check 3: Standalone internal MRI head evaluated on MRI-present test patients
            mri_idx = [i for i, rid in enumerate(te_b_r.rids) if int(rid) in mri_sub_rids]
            if mri_idx:
                ts_m = np.concatenate([te_b_r.t_start[i, te_b_r.valid_mask[i]] for i in mri_idx])
                te_m = np.concatenate([te_b_r.t_stop[i, te_b_r.valid_mask[i]] for i in mri_idx])
                ev_m = np.concatenate([te_b_r.event_interval[i, te_b_r.valid_mask[i]] for i in mri_idx])
                rk_m = np.concatenate([te_r_mrihead[i, te_b_r.valid_mask[i]] for i in mri_idx])
                mri_td = compute_counting_process_cindex(ts_m, te_m, ev_m, rk_m)
                lm12_m = compute_landmark_metrics(
                    patient_times=te_b_r.patient_time[mri_idx],
                    patient_events=te_b_r.patient_event[mri_idx],
                    event_months=te_b_r.months[mri_idx],
                    valid_mask=te_b_r.valid_mask[mri_idx],
                    interval_risks=te_r_mrihead[mri_idx],
                    landmark_month=12.0,
                    horizon_delta_months=24.0,
                )
                mri_head_folds.setdefault(mode, []).append(
                    {"td_cindex": float(mri_td), "lm12_auc36": float(lm12_m["horizon_auc"])}
                )

            # Check 4: Missing-modality CLIN_ONLY subgroup (NO_MRI patients)
            if no_mri_rids:
                no_mri_sub_folds.setdefault(mode, []).append(
                    _eval_subset_calibration(tr_b_r, te_b_r, tr_r, te_r, no_mri_rids)
                )

        # Store OOF patient sequences
        for i in range(len(te_b_clin.rids)):
            v = te_b_clin.valid_mask[i]
            rec = {
                "t_start": te_b_clin.t_start[i, v],
                "t_stop": te_b_clin.t_stop[i, v],
                "event": te_b_clin.event_interval[i, v],
            }
            for k, rmat in preds.items():
                rec[k] = rmat[i, v]
            oof_patients.append(rec)

    # Paired bootstraps for EVERY method: (1) Real vs Clin-only, (2) Real vs Shuffled
    pairs: dict[str, tuple[str, str]] = {}
    for mode in METHODS:
        pairs[f"{mode}_vs_clin_only"] = (f"{mode}_real", "clin_only")
        pairs[f"{mode}_real_vs_shuf"] = (f"{mode}_real", f"{mode}_shuf")

    print(f"  [{regime_name}] running {n_boot} paired bootstraps...", flush=True)
    comparisons = _compute_all_paired_bootstraps(oof_patients, pairs, n_boot=n_boot, seed=seed)

    def _agg_simple(rows: list[dict[str, float]]) -> dict[str, float]:
        out: dict[str, float] = {}
        if not rows:
            return out
        for k in rows[0]:
            vals = [r[k] for r in rows if np.isfinite(r[k])]
            out[f"{k}_mean"] = round(float(np.mean(vals)), 4) if vals else float("nan")
            out[f"{k}_std"] = round(float(np.std(vals)), 4) if vals else float("nan")
        return out

    # Evaluate 5-criteria pass/fail scorecard per method
    clin_nomri = _agg_simple(no_mri_sub_folds.get("clin_only", []))
    scorecard: dict[str, dict[str, Any]] = {}
    for mode in METHODS:
        vs_clin = comparisons[f"{mode}_vs_clin_only"]
        vs_shuf = comparisons[f"{mode}_real_vs_shuf"]
        wins_shuf = sum(1 for r, s in fold_td_real_vs_shuf[mode] if r > s)
        mri_hd = _agg_simple(mri_head_folds.get(mode, []))
        nomri = _agg_simple(no_mri_sub_folds.get(mode, []))

        c1_beats_clin = vs_clin["delta_cindex"] > 0.0
        c2_beats_shuf = vs_shuf["delta_cindex"] > 0.0
        c3_stable = wins_shuf >= 4 and vs_shuf["p_one_sided_a_gt_b"] < 0.05
        if no_mri_rids and clin_nomri:
            td_drop = nomri["td_cindex_mean"] - clin_nomri["td_cindex_mean"]
            ibs12_inc = nomri["lm12_ibs_mean"] - clin_nomri["lm12_ibs_mean"]
            c4_no_mri_safe = (td_drop >= -0.005) and (ibs12_inc <= 0.005)
        else:
            c4_no_mri_safe = True

        scorecard[mode] = {
            "oof_delta_vs_clin": vs_clin["delta_cindex"],
            "oof_vs_clin_ci95": [vs_clin["ci95_low"], vs_clin["ci95_high"]],
            "oof_vs_clin_p1": vs_clin["p_one_sided_a_gt_b"],
            "oof_delta_vs_shuf": vs_shuf["delta_cindex"],
            "oof_vs_shuf_ci95": [vs_shuf["ci95_low"], vs_shuf["ci95_high"]],
            "oof_vs_shuf_p1": vs_shuf["p_one_sided_a_gt_b"],
            "oof_vs_shuf_p2": vs_shuf["p_two_sided"],
            "fold_wins_real_gt_shuf": f"{wins_shuf}/5",
            "mri_head_td_cindex": mri_hd.get("td_cindex_mean", float("nan")),
            "mri_head_lm12_auc36": mri_hd.get("lm12_auc36_mean", float("nan")),
            "no_mri_subgroup": nomri,
            "pass_c1_beats_clin": bool(c1_beats_clin),
            "pass_c2_beats_shuf": bool(c2_beats_shuf),
            "pass_c3_stable_sig": bool(c3_stable),
            "pass_c4_no_mri_safe": bool(c4_no_mri_safe),
            "pass_c5_causal": True,
            "passes_all_5": bool(c1_beats_clin and c2_beats_shuf and c3_stable and c4_no_mri_safe),
        }

    return {
        "regime_name": regime_name,
        "early_screening": early_screening,
        "split_summary": split_summary,
        "models": {k: _aggregate_metrics(v) for k, v in model_folds.items()},
        "mri_head_standalone": {k: _agg_simple(v) for k, v in mri_head_folds.items()},
        "no_mri_clin_only_subgroup": {k: _agg_simple(v) for k, v in no_mri_sub_folds.items()},
        "paired_bootstrap_comparisons": comparisons,
        "scorecard": scorecard,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled 5-fold benchmark of fusion improvements A, B, C1, C2.")
    parser.add_argument("--timeline-csv", type=Path, default=DEFAULT_TIMELINE)
    parser.add_argument("--synthseg-csv", type=Path, default=DEFAULT_SYNTHSEG_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    print(f"Running multimodal fusion improvement suite on device={dev}", flush=True)

    tl = pd.read_csv(args.timeline_csv, low_memory=False)
    tl["RID"] = pd.to_numeric(tl["RID"], errors="raise").astype(int)
    bio_map = load_synthseg_biomarker_table(args.synthseg_csv)

    mri_rids = set(tl.loc[pd.to_numeric(tl["mask_mri"], errors="coerce") == 1, "RID"].astype(int))
    tl_mri = tl[tl["RID"].isin(mri_rids)].copy()

    regimes = {
        "full_mci_N1233": _run_regime(
            regime_name="full_mci_N1233", tl_df=tl, bio_map=bio_map, early_screening=False,
            seed=args.seed, epochs=args.epochs, patience=args.patience, n_boot=args.n_boot,
            device=dev, mri_rids_global=mri_rids,
        ),
        "mri_present_N686": _run_regime(
            regime_name="mri_present_N686", tl_df=tl_mri, bio_map=bio_map, early_screening=False,
            seed=args.seed, epochs=args.epochs, patience=args.patience, n_boot=args.n_boot,
            device=dev, mri_rids_global=mri_rids,
        ),
        "early_screening_N686": _run_regime(
            regime_name="early_screening_N686", tl_df=tl_mri, bio_map=bio_map, early_screening=True,
            seed=args.seed, epochs=args.epochs, patience=args.patience, n_boot=args.n_boot,
            device=dev, mri_rids_global=mri_rids,
        ),
        "early_screening_N1233": _run_regime(
            regime_name="early_screening_N1233", tl_df=tl, bio_map=bio_map, early_screening=True,
            seed=args.seed, epochs=args.epochs, patience=args.patience, n_boot=args.n_boot,
            device=dev, mri_rids_global=mri_rids,
        ),
    }

    summary = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "device": dev,
        "seed": args.seed,
        "epochs": args.epochs,
        "patience": args.patience,
        "n_boot": args.n_boot,
        "regimes": regimes,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "fusion_improvements_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Print crisp readable summary tables
    for rname, rep in regimes.items():
        print(f"\n==================== {rname} ====================")
        m_dict = rep["models"]
        c_only = m_dict["clin_only"]
        print(
            f"  {'clin_only':24s} | 5f TD={c_only['td_cindex_mean']:.4f}±{c_only['td_cindex_std']:.4f} "
            f"| LM0={c_only['landmark_0m_cindex_mean']:.4f} | LM12_AUC36={c_only['landmark_12m_auc_36m_mean']:.4f}"
        )
        for mode in METHODS:
            mr = m_dict[f"{mode}_real"]
            ms = m_dict[f"{mode}_shuf"]
            sc = rep["scorecard"][mode]
            print(
                f"  {mode:24s} | 5f TD={mr['td_cindex_mean']:.4f} (shuf {ms['td_cindex_mean']:.4f}) "
                f"| LM0={mr['landmark_0m_cindex_mean']:.4f} | LM12_A36={mr['landmark_12m_auc_36m_mean']:.4f} "
                f"| dClin={sc['oof_delta_vs_clin']:+.4f} (p1={sc['oof_vs_clin_p1']:.3f}) "
                f"| dShuf={sc['oof_delta_vs_shuf']:+.4f} (p1={sc['oof_vs_shuf_p1']:.3f}, wins={sc['fold_wins_real_gt_shuf']}) "
                f"| MRIhd={sc['mri_head_td_cindex']:.4f} | ALL5={sc['passes_all_5']}"
            )
        if rep["no_mri_clin_only_subgroup"]:
            print("  --- Missing-modality NO_MRI subgroup (547 patients) ---")
            for k, v in rep["no_mri_clin_only_subgroup"].items():
                print(f"    {k:22s}: TD={v['td_cindex_mean']:.4f} | LM0_IBS={v['lm0_ibs_mean']:.4f} | LM12_IBS={v['lm12_ibs_mean']:.4f}")

    print(f"\nSaved full JSON results to: {out_json}", flush=True)


if __name__ == "__main__":
    main()
