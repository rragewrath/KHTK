#!/usr/bin/env python3
"""5-fold Dynamic Clinical Feature Engineering & Time-Dependent Survival Benchmark.

Compares 5 progressively richer clinical survival models on the exact same 5-fold
patient-level split (seed=42, N=1,233 eligible MCI patients, 303 AD conversions):
  1. ``cox_baseline_static``      : Static clinical CoxPH at baseline (t=0)
  2. ``cox_tv_current_only``      : Time-Varying CoxPH using only current clinical scores
  3. ``cox_tv_dynamic_engineered``: Time-Varying CoxPH + causal trajectory features
                                    (baseline delta, annualized slope, running worst)
  4. ``deepsurv_dynamic_mlp``     : Counting-process Time-Dependent DeepSurv MLP
  5. ``gru_attn_dynamic``         : Causal Residual GRU + Self-Attention on dynamic trajectories

Evaluates both discrimination (TD C-index, Landmark 0m/12m/24m C-index & AUC) and
calibration (Breslow IPCW Brier Score & IBS), extracts 5-fold Hazard Ratios, runs
500 paired patient-clustered bootstraps, and generates a publication-ready figure.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lifelines import CoxPHFitter, CoxTimeVaryingFitter
from sklearn.model_selection import StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.longitudinal_survival.dynamic_clinical import (
    ALL_ENGINEERED_CLIN_COLS,
    CURRENT_CLIN_COLS,
    DEMO_COLS,
    FoldDynamicClinicalPreprocessor,
    build_causal_dynamic_clinical_features,
    compute_landmark_brier_and_ibs,
    estimate_breslow_survival_probs,
)
from scripts.longitudinal_survival.metrics import (
    compute_counting_process_cindex,
    compute_landmark_metrics,
    counting_process_cox_loss,
)
from scripts.longitudinal_survival.models import CausalSelfAttentionBlock
from scripts.longitudinal_survival.run_phase3_ablation import _compute_all_paired_bootstraps
from scripts.longitudinal_survival.splits import build_patient_5fold_splits

DEFAULT_TIMELINE = (
    REPO_ROOT / "data" / "manifests" / "master" / "unified_mci_multimodal_timeline_after_308.csv"
)
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "longitudinal_survival"
REPORT_FIG_DIR = REPO_ROOT / "scientific_report" / "figures" / "longitudinal_survival"


class DynamicDeepSurvMLP(nn.Module):
    """Counting-process Time-Dependent DeepSurv MLP with direct linear skip connection."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        self.skip = nn.Linear(in_dim, 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return (self.net(x) + self.skip(x)).squeeze(-1)


class DynamicCausalGRUAttentionNet(nn.Module):
    """Strictly causal GRU + Self-Attention + linear residual skip on dynamic trajectories."""

    def __init__(self, in_dim: int, hidden_dim: int = 48, dropout: float = 0.3) -> None:
        super().__init__()
        self.skip = nn.Linear(in_dim, 1)
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.attn = CausalSelfAttentionBlock(hidden_dim, num_heads=4, dropout=dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        g, _ = self.gru(h)
        u = self.attn(g, valid_mask)
        return self.head(u).squeeze(-1) + self.skip(x).squeeze(-1)


def _assemble_dynamic_batch(df_in: pd.DataFrame, prep: FoldDynamicClinicalPreprocessor) -> dict[str, Any]:
    df = df_in.sort_values(["RID", "event_order"]).reset_index(drop=True)
    x_all = prep.transform_neural_matrix(df)
    grouped = list(df.groupby("RID", sort=True))
    bsz = len(grouped)
    max_t = max((len(g) for _, g in grouped), default=1)
    dim = x_all.shape[1]

    x = np.zeros((bsz, max_t, dim), dtype=np.float32)
    valid = np.zeros((bsz, max_t), dtype=bool)
    t_start = np.zeros((bsz, max_t), dtype=np.float32)
    t_stop = np.zeros((bsz, max_t), dtype=np.float32)
    event = np.zeros((bsz, max_t), dtype=np.float32)
    months = np.zeros((bsz, max_t), dtype=np.float32)
    pt_time = np.zeros(bsz, dtype=np.float32)
    pt_ev = np.zeros(bsz, dtype=np.float32)
    rids: list[int] = []

    for i, (rid, grp) in enumerate(grouped):
        rids.append(int(rid))
        idxs = grp.index.to_numpy()
        L = len(idxs)
        x[i, :L, :] = x_all[idxs]
        valid[i, :L] = True
        ts = pd.to_numeric(grp["t_start"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        te = pd.to_numeric(grp["t_stop"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        ev = pd.to_numeric(grp["event_interval"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        te = np.where((ev > 0.5) & (te <= ts), ts + 1e-4, te)
        t_start[i, :L] = ts
        t_stop[i, :L] = te
        event[i, :L] = ev
        months[i, :L] = pd.to_numeric(grp["months_from_first_mci"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        pt_time[i] = float(pd.to_numeric(grp["patient_time_months"], errors="coerce").max())
        pt_ev[i] = float(pd.to_numeric(grp["patient_event_ad"], errors="coerce").max())

    return {
        "rids": rids,
        "x": x,
        "valid": valid,
        "t_start": t_start,
        "t_stop": t_stop,
        "event": event,
        "months": months,
        "pt_time": pt_time,
        "pt_ev": pt_ev,
    }


def _extract_landmark_snapshot(batch: dict[str, Any], risk_mat: np.ndarray, landmark_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rem_t, evs, rks = [], [], []
    for i in range(len(batch["rids"])):
        tp = float(batch["pt_time"][i])
        if tp <= landmark_m:
            continue
        elig = np.where(batch["valid"][i] & (batch["months"][i] <= landmark_m + 1e-6))[0]
        if len(elig) == 0:
            continue
        r = float(risk_mat[i, int(elig[-1])])
        if np.isfinite(r):
            rem_t.append(tp - landmark_m)
            evs.append(int(batch["pt_ev"][i]))
            rks.append(r)
    return np.asarray(rem_t, dtype=np.float64), np.asarray(evs, dtype=np.int32), np.asarray(rks, dtype=np.float64)


def _evaluate_full_model(
    tr_batch: dict[str, Any],
    te_batch: dict[str, Any],
    tr_risk: np.ndarray,
    te_risk: np.ndarray,
) -> dict[str, float]:
    v = te_batch["valid"]
    td_cidx = compute_counting_process_cindex(
        te_batch["t_start"][v], te_batch["t_stop"][v], te_batch["event"][v], te_risk[v]
    )
    lm0 = compute_landmark_metrics(
        patient_times=te_batch["pt_time"], patient_events=te_batch["pt_ev"],
        event_months=te_batch["months"], valid_mask=te_batch["valid"],
        interval_risks=te_risk, landmark_month=0.0, horizon_delta_months=24.0,
    )
    lm12 = compute_landmark_metrics(
        patient_times=te_batch["pt_time"], patient_events=te_batch["pt_ev"],
        event_months=te_batch["months"], valid_mask=te_batch["valid"],
        interval_risks=te_risk, landmark_month=12.0, horizon_delta_months=24.0,
    )
    lm24 = compute_landmark_metrics(
        patient_times=te_batch["pt_time"], patient_events=te_batch["pt_ev"],
        event_months=te_batch["months"], valid_mask=te_batch["valid"],
        interval_risks=te_risk, landmark_month=24.0, horizon_delta_months=24.0,
    )

    horizons = [12.0, 24.0, 36.0]
    tr_t0, tr_e0, tr_r0 = _extract_landmark_snapshot(tr_batch, tr_risk, 0.0)
    te_t0, te_e0, te_r0 = _extract_landmark_snapshot(te_batch, te_risk, 0.0)
    p0 = estimate_breslow_survival_probs(train_times=tr_t0, train_events=tr_e0, train_risks=tr_r0, eval_risks=te_r0, horizons=horizons)
    bs0 = compute_landmark_brier_and_ibs(train_times=tr_t0, train_events=tr_e0, eval_times=te_t0, eval_events=te_e0, eval_surv_probs=p0, horizons=horizons)

    tr_t12, tr_e12, tr_r12 = _extract_landmark_snapshot(tr_batch, tr_risk, 12.0)
    te_t12, te_e12, te_r12 = _extract_landmark_snapshot(te_batch, te_risk, 12.0)
    p12 = estimate_breslow_survival_probs(train_times=tr_t12, train_events=tr_e12, train_risks=tr_r12, eval_risks=te_r12, horizons=horizons)
    bs12 = compute_landmark_brier_and_ibs(train_times=tr_t12, train_events=tr_e12, eval_times=te_t12, eval_events=te_e12, eval_surv_probs=p12, horizons=horizons)

    return {
        "td_cindex": td_cidx,
        "lm0_cindex": lm0["cindex"],
        "lm0_auc24": lm0["horizon_auc"],
        "lm0_ibs": bs0["ibs"],
        "lm0_brier24": bs0["brier_by_horizon"]["24m"],
        "lm12_cindex": lm12["cindex"],
        "lm12_auc36": lm12["horizon_auc"],
        "lm12_ibs": bs12["ibs"],
        "lm12_brier24": bs12["brier_by_horizon"]["24m"],
        "lm24_cindex": lm24["cindex"],
        "lm24_auc48": lm24["horizon_auc"],
    }


def _fit_predict_cox_static(
    tr_df: pd.DataFrame, te_df: pd.DataFrame, tr_batch: dict, te_batch: dict,
    prep: FoldDynamicClinicalPreprocessor, cols: tuple[str, ...], penalizer: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    tr_b = tr_df.sort_values(["RID", "event_order"]).groupby("RID", as_index=False).first()
    te_b = te_df.sort_values(["RID", "event_order"]).groupby("RID", as_index=False).first()
    x_tr = prep.transform_dataframe(tr_b, cols=cols)
    keep = [c for c in x_tr.columns if float(x_tr[c].std()) > 1e-6]
    x_tr = x_tr[keep].copy()
    x_tr["duration"] = pd.to_numeric(tr_b["patient_time_months"], errors="coerce").clip(lower=1e-4)
    x_tr["event"] = pd.to_numeric(tr_b["patient_event_ad"], errors="coerce").astype(int)
    cph = CoxPHFitter(penalizer=penalizer).fit(x_tr, duration_col="duration", event_col="event")

    def _broadcast(df_base: pd.DataFrame, batch: dict) -> np.ndarray:
        x_eval = prep.transform_dataframe(df_base, cols=tuple(keep))
        hz = cph.predict_log_partial_hazard(x_eval).to_numpy(dtype=np.float64)
        rmap = dict(zip(df_base["RID"].astype(int), hz))
        mat = np.zeros_like(batch["t_start"], dtype=np.float64)
        for i, rid in enumerate(batch["rids"]):
            mat[i, :] = rmap.get(rid, 0.0)
        return mat

    return _broadcast(tr_b, tr_batch), _broadcast(te_b, te_batch)


def _fit_predict_cox_tv(
    tr_df: pd.DataFrame, te_df: pd.DataFrame, tr_batch: dict, te_batch: dict,
    prep: FoldDynamicClinicalPreprocessor, cols: tuple[str, ...], penalizer: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    tr_s = tr_df.sort_values(["RID", "event_order"]).reset_index(drop=True)
    te_s = te_df.sort_values(["RID", "event_order"]).reset_index(drop=True)
    x_tr = prep.transform_dataframe(tr_s, cols=cols)
    keep = [c for c in x_tr.columns if float(x_tr[c].std()) > 1e-6]
    x_tr = x_tr[keep].copy()
    x_tr["RID"] = tr_s["RID"].astype(int).to_numpy()
    ts = pd.to_numeric(tr_s["t_start"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    te = pd.to_numeric(tr_s["t_stop"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    ev = pd.to_numeric(tr_s["event_interval"], errors="coerce").fillna(0).to_numpy(dtype=int)
    te = np.where((ev == 1) & (te <= ts), ts + 1e-4, te)
    active = te > ts
    x_tr["start"], x_tr["stop"], x_tr["event"] = ts, te, ev
    x_tr = x_tr.loc[active].reset_index(drop=True)

    ctv = CoxTimeVaryingFitter(penalizer=penalizer).fit(x_tr, id_col="RID", start_col="start", stop_col="stop", event_col="event")

    def _to_mat(df_s: pd.DataFrame, batch: dict) -> np.ndarray:
        hz = ctv.predict_log_partial_hazard(prep.transform_dataframe(df_s, cols=tuple(keep))).to_numpy(dtype=np.float64)
        mat = np.zeros_like(batch["t_start"], dtype=np.float64)
        rid_to_row = {rid: i for i, rid in enumerate(batch["rids"])}
        for rid, grp in df_s.groupby("RID", sort=True):
            idxs = grp.index.to_numpy()
            mat[rid_to_row[int(rid)], : len(idxs)] = hz[idxs]
        return mat

    hr_df = ctv.summary[["coef", "exp(coef)", "se(coef)", "p"]].reset_index().rename(columns={"covariate": "feature"})
    return _to_mat(tr_s, tr_batch), _to_mat(te_s, te_batch), hr_df


def _train_predict_neural(
    *,
    model_cls: type[nn.Module],
    tr_df: pd.DataFrame,
    tr_batch_full: dict,
    te_batch: dict,
    prep: FoldDynamicClinicalPreprocessor,
    seed: int,
    epochs: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    pt = tr_df.groupby("RID", sort=True)["patient_event_ad"].max().reset_index()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    i_tr, i_va = next(sss.split(pt["RID"], pt["patient_event_ad"]))
    r_tr = set(pt.iloc[i_tr]["RID"].astype(int))
    r_va = set(pt.iloc[i_va]["RID"].astype(int))

    b_tr = _assemble_dynamic_batch(tr_df[tr_df["RID"].isin(r_tr)], prep)
    b_va = _assemble_dynamic_batch(tr_df[tr_df["RID"].isin(r_va)], prep)

    dev = torch.device(device)
    model = model_cls(in_dim=b_tr["x"].shape[2]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-3)

    def _to_t(b: dict):
        return (
            torch.tensor(b["x"], dtype=torch.float32, device=dev),
            torch.tensor(b["valid"], dtype=torch.bool, device=dev),
            torch.tensor(b["t_start"], dtype=torch.float32, device=dev),
            torch.tensor(b["t_stop"], dtype=torch.float32, device=dev),
            torch.tensor(b["event"], dtype=torch.float32, device=dev),
        )

    t_tr, t_va = _to_t(b_tr), _to_t(b_va)
    t_tr_full, t_te = _to_t(tr_batch_full), _to_t(te_batch)

    best_val = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        r = model(t_tr[0], t_tr[1])
        v = t_tr[1]
        loss = counting_process_cox_loss(r[v], t_tr[2][v], t_tr[3][v], t_tr[4][v])
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            r_va_np = model(t_va[0], t_va[1]).detach().cpu().numpy()
        vc = compute_counting_process_cindex(
            b_va["t_start"][b_va["valid"]], b_va["t_stop"][b_va["valid"]],
            b_va["event"][b_va["valid"]], r_va_np[b_va["valid"]],
        )
        if np.isfinite(vc) and vc > best_val + 1e-4:
            best_val = vc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 15:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        r_tr_full = model(t_tr_full[0], t_tr_full[1]).detach().cpu().numpy().astype(np.float64)
        r_te_out = model(t_te[0], t_te[1]).detach().cpu().numpy().astype(np.float64)
    return r_tr_full, r_te_out


def _generate_hr_and_calibration_figure(
    hr_summary: pd.DataFrame,
    model_summary: dict[str, dict[str, Any]],
    out_dir: Path,
) -> Path:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 180, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Hazard Ratio Forest Plot (top 12 strongest features by |coef|)
    top = hr_summary.reindex(hr_summary["coef_mean"].abs().sort_values(ascending=False).index).head(12).copy()
    y = np.arange(len(top))
    colors = ["#d93025" if c > 0 else "#188038" for c in top["coef_mean"]]
    xerr_low = top["hr_mean"] - top["hr_ci95_low"]
    xerr_high = top["hr_ci95_high"] - top["hr_mean"]
    axes[0].axvline(1.0, color="#202124", linestyle="--", linewidth=1.1)
    axes[0].errorbar(
        top["hr_mean"], y, xerr=[np.maximum(0, xerr_low), np.maximum(0, xerr_high)],
        fmt="o", color="#202124", ecolor="#5f6368", capsize=3, markersize=5,
    )
    axes[0].scatter(top["hr_mean"], y, c=colors, s=42, zorder=5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(top["feature"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Hazard Ratio per 1 SD (5-Fold Mean & 95% CI)")
    axes[0].set_title("Top Dynamic Clinical Predictors (Time-Varying Cox)", fontweight="bold")

    # Right: Integrated Brier Score (Lower is Better) at Landmark 0m vs 12m
    order = [
        ("cox_baseline_static", "Static Cox (t=0)"),
        ("cox_tv_current_only", "TV-Cox (Current)"),
        ("cox_tv_dynamic_engineered", "TV-Cox (+Traj)"),
        ("deepsurv_dynamic_mlp", "DeepSurv MLP"),
        ("gru_attn_dynamic", "Causal GRU+Attn"),
    ]
    x = np.arange(len(order))
    w = 0.35
    ibs0 = [model_summary[k]["lm0_ibs_mean"] for k, _ in order]
    ibs12 = [model_summary[k]["lm12_ibs_mean"] for k, _ in order]
    axes[1].bar(x - w / 2, ibs0, width=w, label="Landmark 0m IBS (12-36m)", color="#5f6368", alpha=0.85)
    axes[1].bar(x + w / 2, ibs12, width=w, label="Landmark 12m IBS (24-48m)", color="#1a73e8", alpha=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in order], rotation=18, ha="right")
    axes[1].set_ylabel("IPCW Integrated Brier Score (Lower = Better)")
    axes[1].set_title("Calibration & Overall Accuracy (IPCW IBS)", fontweight="bold")
    axes[1].set_ylim(0.0, max(max(ibs0), max(ibs12)) * 1.25)
    for xi, (v0, v12) in enumerate(zip(ibs0, ibs12)):
        axes[1].text(xi - w / 2, v0 + 0.002, f"{v0:.3f}", ha="center", va="bottom", fontsize=8)
        axes[1].text(xi + w / 2, v12 + 0.002, f"{v12:.3f}", ha="center", va="bottom", fontsize=8)
    axes[1].legend(loc="upper right")

    fig.suptitle("Dynamic Clinical Time-Dependent Survival: Hazard Ratios & IPCW Calibration (N = 1,233)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig_path = fig_dir / "fig4_dynamic_clinical_hr_and_calibration.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(fig_path, REPORT_FIG_DIR / fig_path.name)
    return fig_path


def run_dynamic_clinical_5fold_suite(
    *,
    timeline_csv: Path = DEFAULT_TIMELINE,
    output_dir: Path = DEFAULT_OUT_DIR,
    epochs: int = 80,
    n_boot: int = 500,
    seed: int = 42,
    device: str = "auto",
) -> dict[str, Any]:
    dev = "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    tl_raw = pd.read_csv(timeline_csv, low_memory=False)
    tl_raw["RID"] = pd.to_numeric(tl_raw["RID"], errors="raise").astype(int)

    split_df, split_summary = build_patient_5fold_splits(tl_raw, n_splits=5, seed=seed)
    elig_rids = set(split_df["RID"].astype(int))
    tl_feat = build_causal_dynamic_clinical_features(tl_raw[tl_raw["RID"].isin(elig_rids)].copy())

    base_cols = CURRENT_CLIN_COLS + DEMO_COLS
    model_folds: dict[str, list[dict[str, float]]] = {}
    hr_folds: list[pd.DataFrame] = []
    oof_patients: list[dict[str, np.ndarray]] = []

    for fold in range(5):
        print(f"  [dynamic_clinical] fold {fold + 1}/5...", flush=True)
        test_rids = set(split_df.loc[split_df["fold"] == fold, "RID"].astype(int))
        train_rids = elig_rids - test_rids
        tr_df = tl_feat[tl_feat["RID"].isin(train_rids)].copy()
        te_df = tl_feat[tl_feat["RID"].isin(test_rids)].copy()

        prep = FoldDynamicClinicalPreprocessor().fit(tr_df)
        tr_batch = _assemble_dynamic_batch(tr_df, prep)
        te_batch = _assemble_dynamic_batch(te_df, prep)

        tr_preds: dict[str, np.ndarray] = {}
        te_preds: dict[str, np.ndarray] = {}

        tr_preds["cox_baseline_static"], te_preds["cox_baseline_static"] = _fit_predict_cox_static(
            tr_df, te_df, tr_batch, te_batch, prep, cols=base_cols, penalizer=0.1
        )
        tr_preds["cox_tv_current_only"], te_preds["cox_tv_current_only"], _ = _fit_predict_cox_tv(
            tr_df, te_df, tr_batch, te_batch, prep, cols=base_cols, penalizer=0.1
        )
        tr_preds["cox_tv_dynamic_engineered"], te_preds["cox_tv_dynamic_engineered"], hr_f = _fit_predict_cox_tv(
            tr_df, te_df, tr_batch, te_batch, prep, cols=ALL_ENGINEERED_CLIN_COLS, penalizer=0.25
        )
        hr_f["fold"] = fold
        hr_folds.append(hr_f)

        tr_preds["deepsurv_dynamic_mlp"], te_preds["deepsurv_dynamic_mlp"] = _train_predict_neural(
            model_cls=DynamicDeepSurvMLP, tr_df=tr_df, tr_batch_full=tr_batch, te_batch=te_batch,
            prep=prep, seed=seed + fold, epochs=epochs, device=dev,
        )
        tr_preds["gru_attn_dynamic"], te_preds["gru_attn_dynamic"] = _train_predict_neural(
            model_cls=DynamicCausalGRUAttentionNet, tr_df=tr_df, tr_batch_full=tr_batch, te_batch=te_batch,
            prep=prep, seed=seed + 100 + fold, epochs=epochs, device=dev,
        )

        for name in te_preds:
            model_folds.setdefault(name, []).append(
                _evaluate_full_model(tr_batch, te_batch, tr_preds[name], te_preds[name])
            )

        for i in range(len(te_batch["rids"])):
            v = te_batch["valid"][i]
            rec = {
                "t_start": te_batch["t_start"][i, v],
                "t_stop": te_batch["t_stop"][i, v],
                "event": te_batch["event"][i, v],
            }
            for name, rmat in te_preds.items():
                rec[name] = rmat[i, v]
            oof_patients.append(rec)

    # Aggregate 5-fold metrics
    metric_keys = (
        "td_cindex", "lm0_cindex", "lm0_auc24", "lm0_ibs", "lm0_brier24",
        "lm12_cindex", "lm12_auc36", "lm12_ibs", "lm12_brier24", "lm24_cindex", "lm24_auc48",
    )
    models_out: dict[str, dict[str, Any]] = {}
    for name, folds in model_folds.items():
        agg: dict[str, Any] = {"per_fold": folds}
        for mk in metric_keys:
            vals = [float(f[mk]) for f in folds if np.isfinite(f[mk])]
            agg[f"{mk}_mean"] = round(float(np.mean(vals)), 4) if vals else float("nan")
            agg[f"{mk}_std"] = round(float(np.std(vals)), 4) if vals else float("nan")
        models_out[name] = agg

    # Pool Hazard Ratios across 5 folds
    hr_all = pd.concat(hr_folds, ignore_index=True)
    hr_summary = (
        hr_all.groupby("feature", as_index=False)
        .agg(
            coef_mean=("coef", "mean"),
            coef_se_mean=("se(coef)", "mean"),
            p_median=("p", "median"),
        )
    )
    hr_summary["hr_mean"] = np.exp(hr_summary["coef_mean"])
    hr_summary["hr_ci95_low"] = np.exp(hr_summary["coef_mean"] - 1.96 * hr_summary["coef_se_mean"])
    hr_summary["hr_ci95_high"] = np.exp(hr_summary["coef_mean"] + 1.96 * hr_summary["coef_se_mean"])
    hr_summary = hr_summary.sort_values("coef_mean", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)

    print(f"  [dynamic_clinical] running {n_boot} vectorized paired bootstraps...", flush=True)
    comparisons = _compute_all_paired_bootstraps(
        oof_patients,
        {
            "tv_current_vs_static_baseline": ("cox_tv_current_only", "cox_baseline_static"),
            "tv_engineered_vs_static_baseline": ("cox_tv_dynamic_engineered", "cox_baseline_static"),
            "tv_engineered_vs_tv_current": ("cox_tv_dynamic_engineered", "cox_tv_current_only"),
            "deepsurv_mlp_vs_tv_current": ("deepsurv_dynamic_mlp", "cox_tv_current_only"),
            "gru_attn_dynamic_vs_tv_current": ("gru_attn_dynamic", "cox_tv_current_only"),
            "gru_attn_dynamic_vs_static_baseline": ("gru_attn_dynamic", "cox_baseline_static"),
        },
        n_boot=n_boot,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    hr_summary.to_csv(output_dir / "dynamic_clinical_hazard_ratios.csv", index=False)

    tbl_rows = []
    for mname, mdata in models_out.items():
        tbl_rows.append(
            {
                "model": mname,
                "td_cindex_mean": mdata["td_cindex_mean"],
                "td_cindex_std": mdata["td_cindex_std"],
                "lm0_cindex": mdata["lm0_cindex_mean"],
                "lm0_auc24": mdata["lm0_auc24_mean"],
                "lm0_ibs": mdata["lm0_ibs_mean"],
                "lm12_cindex": mdata["lm12_cindex_mean"],
                "lm12_auc36": mdata["lm12_auc36_mean"],
                "lm12_ibs": mdata["lm12_ibs_mean"],
                "lm24_cindex": mdata["lm24_cindex_mean"],
                "lm24_auc48": mdata["lm24_auc48_mean"],
            }
        )
    tbl = pd.DataFrame(tbl_rows)
    tbl.to_csv(output_dir / "dynamic_clinical_benchmark_table.csv", index=False)

    fig_path = _generate_hr_and_calibration_figure(hr_summary, models_out, output_dir)

    summary = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "device": dev,
        "seed": seed,
        "n_boot": n_boot,
        "engineered_feature_count": len(ALL_ENGINEERED_CLIN_COLS),
        "split_summary": split_summary,
        "models": models_out,
        "paired_bootstrap_comparisons": comparisons,
        "figure": fig_path.name,
        "participant_identifiers_included": False,
    }
    (output_dir / "dynamic_clinical_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print("\n=== DYNAMIC CLINICAL TIME-DEPENDENT SURVIVAL BENCHMARK ===")
    print(tbl.to_string(index=False))
    print("\n=== TOP 8 DYNAMIC CLINICAL HAZARD RATIOS ===")
    print(hr_summary.head(8)[["feature", "hr_mean", "hr_ci95_low", "hr_ci95_high", "p_median"]].to_string(index=False))
    print("\n=== PAIRED BOOTSTRAP ===")
    print(json.dumps(comparisons, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 5-fold Dynamic Clinical Time-Dependent Survival benchmark.")
    parser.add_argument("--timeline", type=Path, default=DEFAULT_TIMELINE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    run_dynamic_clinical_5fold_suite(
        timeline_csv=args.timeline,
        output_dir=args.output_dir,
        epochs=args.epochs,
        n_boot=args.n_boot,
        seed=args.seed,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
