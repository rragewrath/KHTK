#!/usr/bin/env python3
"""Phase 3 Controlled Multimodal Ablation & Paired Statistical Significance Suite.

Evaluates whether frozen 512-d MedicalNet longitudinal MRI embeddings add genuine
prognostic signal beyond dynamic clinical trajectories, with explicit Negative Controls
(shuffled MRI embeddings keeping identical MRI scan timing & ``mask_mri``) to separate
true brain-imaging signal from informative MRI-availability confounding.

Runs identically on:
  - Cohort A: Full MCI cohort (N = 1,233 eligible patients, 303 AD events)
  - Cohort B: MRI-present MCI cohort (N = 686 patients with >= 1 matched MRI, 177 AD events)

All clinical scaling, MRI L2-normalization + PCA, and early stopping are fitted
strictly inside each training fold (zero test-fold leakage).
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
from lifelines import CoxPHFitter, CoxTimeVaryingFitter
from sklearn.model_selection import StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.longitudinal_survival.dataset import (
    FoldClinicalPreprocessor,
    FoldMriPreprocessor,
    PaddedSequenceBatch,
    assemble_padded_sequences,
    canonical_image_id,
    load_embeddings_table,
)
from scripts.longitudinal_survival.metrics import (
    compute_counting_process_cindex,
    compute_landmark_metrics,
    counting_process_cox_loss,
)
from scripts.longitudinal_survival.models import ResidualGatedMultimodalSurvivalNet
from scripts.longitudinal_survival.splits import build_patient_5fold_splits

DEFAULT_TIMELINE = (
    REPO_ROOT / "data" / "manifests" / "master" / "unified_mci_multimodal_timeline_after_308.csv"
)
DEFAULT_EMBEDDINGS = (
    REPO_ROOT / "results" / "embeddings" / "batch_full_cohort_v1" / "embedding_features_full_cohort.csv"
)
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "longitudinal_survival"


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _shuffle_embeddings_dict(
    emb_map: dict[str, np.ndarray],
    seed: int,
) -> dict[str, np.ndarray]:
    """Permute embedding vectors across image_ids (preserves mask_mri & scan timing exactly)."""
    keys = sorted(emb_map.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(keys))
    return {keys[i]: emb_map[keys[perm[i]]] for i in range(len(keys))}


def _collect_train_mri_vectors(
    train_df: pd.DataFrame,
    emb_map: dict[str, np.ndarray],
) -> list[np.ndarray]:
    seen: set[str] = set()
    vecs: list[np.ndarray] = []
    sub = train_df[pd.to_numeric(train_df["mask_mri"], errors="coerce") == 1]
    for raw_id in sub["mri_image_id"]:
        cid = canonical_image_id(raw_id)
        if cid and cid not in seen and cid in emb_map:
            seen.add(cid)
            vecs.append(emb_map[cid])
    return vecs


def _evaluate_predictions(
    batch: PaddedSequenceBatch,
    risk_mat: np.ndarray,
) -> dict[str, float]:
    valid = batch.valid_mask
    td_cidx = compute_counting_process_cindex(
        batch.t_start[valid],
        batch.t_stop[valid],
        batch.event_interval[valid],
        risk_mat[valid],
    )
    lm0 = compute_landmark_metrics(
        patient_times=batch.patient_time,
        patient_events=batch.patient_event,
        event_months=batch.months,
        valid_mask=batch.valid_mask,
        interval_risks=risk_mat,
        landmark_month=0.0,
        horizon_delta_months=24.0,
    )
    lm12 = compute_landmark_metrics(
        patient_times=batch.patient_time,
        patient_events=batch.patient_event,
        event_months=batch.months,
        valid_mask=batch.valid_mask,
        interval_risks=risk_mat,
        landmark_month=12.0,
        horizon_delta_months=24.0,
    )
    return {
        "td_cindex": td_cidx,
        "landmark_0m_cindex": lm0["cindex"],
        "landmark_0m_auc_24m": lm0["horizon_auc"],
        "landmark_12m_cindex": lm12["cindex"],
        "landmark_12m_auc_36m": lm12["horizon_auc"],
    }


def _fit_predict_baseline_cox(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_batch: PaddedSequenceBatch,
    prep: FoldClinicalPreprocessor,
    penalizer: float = 0.1,
) -> np.ndarray:
    tr_base = train_df.sort_values(["RID", "event_order"]).groupby("RID", as_index=False).first()
    x_tr = prep.transform_cox_covariates(tr_base)
    keep_cols = [c for c in x_tr.columns if float(x_tr[c].std()) > 1e-6]
    x_tr = x_tr[keep_cols].copy()
    x_tr["duration"] = pd.to_numeric(tr_base["patient_time_months"], errors="coerce").clip(lower=1e-4)
    x_tr["event"] = pd.to_numeric(tr_base["patient_event_ad"], errors="coerce").astype(int)

    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(x_tr, duration_col="duration", event_col="event")

    te_base = test_df.sort_values(["RID", "event_order"]).groupby("RID", as_index=False).first()
    x_te = prep.transform_cox_covariates(te_base)[keep_cols]
    log_hz = cph.predict_log_partial_hazard(x_te).to_numpy(dtype=np.float64)
    risk_by_rid = dict(zip(te_base["RID"].astype(int), log_hz))

    risk_mat = np.zeros_like(test_batch.t_start, dtype=np.float64)
    for b_idx, rid in enumerate(test_batch.rids):
        risk_mat[b_idx, :] = risk_by_rid.get(rid, 0.0)
    return risk_mat


def _build_tv_cox_frame(
    df_in: pd.DataFrame,
    clin_prep: FoldClinicalPreprocessor,
    mri_proj_map: dict[str, np.ndarray] | None,
    mri_dim: int,
    *,
    include_clinical: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_s = df_in.sort_values(["RID", "event_order"]).reset_index(drop=True).copy()
    if include_clinical:
        for col in ("MMSCORE", "TOTAL13", "TOTSCORE", "CDRSB", "CDGLOBAL", "FAQTOTAL"):
            df_s[col] = df_s.groupby("RID")[col].ffill()
        x = clin_prep.transform_cox_covariates(df_s)
    else:
        x = pd.DataFrame(index=df_s.index)

    if mri_proj_map is not None and mri_dim > 0:
        mri_mat = np.full((len(df_s), mri_dim), np.nan, dtype=np.float64)
        for i, (mm, raw_id) in enumerate(zip(df_s["mask_mri"], df_s["mri_image_id"])):
            if int(mm) == 1:
                vec = mri_proj_map.get(canonical_image_id(raw_id))
                if vec is not None:
                    mri_mat[i] = vec
        mri_cols = [f"mri_pc_{k:02d}" for k in range(mri_dim)]
        mri_df = pd.DataFrame(mri_mat, columns=mri_cols, index=df_s.index)
        mri_df["RID_tmp"] = df_s["RID"].astype(int)
        # Strict causal carry-forward (LOCF) per patient; 0.0 before first MRI
        mri_df[mri_cols] = mri_df.groupby("RID_tmp")[mri_cols].ffill().fillna(0.0)
        x = pd.concat([x, mri_df[mri_cols]], axis=1)

    return df_s, x


def _fit_predict_tv_cox(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_batch: PaddedSequenceBatch,
    clin_prep: FoldClinicalPreprocessor,
    mri_proj_map: dict[str, np.ndarray] | None = None,
    mri_dim: int = 0,
    *,
    include_clinical: bool = True,
    penalizer: float = 0.5,
) -> np.ndarray:
    tr_s, x_tr = _build_tv_cox_frame(
        train_df, clin_prep, mri_proj_map, mri_dim, include_clinical=include_clinical
    )
    keep_cols = [c for c in x_tr.columns if float(x_tr[c].std()) > 1e-6]
    x_tr = x_tr[keep_cols].copy()
    x_tr["RID"] = tr_s["RID"].astype(int).to_numpy()
    ts = pd.to_numeric(tr_s["t_start"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    te = pd.to_numeric(tr_s["t_stop"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    ev = pd.to_numeric(tr_s["event_interval"], errors="coerce").fillna(0).to_numpy(dtype=int)
    te = np.where((ev == 1) & (te <= ts), ts + 1e-4, te)
    keep = te > ts
    x_tr["start"] = ts
    x_tr["stop"] = te
    x_tr["event"] = ev
    x_tr = x_tr.loc[keep].reset_index(drop=True)

    ctv = CoxTimeVaryingFitter(penalizer=penalizer)
    ctv.fit(x_tr, id_col="RID", start_col="start", stop_col="stop", event_col="event")

    te_s, x_te = _build_tv_cox_frame(
        test_df, clin_prep, mri_proj_map, mri_dim, include_clinical=include_clinical
    )
    log_hz = ctv.predict_log_partial_hazard(x_te[keep_cols]).to_numpy(dtype=np.float64)

    risk_mat = np.zeros_like(test_batch.t_start, dtype=np.float64)
    rid_to_row = {rid: idx for idx, rid in enumerate(test_batch.rids)}
    for rid, grp in te_s.groupby("RID", sort=True):
        b_idx = rid_to_row[int(rid)]
        idxs = grp.index.to_numpy()
        risk_mat[b_idx, : len(idxs)] = log_hz[idxs]
    return risk_mat


def _train_predict_residual_gated(
    *,
    train_df: pd.DataFrame,
    test_batch: PaddedSequenceBatch,
    clin_prep: FoldClinicalPreprocessor,
    mri_proj_map: dict[str, np.ndarray] | None,
    mri_dim: int,
    use_mri: bool,
    mri_only: bool,
    seed: int,
    epochs: int,
    device: str,
) -> tuple[np.ndarray, float | None]:
    _set_seed(seed)
    pt_df = train_df.groupby("RID", sort=True)["patient_event_ad"].max().reset_index()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, val_idx = next(sss.split(pt_df["RID"], pt_df["patient_event_ad"]))
    inner_tr_rids = set(pt_df.iloc[tr_idx]["RID"].astype(int))
    inner_val_rids = set(pt_df.iloc[val_idx]["RID"].astype(int))

    tr_batch = assemble_padded_sequences(
        train_df[train_df["RID"].isin(inner_tr_rids)],
        clin_prep,
        embeddings_lookup=mri_proj_map,
        mri_dim=max(1, mri_dim),
        use_mri=use_mri,
    )
    val_batch = assemble_padded_sequences(
        train_df[train_df["RID"].isin(inner_val_rids)],
        clin_prep,
        embeddings_lookup=mri_proj_map,
        mri_dim=max(1, mri_dim),
        use_mri=use_mri,
    )

    dev = torch.device(device)
    model = ResidualGatedMultimodalSurvivalNet(
        clin_dim=tr_batch.clin.shape[2],
        mri_dim=max(1, mri_dim),
        hidden_dim=48,
        use_mri=use_mri,
        mri_only=mri_only,
        dropout=0.3,
        mri_dropout=0.45,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-3)

    def _to_t(b: PaddedSequenceBatch):
        mc = np.zeros_like(b.mask_clin) if mri_only else b.mask_clin
        return (
            torch.tensor(b.clin, dtype=torch.float32, device=dev),
            torch.tensor(b.mri, dtype=torch.float32, device=dev),
            torch.tensor(mc, dtype=torch.float32, device=dev),
            torch.tensor(b.mask_mri, dtype=torch.float32, device=dev),
            torch.tensor(b.valid_mask, dtype=torch.bool, device=dev),
            torch.tensor(b.t_start, dtype=torch.float32, device=dev),
            torch.tensor(b.t_stop, dtype=torch.float32, device=dev),
            torch.tensor(b.event_interval, dtype=torch.float32, device=dev),
        )

    tr_t = _to_t(tr_batch)
    val_t = _to_t(val_batch)
    te_t = _to_t(test_batch)

    best_val = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        r_tr = model(tr_t[0], tr_t[1], tr_t[2], tr_t[3], tr_t[4])
        v_tr = tr_t[4]
        loss = counting_process_cox_loss(r_tr[v_tr], tr_t[5][v_tr], tr_t[6][v_tr], tr_t[7][v_tr])
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            r_val = model(val_t[0], val_t[1], val_t[2], val_t[3], val_t[4]).detach().cpu().numpy()
        val_cidx = compute_counting_process_cindex(
            val_batch.t_start[val_batch.valid_mask],
            val_batch.t_stop[val_batch.valid_mask],
            val_batch.event_interval[val_batch.valid_mask],
            r_val[val_batch.valid_mask],
        )
        if np.isfinite(val_cidx) and val_cidx > best_val + 1e-4:
            best_val = val_cidx
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 15:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        r_te = model(te_t[0], te_t[1], te_t[2], te_t[3], te_t[4]).detach().cpu().numpy()
        gate_val = float(torch.sigmoid(model.mri_gate_logit).item()) if (use_mri and not mri_only) else None
    return r_te.astype(np.float64), gate_val


def _compute_all_paired_bootstraps(
    oof_patients: list[dict[str, np.ndarray]],
    pairs: dict[str, tuple[str, str]],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Fast vectorized patient-clustered paired bootstrap sharing risk-set masks across models."""
    rng = np.random.default_rng(seed)
    n_pt = len(oof_patients)
    model_names = sorted({m for a, b in pairs.values() for m in (a, b)})

    def _eval_cindex_all(ts: np.ndarray, te: np.ndarray, ev: np.ndarray, risks: dict[str, np.ndarray]) -> dict[str, float]:
        valid = te > ts
        ts_v, te_v, ev_v = ts[valid], te[valid], ev[valid]
        event_idx = np.where(ev_v == 1)[0]
        if len(event_idx) == 0:
            return {m: float("nan") for m in model_names}
        # Vectorized risk-set boolean matrix: (E, N_valid)
        t_j = te_v[event_idx][:, None]  # (E, 1)
        at_risk = (ts_v[None, :] < t_j) & ((te_v[None, :] > t_j) | ((te_v[None, :] == t_j) & (ev_v[None, :] == 0)))
        at_risk[np.arange(len(event_idx)), event_idx] = False
        comparable = float(at_risk.sum())
        if comparable <= 0.0:
            return {m: float("nan") for m in model_names}
        out: dict[str, float] = {}
        for m in model_names:
            rk_v = risks[m][valid]
            r_j = rk_v[event_idx][:, None]
            diff = r_j - rk_v[None, :]
            conc = float(np.sum((diff > 0.0) & at_risk)) + 0.5 * float(np.sum((diff == 0.0) & at_risk))
            out[m] = conc / comparable
        return out

    # Full OOF point estimates
    ts_all = np.concatenate([p["t_start"] for p in oof_patients])
    te_all = np.concatenate([p["t_stop"] for p in oof_patients])
    ev_all = np.concatenate([p["event"] for p in oof_patients])
    risks_all = {m: np.concatenate([p[m] for p in oof_patients]) for m in model_names}
    point_c = _eval_cindex_all(ts_all, te_all, ev_all, risks_all)

    boot_diffs: dict[str, list[float]] = {k: [] for k in pairs}
    for _ in range(n_boot):
        idxs = rng.integers(0, n_pt, size=n_pt)
        ts = np.concatenate([oof_patients[i]["t_start"] for i in idxs])
        te = np.concatenate([oof_patients[i]["t_stop"] for i in idxs])
        ev = np.concatenate([oof_patients[i]["event"] for i in idxs])
        risks_b = {m: np.concatenate([oof_patients[i][m] for i in idxs]) for m in model_names}
        c_b = _eval_cindex_all(ts, te, ev, risks_b)
        for pname, (ma, mb) in pairs.items():
            if np.isfinite(c_b[ma]) and np.isfinite(c_b[mb]):
                boot_diffs[pname].append(c_b[ma] - c_b[mb])

    results: dict[str, dict[str, float]] = {}
    for pname, (ma, mb) in pairs.items():
        arr = np.asarray(boot_diffs[pname], dtype=np.float64)
        p_one = float(np.mean(arr <= 0.0)) if len(arr) > 0 else float("nan")
        p_two = float(min(1.0, 2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))) if len(arr) > 0 else float("nan")
        results[pname] = {
            "oof_cindex_a": round(float(point_c[ma]), 4),
            "oof_cindex_b": round(float(point_c[mb]), 4),
            "delta_cindex": round(float(point_c[ma] - point_c[mb]), 4),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 4) if len(arr) > 0 else float("nan"),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 4) if len(arr) > 0 else float("nan"),
            "p_one_sided_a_gt_b": round(p_one, 4),
            "p_two_sided": round(p_two, 4),
        }
    return results


def _aggregate_metrics(folds: list[dict[str, float]]) -> dict[str, Any]:
    keys = (
        "td_cindex",
        "landmark_0m_cindex",
        "landmark_0m_auc_24m",
        "landmark_12m_cindex",
        "landmark_12m_auc_36m",
    )
    out: dict[str, Any] = {"per_fold": folds}
    for k in keys:
        vals = [float(m[k]) for m in folds if np.isfinite(m[k])]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4) if vals else float("nan")
        out[f"{k}_std"] = round(float(np.std(vals)), 4) if vals else float("nan")
    return out


def run_cohort_ablation(
    *,
    cohort_name: str,
    tl_df: pd.DataFrame,
    emb_map: dict[str, np.ndarray],
    seed: int = 42,
    epochs: int = 80,
    n_boot: int = 500,
    device: str = "cuda",
    include_mri_only: bool = False,
) -> tuple[dict[str, Any], list[dict[str, np.ndarray]]]:
    split_df, split_summary = build_patient_5fold_splits(tl_df, n_splits=5, seed=seed)
    elig_rids = set(split_df["RID"].astype(int))
    tl_elig = tl_df[tl_df["RID"].isin(elig_rids)].copy()

    emb_shuffled = _shuffle_embeddings_dict(emb_map, seed=seed + 999)

    model_folds: dict[str, list[dict[str, float]]] = {}
    oof_patients: list[dict[str, np.ndarray]] = []
    learned_gates: dict[str, list[float]] = {"real": [], "shuffled": []}

    for fold in range(5):
        print(f"  [{cohort_name}] fold {fold + 1}/5...", flush=True)
        test_rids = set(split_df.loc[split_df["fold"] == fold, "RID"].astype(int))
        train_rids = elig_rids - test_rids
        train_df = tl_elig[tl_elig["RID"].isin(train_rids)].copy()
        test_df = tl_elig[tl_elig["RID"].isin(test_rids)].copy()

        # Pure clinical preprocessor (ZERO awareness of MRI schedule / delta_t_mri!)
        clin_prep = FoldClinicalPreprocessor(include_mri_time_delta=False).fit(train_df)

        # Fit MRI PCA strictly on training-fold MRI scans
        train_mri_vecs_real = _collect_train_mri_vectors(train_df, emb_map)
        train_mri_vecs_shuf = _collect_train_mri_vectors(train_df, emb_shuffled)

        pca16 = FoldMriPreprocessor(n_components=16, l2_normalize=True).fit(train_mri_vecs_real)
        pca32 = FoldMriPreprocessor(n_components=32, l2_normalize=True).fit(train_mri_vecs_real)
        pca32_shuf = FoldMriPreprocessor(n_components=32, l2_normalize=True).fit(train_mri_vecs_shuf)

        mri_p16_map = pca16.transform_dict(emb_map)
        mri_p32_map = pca32.transform_dict(emb_map)
        mri_p32_shuf_map = pca32_shuf.transform_dict(emb_shuffled)

        batch_clin = assemble_padded_sequences(test_df, clin_prep, embeddings_lookup=None, mri_dim=1, use_mri=False)
        batch_p32 = assemble_padded_sequences(test_df, clin_prep, embeddings_lookup=mri_p32_map, mri_dim=pca32.output_dim_, use_mri=True)
        batch_p32_shuf = assemble_padded_sequences(test_df, clin_prep, embeddings_lookup=mri_p32_shuf_map, mri_dim=pca32_shuf.output_dim_, use_mri=True)

        preds: dict[str, np.ndarray] = {}
        preds["cox_baseline_clin"] = _fit_predict_baseline_cox(train_df, test_df, batch_clin, clin_prep)
        preds["cox_tv_clin"] = _fit_predict_tv_cox(train_df, test_df, batch_clin, clin_prep, None, 0, penalizer=0.1)
        preds["cox_tv_mri_pca16"] = _fit_predict_tv_cox(train_df, test_df, batch_clin, clin_prep, mri_p16_map, pca16.output_dim_, penalizer=0.5)
        preds["cox_tv_mri_pca32"] = _fit_predict_tv_cox(train_df, test_df, batch_clin, clin_prep, mri_p32_map, pca32.output_dim_, penalizer=1.0)
        preds["cox_tv_mri_pca32_shuffled_ctrl"] = _fit_predict_tv_cox(train_df, test_df, batch_clin, clin_prep, mri_p32_shuf_map, pca32_shuf.output_dim_, penalizer=1.0)

        preds["gru_attn_clin"], _ = _train_predict_residual_gated(
            train_df=train_df, test_batch=batch_clin, clin_prep=clin_prep,
            mri_proj_map=None, mri_dim=1, use_mri=False, mri_only=False,
            seed=seed + fold, epochs=epochs, device=device,
        )
        preds["gru_attn_res_gated_pca32"], g_real = _train_predict_residual_gated(
            train_df=train_df, test_batch=batch_p32, clin_prep=clin_prep,
            mri_proj_map=mri_p32_map, mri_dim=pca32.output_dim_, use_mri=True, mri_only=False,
            seed=seed + 100 + fold, epochs=epochs, device=device,
        )
        preds["gru_attn_res_gated_pca32_shuffled_ctrl"], g_shuf = _train_predict_residual_gated(
            train_df=train_df, test_batch=batch_p32_shuf, clin_prep=clin_prep,
            mri_proj_map=mri_p32_shuf_map, mri_dim=pca32_shuf.output_dim_, use_mri=True, mri_only=False,
            seed=seed + 100 + fold, epochs=epochs, device=device,
        )
        if g_real is not None:
            learned_gates["real"].append(round(g_real, 4))
        if g_shuf is not None:
            learned_gates["shuffled"].append(round(g_shuf, 4))

        if include_mri_only:
            preds["cox_tv_mri_only_pca16"] = _fit_predict_tv_cox(
                train_df, test_df, batch_clin, clin_prep, mri_p16_map, pca16.output_dim_,
                include_clinical=False, penalizer=0.5,
            )
            preds["cox_tv_mri_only_pca32"] = _fit_predict_tv_cox(
                train_df, test_df, batch_clin, clin_prep, mri_p32_map, pca32.output_dim_,
                include_clinical=False, penalizer=1.0,
            )
            preds["gru_attn_mri_only_pca32"], _ = _train_predict_residual_gated(
                train_df=train_df, test_batch=batch_p32, clin_prep=clin_prep,
                mri_proj_map=mri_p32_map, mri_dim=pca32.output_dim_, use_mri=True, mri_only=True,
                seed=seed + 200 + fold, epochs=epochs, device=device,
            )

        for name, rmat in preds.items():
            model_folds.setdefault(name, []).append(_evaluate_predictions(batch_clin, rmat))

        # Store anonymized patient-level OOF interval arrays for paired bootstrap & KM plotting
        for i in range(len(batch_clin.rids)):
            v = batch_clin.valid_mask[i]
            rec = {
                "t_start": batch_clin.t_start[i, v],
                "t_stop": batch_clin.t_stop[i, v],
                "event": batch_clin.event_interval[i, v],
                "months": batch_clin.months[i, v],
                "patient_time": np.array([batch_clin.patient_time[i]], dtype=np.float32),
                "patient_event": np.array([batch_clin.patient_event[i]], dtype=np.float32),
            }
            for name, rmat in preds.items():
                rec[name] = rmat[i, v]
            oof_patients.append(rec)

    print(f"  [{cohort_name}] running {n_boot} vectorized paired bootstraps...", flush=True)
    comparisons = _compute_all_paired_bootstraps(
        oof_patients,
        {
            "cox_tv_clin_vs_cox_baseline": ("cox_tv_clin", "cox_baseline_clin"),
            "cox_tv_mri_pca16_vs_cox_tv_clin": ("cox_tv_mri_pca16", "cox_tv_clin"),
            "cox_tv_mri_pca32_vs_cox_tv_clin": ("cox_tv_mri_pca32", "cox_tv_clin"),
            "cox_tv_mri_pca32_vs_shuffled_ctrl": ("cox_tv_mri_pca32", "cox_tv_mri_pca32_shuffled_ctrl"),
            "gru_res_gated_pca32_vs_gru_clin": ("gru_attn_res_gated_pca32", "gru_attn_clin"),
            "gru_res_gated_pca32_vs_shuffled_ctrl": ("gru_attn_res_gated_pca32", "gru_attn_res_gated_pca32_shuffled_ctrl"),
            "gru_res_gated_pca32_vs_cox_tv_clin": ("gru_attn_res_gated_pca32", "cox_tv_clin"),
        },
        n_boot=n_boot,
        seed=seed,
    )

    report = {
        "cohort_name": cohort_name,
        "split_summary": split_summary,
        "learned_mri_gates": learned_gates,
        "models": {name: _aggregate_metrics(folds) for name, folds in model_folds.items()},
        "paired_bootstrap_comparisons": comparisons,
    }
    return report, oof_patients


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 controlled multimodal ablation & bootstrap suite.")
    parser.add_argument("--timeline", type=Path, default=DEFAULT_TIMELINE)
    parser.add_argument("--embeddings-csv", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    tl = pd.read_csv(args.timeline, low_memory=False)
    tl["RID"] = pd.to_numeric(tl["RID"], errors="raise").astype(int)
    emb_map = load_embeddings_table(args.embeddings_csv)

    mri_rids = set(tl.loc[pd.to_numeric(tl["mask_mri"], errors="coerce") == 1, "RID"].astype(int))
    tl_mri = tl[tl["RID"].isin(mri_rids)].copy()

    print(f"Running Phase 3 ablation on device={dev} (n_boot={args.n_boot})...", flush=True)
    rep_full, oof_full = run_cohort_ablation(
        cohort_name="full_mci_cohort_N1233",
        tl_df=tl,
        emb_map=emb_map,
        seed=args.seed,
        epochs=args.epochs,
        n_boot=args.n_boot,
        device=dev,
        include_mri_only=False,
    )
    rep_mri, oof_mri = run_cohort_ablation(
        cohort_name="mri_present_cohort_N686",
        tl_df=tl_mri,
        emb_map=emb_map,
        seed=args.seed,
        epochs=args.epochs,
        n_boot=args.n_boot,
        device=dev,
        include_mri_only=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "device": dev,
        "seed": args.seed,
        "n_boot": args.n_boot,
        "participant_identifiers_included": False,
        "cohorts": {
            "full_mci_N1233": rep_full,
            "mri_present_N686": rep_mri,
        },
    }
    (args.output_dir / "phase3_ablation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Save clean flat CSV table for reporting & plotting
    rows = []
    for cname, rep in summary["cohorts"].items():
        n_pt = rep["split_summary"]["total_eligible_patients"]
        n_ev = rep["split_summary"]["total_ad_events"]
        for mname, mdata in rep["models"].items():
            rows.append(
                {
                    "cohort": cname,
                    "n_patients": n_pt,
                    "n_ad_events": n_ev,
                    "model": mname,
                    "td_cindex_mean": mdata["td_cindex_mean"],
                    "td_cindex_std": mdata["td_cindex_std"],
                    "lm0_cindex_mean": mdata["landmark_0m_cindex_mean"],
                    "lm0_auc24_mean": mdata["landmark_0m_auc_24m_mean"],
                    "lm12_cindex_mean": mdata["landmark_12m_cindex_mean"],
                    "lm12_auc36_mean": mdata["landmark_12m_auc_36m_mean"],
                }
            )
    tbl_df = pd.DataFrame(rows)
    tbl_df.to_csv(args.output_dir / "phase3_ablation_table.csv", index=False)

    # Save anonymized OOF baseline & 12m landmark risk arrays for Kaplan-Meier plots (zero RIDs)
    km_payload: dict[str, np.ndarray] = {}
    for prefix, oof_list in (("full", oof_full), ("mri", oof_mri)):
        km_payload[f"{prefix}_patient_time"] = np.array([p["patient_time"][0] for p in oof_list], dtype=np.float32)
        km_payload[f"{prefix}_patient_event"] = np.array([p["patient_event"][0] for p in oof_list], dtype=np.int32)
        for mkey in ("cox_baseline_clin", "cox_tv_clin", "gru_attn_clin", "gru_attn_res_gated_pca32", "cox_tv_mri_pca16"):
            # Baseline risk (step 0) and latest risk at/before 12m
            r0 = np.array([p[mkey][0] for p in oof_list], dtype=np.float32)
            r12 = []
            for p in oof_list:
                elig = np.where(p["months"] <= 12.0 + 1e-6)[0]
                r12.append(float(p[mkey][elig[-1]]) if len(elig) > 0 else np.nan)
            km_payload[f"{prefix}_{mkey}_r0"] = r0
            km_payload[f"{prefix}_{mkey}_r12"] = np.array(r12, dtype=np.float32)
    np.savez_compressed(args.output_dir / "phase3_oof_km_arrays.npz", **km_payload)

    print("\n=== PHASE 3 ABLATION TABLE ===")
    print(tbl_df.to_string(index=False))
    print("\n=== PAIRED BOOTSTRAP (FULL N=1233) ===")
    print(json.dumps(rep_full["paired_bootstrap_comparisons"], indent=2))
    print("\n=== PAIRED BOOTSTRAP (MRI-PRESENT N=686) ===")
    print(json.dumps(rep_mri["paired_bootstrap_comparisons"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
