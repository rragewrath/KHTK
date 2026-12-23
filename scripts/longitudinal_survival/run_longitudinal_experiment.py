#!/usr/bin/env python3
"""5-fold patient-level Longitudinal Multimodal Time-Dependent Survival benchmark runner.

Supports:
  - ``--mode clinical_only``: runs Static Baseline Cox, Time-Varying Cox, and
    Causal Longitudinal GRU+Attention DeepSurv on dynamic clinical timelines.
  - ``--mode multimodal``: additionally runs Causal Longitudinal Multimodal
    GRU+Attention DeepSurv fusing dynamic clinical features + 512-d MedicalNet
    embeddings from ``embedding_features_full_cohort.csv``.
  - ``--mode mri_only``: evaluates Causal Longitudinal MRI-only GRU+Attention
    on patients with >= 1 matched MRI embedding.

All preprocessing (imputation, standardization) and early stopping are strictly
fitted inside each training fold with zero validation/test leakage. Outputs in
``--output-dir`` are anonymized (no participant IDs in JSON summaries).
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
    PaddedSequenceBatch,
    assemble_padded_sequences,
    load_embeddings_table,
)
from scripts.longitudinal_survival.metrics import (
    compute_counting_process_cindex,
    compute_landmark_metrics,
    counting_process_cox_loss,
)
from scripts.longitudinal_survival.models import LongitudinalMultimodalSurvivalNet
from scripts.longitudinal_survival.splits import build_patient_5fold_splits

DEFAULT_TIMELINE_CSV = (
    REPO_ROOT / "data" / "manifests" / "master" / "unified_mci_multimodal_timeline_after_308.csv"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "longitudinal_survival"


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _evaluate_interval_predictions(
    batch: PaddedSequenceBatch,
    risk_matrix: np.ndarray,
) -> dict[str, float]:
    valid = batch.valid_mask
    td_cindex = compute_counting_process_cindex(
        batch.t_start[valid],
        batch.t_stop[valid],
        batch.event_interval[valid],
        risk_matrix[valid],
    )
    lm0 = compute_landmark_metrics(
        patient_times=batch.patient_time,
        patient_events=batch.patient_event,
        event_months=batch.months,
        valid_mask=batch.valid_mask,
        interval_risks=risk_matrix,
        landmark_month=0.0,
        horizon_delta_months=24.0,
    )
    lm12 = compute_landmark_metrics(
        patient_times=batch.patient_time,
        patient_events=batch.patient_event,
        event_months=batch.months,
        valid_mask=batch.valid_mask,
        interval_risks=risk_matrix,
        landmark_month=12.0,
        horizon_delta_months=24.0,
    )
    return {
        "td_cindex": td_cindex,
        "landmark_0m_cindex": lm0["cindex"],
        "landmark_0m_auc_24m": lm0["horizon_auc"],
        "landmark_12m_cindex": lm12["cindex"],
        "landmark_12m_auc_36m": lm12["horizon_auc"],
    }


def _fit_predict_baseline_cox(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_batch: PaddedSequenceBatch,
    preprocessor: FoldClinicalPreprocessor,
    penalizer: float = 0.1,
) -> np.ndarray:
    """Fit static baseline CoxPH on each patient's earliest clinical visit, broadcast to all steps."""
    tr_base = (
        train_df.sort_values(["RID", "event_order"])
        .groupby("RID", as_index=False)
        .first()
    )
    x_tr = preprocessor.transform_cox_covariates(tr_base)
    keep_cols = [c for c in x_tr.columns if float(x_tr[c].std()) > 1e-6]
    x_tr = x_tr[keep_cols].copy()
    x_tr["duration"] = pd.to_numeric(tr_base["patient_time_months"], errors="coerce").clip(lower=1e-4)
    x_tr["event"] = pd.to_numeric(tr_base["patient_event_ad"], errors="coerce").astype(int)

    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(x_tr, duration_col="duration", event_col="event")

    te_base = (
        test_df.sort_values(["RID", "event_order"])
        .groupby("RID", as_index=False)
        .first()
    )
    x_te = preprocessor.transform_cox_covariates(te_base)[keep_cols]
    log_hz = cph.predict_log_partial_hazard(x_te).to_numpy(dtype=np.float64)
    risk_by_rid = dict(zip(te_base["RID"].astype(int), log_hz))

    risk_mat = np.zeros_like(test_batch.t_start, dtype=np.float64)
    for b_idx, rid in enumerate(test_batch.rids):
        risk_mat[b_idx, :] = risk_by_rid.get(rid, 0.0)
    return risk_mat


def _fit_predict_time_varying_cox(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_batch: PaddedSequenceBatch,
    preprocessor: FoldClinicalPreprocessor,
    penalizer: float = 0.1,
) -> np.ndarray:
    """Fit counting-process Time-Varying CoxPH with last-observation-carried-forward clinical scores."""

    def _prepare_locf(df_in: pd.DataFrame) -> pd.DataFrame:
        df_s = df_in.sort_values(["RID", "event_order"]).copy()
        for col in ("MMSCORE", "TOTAL13", "TOTSCORE", "CDRSB", "CDGLOBAL", "FAQTOTAL"):
            df_s[col] = df_s.groupby("RID")[col].ffill()
        return df_s

    tr_locf = _prepare_locf(train_df)
    x_tr = preprocessor.transform_cox_covariates(tr_locf)
    keep_cols = [c for c in x_tr.columns if float(x_tr[c].std()) > 1e-6]
    x_tr = x_tr[keep_cols].copy()
    x_tr["RID"] = tr_locf["RID"].astype(int).to_numpy()
    ts = pd.to_numeric(tr_locf["t_start"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    te = pd.to_numeric(tr_locf["t_stop"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    ev = pd.to_numeric(tr_locf["event_interval"], errors="coerce").fillna(0).to_numpy(dtype=int)
    te = np.where((ev == 1) & (te <= ts), ts + 1e-4, te)
    keep = te > ts
    x_tr["start"] = ts
    x_tr["stop"] = te
    x_tr["event"] = ev
    x_tr = x_tr.loc[keep].reset_index(drop=True)

    ctv = CoxTimeVaryingFitter(penalizer=penalizer)
    ctv.fit(x_tr, id_col="RID", start_col="start", stop_col="stop", event_col="event")

    te_locf = _prepare_locf(test_df)
    x_te = preprocessor.transform_cox_covariates(te_locf)[keep_cols]
    log_hz = ctv.predict_log_partial_hazard(x_te).to_numpy(dtype=np.float64)
    te_locf = te_locf.reset_index(drop=True)

    risk_mat = np.zeros_like(test_batch.t_start, dtype=np.float64)
    rid_to_row = {rid: idx for idx, rid in enumerate(test_batch.rids)}
    for rid, grp in te_locf.groupby("RID", sort=True):
        b_idx = rid_to_row[int(rid)]
        idxs = grp.index.to_numpy()
        risk_mat[b_idx, : len(idxs)] = log_hz[idxs]
    return risk_mat


def _train_and_predict_neural_survival(
    *,
    train_df: pd.DataFrame,
    test_batch: PaddedSequenceBatch,
    preprocessor: FoldClinicalPreprocessor,
    embeddings_lookup: dict[str, np.ndarray] | None,
    use_mri: bool,
    mri_only: bool,
    seed: int,
    epochs: int,
    hidden_dim: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    patience: int,
    device: str,
) -> np.ndarray:
    """Train causal GRU+Attention DeepSurv with inner-val early stopping (zero test peeking)."""
    _set_seed(seed)
    pt_df = (
        train_df.groupby("RID", sort=True)["patient_event_ad"]
        .max()
        .reset_index()
    )
    if len(pt_df) >= 10 and int(pt_df["patient_event_ad"].sum()) >= 2:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        tr_idx, val_idx = next(sss.split(pt_df["RID"], pt_df["patient_event_ad"]))
        inner_tr_rids = set(pt_df.iloc[tr_idx]["RID"].astype(int))
        inner_val_rids = set(pt_df.iloc[val_idx]["RID"].astype(int))
    else:
        inner_tr_rids = set(pt_df["RID"].astype(int))
        inner_val_rids = set(pt_df["RID"].astype(int))

    tr_batch = assemble_padded_sequences(
        train_df[train_df["RID"].isin(inner_tr_rids)],
        preprocessor,
        embeddings_lookup=embeddings_lookup,
        use_mri=use_mri,
    )
    val_batch = assemble_padded_sequences(
        train_df[train_df["RID"].isin(inner_val_rids)],
        preprocessor,
        embeddings_lookup=embeddings_lookup,
        use_mri=use_mri,
    )

    dev = torch.device(device)
    model = LongitudinalMultimodalSurvivalNet(
        clin_dim=tr_batch.clin.shape[2],
        mri_dim=tr_batch.mri.shape[2],
        hidden_dim=hidden_dim,
        use_mri=use_mri,
        dropout=dropout,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def _to_tensors(b: PaddedSequenceBatch):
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

    tr_t = _to_tensors(tr_batch)
    val_t = _to_tensors(val_batch)
    te_t = _to_tensors(test_batch)

    best_val_cidx = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0

    for _ in range(max(1, epochs)):
        model.train()
        optimizer.zero_grad()
        risk_tr = model(tr_t[0], tr_t[1], tr_t[2], tr_t[3], tr_t[4])
        valid_tr = tr_t[4]
        loss = counting_process_cox_loss(
            risk_tr[valid_tr],
            tr_t[5][valid_tr],
            tr_t[6][valid_tr],
            tr_t[7][valid_tr],
        )
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            risk_val = model(val_t[0], val_t[1], val_t[2], val_t[3], val_t[4]).detach().cpu().numpy()
        val_cidx = compute_counting_process_cindex(
            val_batch.t_start[val_batch.valid_mask],
            val_batch.t_stop[val_batch.valid_mask],
            val_batch.event_interval[val_batch.valid_mask],
            risk_val[val_batch.valid_mask],
        )
        if np.isfinite(val_cidx) and val_cidx > best_val_cidx + 1e-4:
            best_val_cidx = val_cidx
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        risk_te = model(te_t[0], te_t[1], te_t[2], te_t[3], te_t[4]).detach().cpu().numpy()
    return risk_te.astype(np.float64)


def _aggregate_fold_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, Any]:
    keys = (
        "td_cindex",
        "landmark_0m_cindex",
        "landmark_0m_auc_24m",
        "landmark_12m_cindex",
        "landmark_12m_auc_36m",
    )
    out: dict[str, Any] = {"per_fold": fold_metrics}
    for k in keys:
        vals = [float(m[k]) for m in fold_metrics if np.isfinite(m[k])]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4) if vals else float("nan")
        out[f"{k}_std"] = round(float(np.std(vals)), 4) if vals else float("nan")
    return out


def run_longitudinal_5fold_benchmark(
    *,
    timeline_csv: Path = DEFAULT_TIMELINE_CSV,
    embeddings_csv: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    mode: str = "clinical_only",
    n_splits: int = 5,
    seed: int = 42,
    epochs: int = 60,
    hidden_dim: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    dropout: float = 0.25,
    patience: int = 12,
    device: str = "auto",
) -> dict[str, Any]:
    if mode not in ("clinical_only", "multimodal", "mri_only"):
        raise ValueError(f"Unsupported mode={mode!r}")

    if mode in ("multimodal", "mri_only") and embeddings_csv is None:
        raise ValueError(f"--embeddings-csv is required for mode={mode!r}.")

    resolved_device = (
        "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    )

    tl_df = pd.read_csv(timeline_csv, low_memory=False)
    tl_df["RID"] = pd.to_numeric(tl_df["RID"], errors="raise").astype(int)

    embeddings_lookup = load_embeddings_table(embeddings_csv) if embeddings_csv is not None else None

    if mode == "mri_only":
        mri_rids = set(tl_df.loc[pd.to_numeric(tl_df["mask_mri"], errors="coerce") == 1, "RID"].astype(int))
        tl_df = tl_df[tl_df["RID"].isin(mri_rids)].copy()

    split_df, split_summary = build_patient_5fold_splits(tl_df, n_splits=n_splits, seed=seed)
    eligible_rids = set(split_df["RID"].astype(int))
    tl_elig = tl_df[tl_df["RID"].isin(eligible_rids)].copy()

    output_dir.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(output_dir / f"patient_{n_splits}fold_split_{mode}.csv", index=False)

    model_fold_results: dict[str, list[dict[str, float]]] = {}
    mri_coverage_matched = 0
    mri_coverage_total = 0

    for fold in range(n_splits):
        test_rids = set(split_df.loc[split_df["fold"] == fold, "RID"].astype(int))
        train_rids = eligible_rids - test_rids
        train_df = tl_elig[tl_elig["RID"].isin(train_rids)].copy()
        test_df = tl_elig[tl_elig["RID"].isin(test_rids)].copy()

        prep = FoldClinicalPreprocessor().fit(train_df)
        use_mri_in_batch = mode in ("multimodal", "mri_only")
        test_batch = assemble_padded_sequences(
            test_df,
            prep,
            embeddings_lookup=embeddings_lookup,
            use_mri=use_mri_in_batch,
        )
        mri_coverage_matched += test_batch.mri_matched_events
        mri_coverage_total += test_batch.mri_total_events

        if mode in ("clinical_only", "multimodal"):
            r_base = _fit_predict_baseline_cox(train_df, test_df, test_batch, prep)
            model_fold_results.setdefault("cox_baseline", []).append(
                _evaluate_interval_predictions(test_batch, r_base)
            )

            r_ctv = _fit_predict_time_varying_cox(train_df, test_df, test_batch, prep)
            model_fold_results.setdefault("cox_time_varying", []).append(
                _evaluate_interval_predictions(test_batch, r_ctv)
            )

            r_gru_clin = _train_and_predict_neural_survival(
                train_df=train_df,
                test_batch=test_batch,
                preprocessor=prep,
                embeddings_lookup=None,
                use_mri=False,
                mri_only=False,
                seed=seed + fold,
                epochs=epochs,
                hidden_dim=hidden_dim,
                lr=lr,
                weight_decay=weight_decay,
                dropout=dropout,
                patience=patience,
                device=resolved_device,
            )
            model_fold_results.setdefault("longitudinal_gru_attention", []).append(
                _evaluate_interval_predictions(test_batch, r_gru_clin)
            )

        if mode == "multimodal":
            r_gru_mm = _train_and_predict_neural_survival(
                train_df=train_df,
                test_batch=test_batch,
                preprocessor=prep,
                embeddings_lookup=embeddings_lookup,
                use_mri=True,
                mri_only=False,
                seed=seed + 100 + fold,
                epochs=epochs,
                hidden_dim=hidden_dim,
                lr=lr,
                weight_decay=weight_decay,
                dropout=dropout,
                patience=patience,
                device=resolved_device,
            )
            model_fold_results.setdefault("longitudinal_gru_attention_multimodal", []).append(
                _evaluate_interval_predictions(test_batch, r_gru_mm)
            )

        if mode == "mri_only":
            r_gru_mri = _train_and_predict_neural_survival(
                train_df=train_df,
                test_batch=test_batch,
                preprocessor=prep,
                embeddings_lookup=embeddings_lookup,
                use_mri=True,
                mri_only=True,
                seed=seed + 200 + fold,
                epochs=epochs,
                hidden_dim=hidden_dim,
                lr=lr,
                weight_decay=weight_decay,
                dropout=dropout,
                patience=patience,
                device=resolved_device,
            )
            model_fold_results.setdefault("longitudinal_gru_attention_mri_only", []).append(
                _evaluate_interval_predictions(test_batch, r_gru_mri)
            )

    summary: dict[str, Any] = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "timeline_file": timeline_csv.name,
        "embeddings_file": embeddings_csv.name if embeddings_csv is not None else None,
        "device": resolved_device,
        "seed": int(seed),
        "epochs": int(epochs),
        "split_summary": split_summary,
        "mri_embedding_coverage": {
            "matched_mri_events_across_test_folds": int(mri_coverage_matched),
            "total_mri_events_across_test_folds": int(mri_coverage_total),
        },
        "models": {
            name: _aggregate_fold_metrics(folds)
            for name, folds in model_fold_results.items()
        },
        "participant_identifiers_included": False,
    }

    summary_path = output_dir / f"benchmark_summary_{mode}.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run 5-fold leak-free Longitudinal Multimodal Time-Dependent Survival benchmark."
    )
    parser.add_argument("--timeline", type=Path, default=DEFAULT_TIMELINE_CSV)
    parser.add_argument("--embeddings-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mode", choices=("clinical_only", "multimodal", "mri_only"), default="clinical_only")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    summary = run_longitudinal_5fold_benchmark(
        timeline_csv=args.timeline,
        embeddings_csv=args.embeddings_csv,
        output_dir=args.output_dir,
        mode=args.mode,
        n_splits=args.n_splits,
        seed=args.seed,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        patience=args.patience,
        device=args.device,
    )
    # Print compact table summary
    compact = {
        k: {mk: mv for mk, mv in v.items() if mk != "per_fold"}
        for k, v in summary["models"].items()
    }
    print(json.dumps({"mode": summary["mode"], "patients": summary["split_summary"]["total_eligible_patients"], "models": compact}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
