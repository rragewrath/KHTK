#!/usr/bin/env python3
"""5-fold Longitudinal Survival Benchmark for SynthSeg 2.0 Anatomical Volumetrics.

Directly compares SynthSeg eTIV-normalized biomarkers + causal longitudinal atrophy
rates (15 biological features) on the EXACT SAME 5-fold patient splits (seed=42) as
Phase 3 MedicalNet experiments across:
  1. MRI-only signal (`N = 686` MRI-present cohort) vs MedicalNet (`0.6094`).
  2. Early Screening regime (`Age + Sex + Edu + MMSE` vs `+ SynthSeg` vs `+ Shuffled Ctrl`).
  3. Full Dynamic Clinical regime (`Full Clinical` vs `+ SynthSeg` vs `+ Shuffled Ctrl`)
     for both Time-Varying Cox and Causal Residual-Gated GRU+Attention.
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
from lifelines import CoxTimeVaryingFitter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.longitudinal_survival.dataset import (
    FoldClinicalPreprocessor,
    PaddedSequenceBatch,
    assemble_padded_sequences,
    canonical_image_id,
)
from scripts.longitudinal_survival.run_phase3_ablation import (
    _aggregate_metrics,
    _compute_all_paired_bootstraps,
    _evaluate_predictions,
    _fit_predict_baseline_cox,
    _train_predict_residual_gated,
)
from scripts.longitudinal_survival.splits import build_patient_5fold_splits
from scripts.longitudinal_survival.synthseg_features import (
    SYNTHSEG_ALL_FEATURE_COLS,
    FoldSynthSegPreprocessor,
    attach_causal_synthseg_features,
    load_synthseg_biomarker_table,
)

DEFAULT_TIMELINE = (
    REPO_ROOT / "data" / "manifests" / "master" / "unified_mci_multimodal_timeline_after_308.csv"
)
DEFAULT_SYNTHSEG_CSV = (
    REPO_ROOT / "results" / "embeddings" / "batch_full_cohort_v1" / "synthseg_volumes_full_cohort.csv"
)
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "longitudinal_survival"

BASIC_CLIN_COLS = ("age_at_mci_baseline", "sex", "education_years", "MMSCORE")


def _shuffle_bio_map(bio_map: dict[str, dict[str, float]], seed: int) -> dict[str, dict[str, float]]:
    keys = sorted(bio_map.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(keys))
    return {keys[i]: dict(bio_map[keys[perm[i]]]) for i in range(len(keys))}


def _fit_predict_tv_cox_df(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_batch: PaddedSequenceBatch,
    clin_prep: FoldClinicalPreprocessor,
    ss_prep: FoldSynthSegPreprocessor | None,
    *,
    clin_cols_subset: tuple[str, ...] | None = None,
    include_clinical: bool = True,
    include_synthseg: bool = False,
    penalizer: float = 0.25,
) -> np.ndarray:
    def _prep_x(df_in: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        df_s = df_in.sort_values(["RID", "event_order"]).reset_index(drop=True).copy()
        parts = []
        if include_clinical:
            for col in ("MMSCORE", "TOTAL13", "TOTSCORE", "CDRSB", "CDGLOBAL", "FAQTOTAL"):
                df_s[col] = df_s.groupby("RID")[col].ffill()
            xc = clin_prep.transform_cox_covariates(df_s)
            if clin_cols_subset is not None:
                xc = xc[[c for c in clin_cols_subset if c in xc.columns]]
            parts.append(xc)
        if include_synthseg and ss_prep is not None:
            parts.append(ss_prep.transform_dataframe(df_s))
        return df_s, pd.concat(parts, axis=1)

    tr_s, x_tr = _prep_x(train_df)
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

    te_s, x_te = _prep_x(test_df)
    log_hz = ctv.predict_log_partial_hazard(x_te[keep_cols]).to_numpy(dtype=np.float64)

    risk_mat = np.zeros_like(test_batch.t_start, dtype=np.float64)
    rid_to_row = {rid: idx for idx, rid in enumerate(test_batch.rids)}
    for rid, grp in te_s.groupby("RID", sort=True):
        b_idx = rid_to_row[int(rid)]
        idxs = grp.index.to_numpy()
        risk_mat[b_idx, : len(idxs)] = log_hz[idxs]
    return risk_mat


def _build_synthseg_vector_lookup(
    enriched_df: pd.DataFrame,
    ss_prep: FoldSynthSegPreprocessor,
) -> dict[str, np.ndarray]:
    """Build per-image_id standardized 15-d SynthSeg feature vectors for neural sequence models."""
    scaled = ss_prep.transform_dataframe(enriched_df).to_numpy(dtype=np.float32)
    lookup: dict[str, np.ndarray] = {}
    for i, (mm, raw_id) in enumerate(zip(enriched_df["mask_mri"], enriched_df["mri_image_id"])):
        if int(mm) == 1:
            cid = canonical_image_id(raw_id)
            if cid:
                lookup[cid] = scaled[i]
    return lookup


def _run_cohort_synthseg(
    *,
    cohort_name: str,
    tl_df: pd.DataFrame,
    bio_map: dict[str, dict[str, float]],
    seed: int,
    epochs: int,
    n_boot: int,
    device: str,
    include_mri_only: bool,
) -> dict[str, Any]:
    split_df, split_summary = build_patient_5fold_splits(tl_df, n_splits=5, seed=seed)
    elig_rids = set(split_df["RID"].astype(int))
    tl_elig = tl_df[tl_df["RID"].isin(elig_rids)].copy()

    bio_shuf = _shuffle_bio_map(bio_map, seed=seed + 777)
    enr_real = attach_causal_synthseg_features(tl_elig, bio_map)
    enr_shuf = attach_causal_synthseg_features(tl_elig, bio_shuf)

    model_folds: dict[str, list[dict[str, float]]] = {}
    oof_patients: list[dict[str, np.ndarray]] = []
    ss_dim = len(SYNTHSEG_ALL_FEATURE_COLS)

    for fold in range(5):
        print(f"  [{cohort_name}] fold {fold + 1}/5...", flush=True)
        test_rids = set(split_df.loc[split_df["fold"] == fold, "RID"].astype(int))
        train_rids = elig_rids - test_rids

        tr_real = enr_real[enr_real["RID"].isin(train_rids)].copy()
        te_real = enr_real[enr_real["RID"].isin(test_rids)].copy()
        tr_shuf = enr_shuf[enr_shuf["RID"].isin(train_rids)].copy()
        te_shuf = enr_shuf[enr_shuf["RID"].isin(test_rids)].copy()

        clin_prep = FoldClinicalPreprocessor(include_mri_time_delta=False).fit(tr_real)
        ss_prep_real = FoldSynthSegPreprocessor().fit(tr_real)
        ss_prep_shuf = FoldSynthSegPreprocessor().fit(tr_shuf)

        vec_map_real = _build_synthseg_vector_lookup(enr_real, ss_prep_real)
        vec_map_shuf = _build_synthseg_vector_lookup(enr_shuf, ss_prep_shuf)

        batch_clin = assemble_padded_sequences(te_real, clin_prep, embeddings_lookup=None, mri_dim=1, use_mri=False)
        batch_real = assemble_padded_sequences(te_real, clin_prep, embeddings_lookup=vec_map_real, mri_dim=ss_dim, use_mri=True)
        batch_shuf = assemble_padded_sequences(te_shuf, clin_prep, embeddings_lookup=vec_map_shuf, mri_dim=ss_dim, use_mri=True)

        preds: dict[str, np.ndarray] = {}
        # 1. Basic screening clinical vs Basic + SynthSeg vs Shuffled Ctrl
        preds["cox_tv_basic_clin"] = _fit_predict_tv_cox_df(
            tr_real, te_real, batch_clin, clin_prep, None,
            clin_cols_subset=BASIC_CLIN_COLS, include_clinical=True, include_synthseg=False, penalizer=0.1,
        )
        preds["cox_tv_basic_clin_plus_synthseg"] = _fit_predict_tv_cox_df(
            tr_real, te_real, batch_clin, clin_prep, ss_prep_real,
            clin_cols_subset=BASIC_CLIN_COLS, include_clinical=True, include_synthseg=True, penalizer=0.25,
        )
        preds["cox_tv_basic_clin_plus_synthseg_shuffled_ctrl"] = _fit_predict_tv_cox_df(
            tr_shuf, te_shuf, batch_clin, clin_prep, ss_prep_shuf,
            clin_cols_subset=BASIC_CLIN_COLS, include_clinical=True, include_synthseg=True, penalizer=0.25,
        )

        # 2. Full dynamic clinical vs Full + SynthSeg vs Shuffled Ctrl (Cox & Neural)
        preds["cox_baseline_clin"] = _fit_predict_baseline_cox(tr_real, te_real, batch_clin, clin_prep)
        preds["cox_tv_clin"] = _fit_predict_tv_cox_df(
            tr_real, te_real, batch_clin, clin_prep, None,
            include_clinical=True, include_synthseg=False, penalizer=0.1,
        )
        preds["cox_tv_clin_plus_synthseg"] = _fit_predict_tv_cox_df(
            tr_real, te_real, batch_clin, clin_prep, ss_prep_real,
            include_clinical=True, include_synthseg=True, penalizer=0.25,
        )
        preds["cox_tv_clin_plus_synthseg_shuffled_ctrl"] = _fit_predict_tv_cox_df(
            tr_shuf, te_shuf, batch_clin, clin_prep, ss_prep_shuf,
            include_clinical=True, include_synthseg=True, penalizer=0.25,
        )

        preds["gru_attn_clin"], _ = _train_predict_residual_gated(
            train_df=tr_real, test_batch=batch_clin, clin_prep=clin_prep,
            mri_proj_map=None, mri_dim=1, use_mri=False, mri_only=False,
            seed=seed + fold, epochs=epochs, device=device,
        )
        preds["gru_attn_res_gated_synthseg"], _ = _train_predict_residual_gated(
            train_df=tr_real, test_batch=batch_real, clin_prep=clin_prep,
            mri_proj_map=vec_map_real, mri_dim=ss_dim, use_mri=True, mri_only=False,
            seed=seed + 100 + fold, epochs=epochs, device=device,
        )
        preds["gru_attn_res_gated_synthseg_shuffled_ctrl"], _ = _train_predict_residual_gated(
            train_df=tr_shuf, test_batch=batch_shuf, clin_prep=clin_prep,
            mri_proj_map=vec_map_shuf, mri_dim=ss_dim, use_mri=True, mri_only=False,
            seed=seed + 100 + fold, epochs=epochs, device=device,
        )

        if include_mri_only:
            preds["cox_tv_mri_only_synthseg"] = _fit_predict_tv_cox_df(
                tr_real, te_real, batch_clin, clin_prep, ss_prep_real,
                include_clinical=False, include_synthseg=True, penalizer=0.25,
            )
            preds["gru_attn_mri_only_synthseg"], _ = _train_predict_residual_gated(
                train_df=tr_real, test_batch=batch_real, clin_prep=clin_prep,
                mri_proj_map=vec_map_real, mri_dim=ss_dim, use_mri=True, mri_only=True,
                seed=seed + 200 + fold, epochs=epochs, device=device,
            )

        for name, rmat in preds.items():
            model_folds.setdefault(name, []).append(_evaluate_predictions(batch_clin, rmat))

        for i in range(len(batch_clin.rids)):
            v = batch_clin.valid_mask[i]
            rec = {
                "t_start": batch_clin.t_start[i, v],
                "t_stop": batch_clin.t_stop[i, v],
                "event": batch_clin.event_interval[i, v],
            }
            for name, rmat in preds.items():
                rec[name] = rmat[i, v]
            oof_patients.append(rec)

    print(f"  [{cohort_name}] running {n_boot} vectorized paired bootstraps...", flush=True)
    comparisons = _compute_all_paired_bootstraps(
        oof_patients,
        {
            "basic_clin_plus_synthseg_vs_basic_clin": ("cox_tv_basic_clin_plus_synthseg", "cox_tv_basic_clin"),
            "basic_clin_plus_synthseg_vs_shuffled": ("cox_tv_basic_clin_plus_synthseg", "cox_tv_basic_clin_plus_synthseg_shuffled_ctrl"),
            "full_cox_plus_synthseg_vs_full_cox": ("cox_tv_clin_plus_synthseg", "cox_tv_clin"),
            "full_cox_plus_synthseg_vs_shuffled": ("cox_tv_clin_plus_synthseg", "cox_tv_clin_plus_synthseg_shuffled_ctrl"),
            "gru_res_gated_synthseg_vs_gru_clin": ("gru_attn_res_gated_synthseg", "gru_attn_clin"),
            "gru_res_gated_synthseg_vs_shuffled": ("gru_attn_res_gated_synthseg", "gru_attn_res_gated_synthseg_shuffled_ctrl"),
        },
        n_boot=n_boot,
        seed=seed,
    )
    return {
        "cohort_name": cohort_name,
        "split_summary": split_summary,
        "models": {name: _aggregate_metrics(folds) for name, folds in model_folds.items()},
        "paired_bootstrap_comparisons": comparisons,
    }


def run_synthseg_suite(
    *,
    timeline_csv: Path = DEFAULT_TIMELINE,
    synthseg_csv: Path = DEFAULT_SYNTHSEG_CSV,
    output_dir: Path = DEFAULT_OUT_DIR,
    epochs: int = 80,
    n_boot: int = 500,
    seed: int = 42,
    device: str = "auto",
) -> dict[str, Any]:
    dev = "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    tl = pd.read_csv(timeline_csv, low_memory=False)
    tl["RID"] = pd.to_numeric(tl["RID"], errors="raise").astype(int)
    bio_map = load_synthseg_biomarker_table(synthseg_csv)

    mri_rids = set(tl.loc[pd.to_numeric(tl["mask_mri"], errors="coerce") == 1, "RID"].astype(int))
    tl_mri = tl[tl["RID"].isin(mri_rids)].copy()

    rep_full = _run_cohort_synthseg(
        cohort_name="full_mci",
        tl_df=tl,
        bio_map=bio_map,
        seed=seed,
        epochs=epochs,
        n_boot=n_boot,
        device=dev,
        include_mri_only=False,
    )
    rep_mri = _run_cohort_synthseg(
        cohort_name="mri_present",
        tl_df=tl_mri,
        bio_map=bio_map,
        seed=seed,
        epochs=epochs,
        n_boot=n_boot,
        device=dev,
        include_mri_only=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "device": dev,
        "seed": seed,
        "n_boot": n_boot,
        "synthseg_scans_loaded": len(bio_map),
        "feature_names": list(SYNTHSEG_ALL_FEATURE_COLS),
        "participant_identifiers_included": False,
        "cohorts": {
            "full_mci": rep_full,
            "mri_present": rep_mri,
        },
    }
    (output_dir / "synthseg_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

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
    tbl = pd.DataFrame(rows)
    tbl.to_csv(output_dir / "synthseg_benchmark_table.csv", index=False)
    print("\n=== SYNTHSEG VOLUMETRICS 5-FOLD BENCHMARK ===")
    print(tbl.to_string(index=False))
    print("\n=== PAIRED BOOTSTRAP (MRI-PRESENT) ===")
    print(json.dumps(rep_mri["paired_bootstrap_comparisons"], indent=2))
    print("\n=== PAIRED BOOTSTRAP (FULL COHORT) ===")
    print(json.dumps(rep_full["paired_bootstrap_comparisons"], indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SynthSeg 2.0 volumetric longitudinal survival benchmark.")
    parser.add_argument("--timeline", type=Path, default=DEFAULT_TIMELINE)
    parser.add_argument("--synthseg-csv", type=Path, default=DEFAULT_SYNTHSEG_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    run_synthseg_suite(
        timeline_csv=args.timeline,
        synthseg_csv=args.synthseg_csv,
        output_dir=args.output_dir,
        epochs=args.epochs,
        n_boot=args.n_boot,
        seed=args.seed,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
