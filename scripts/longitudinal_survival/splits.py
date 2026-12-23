"""Deterministic patient-level 5-fold stratified splitting for longitudinal MCI survival."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def build_patient_5fold_splits(
    timeline_df: pd.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = 42,
    require_positive_followup: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Build deterministic patient-level stratified K-fold splits with zero RID overlap.

    Stratifies jointly on ``(patient_event_ad, has_longitudinal_mri_ge2)`` so every fold
    balances both AD conversion rate and longitudinal MRI density.
    """
    required = {"RID", "patient_event_ad", "patient_time_months", "mask_mri"}
    missing = required - set(timeline_df.columns)
    if missing:
        raise ValueError(f"Timeline DataFrame missing required columns: {sorted(missing)}")

    df = timeline_df.copy()
    df["RID"] = pd.to_numeric(df["RID"], errors="raise").astype(int)
    df["patient_event_ad"] = pd.to_numeric(df["patient_event_ad"], errors="raise").astype(int)
    df["patient_time_months"] = pd.to_numeric(df["patient_time_months"], errors="raise").astype(float)
    df["mask_mri"] = pd.to_numeric(df["mask_mri"], errors="raise").astype(int)

    pt = (
        df.groupby("RID", sort=True)
        .agg(
            patient_event_ad=("patient_event_ad", "max"),
            patient_time_months=("patient_time_months", "max"),
            mri_event_count=("mask_mri", "sum"),
            total_events=("mask_mri", "size"),
        )
        .reset_index()
    )

    excluded_zero_followup = int((pt["patient_time_months"] <= 0.0).sum())
    if require_positive_followup:
        pt = pt[pt["patient_time_months"] > 0.0].reset_index(drop=True)

    if len(pt) < n_splits:
        raise ValueError(f"Not enough eligible patients ({len(pt)}) for {n_splits}-fold CV.")

    has_long_mri = (pt["mri_event_count"] >= 2).astype(int)
    joint_stratum = pt["patient_event_ad"] * 2 + has_long_mri

    # Fall back to event-only stratification if any joint stratum has fewer than n_splits patients
    if int(joint_stratum.value_counts().min()) >= n_splits:
        strat_col = joint_stratum
        strat_mode = "event_x_longitudinal_mri_ge2"
    else:
        strat_col = pt["patient_event_ad"]
        strat_mode = "event_only_fallback"

    pt["stratum"] = strat_col.astype(int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.full(len(pt), -1, dtype=int)
    for fold_idx, (_, test_idx) in enumerate(skf.split(pt["RID"], pt["stratum"])):
        folds[test_idx] = fold_idx

    pt["fold"] = folds
    split_df = pt[["RID", "fold", "patient_event_ad", "mri_event_count", "total_events", "stratum"]].copy()

    fold_summaries = []
    for f in range(n_splits):
        sub = split_df[split_df["fold"] == f]
        fold_summaries.append(
            {
                "fold": int(f),
                "n_patients": int(len(sub)),
                "n_ad_events": int(sub["patient_event_ad"].sum()),
                "ad_event_rate": round(float(sub["patient_event_ad"].mean()), 4),
                "n_with_mri": int((sub["mri_event_count"] >= 1).sum()),
                "n_longitudinal_mri_ge2": int((sub["mri_event_count"] >= 2).sum()),
            }
        )

    summary = {
        "n_splits": int(n_splits),
        "seed": int(seed),
        "require_positive_followup": bool(require_positive_followup),
        "stratification_mode": strat_mode,
        "total_eligible_patients": int(len(split_df)),
        "excluded_zero_followup_patients": excluded_zero_followup,
        "total_ad_events": int(split_df["patient_event_ad"].sum()),
        "total_longitudinal_mri_ge2_patients": int((split_df["mri_event_count"] >= 2).sum()),
        "participant_identifiers_included": False,
        "folds": fold_summaries,
    }
    return split_df, summary
