"""Build a unified, co-filtered Longitudinal Clinical + MRI timeline on [first_MCI, first_AD).

Co-filters BOTH clinical visits (DXSUM/MMSE/ADAS/CDR/FAQ) AND downloaded MRI scans
on each subject's exact chronological timeline:
  1. Exclude all clinical visits and MRI scans to the LEFT of first MCI
     (retaining ADNI protocol screening MRIs <=90d before baseline ONLY when
     the subject's first ever DXSUM diagnosis is MCI).
  2. Exclude all clinical visits and MRI scans AT OR TO THE RIGHT of first
     Dementia/AD (`>= first_dementia_date`), AND exclude any MRI whose nearest
     paired DXSUM clinical visit is already Dementia (eliminating conversion-visit
     target leakage).
  3. Merge MRI scans within +-30 days of a clean clinical visit into unified
     CLIN_AND_MRI events (1-to-1 per distinct MRI date, causal timestamp =
     max(clin_dt, mri_dt) -> zero look-ahead). Never merge MRIs taken on
     different calendar dates; only exact same-day (0-day) scanner repeats
     (e.g., MPRAGE + MPRAGE_ND) share one date slot.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_CLIN = REPO_ROOT / "data" / "raw" / "clinical"
MASTER_DIR = REPO_ROOT / "data" / "manifests" / "master"

ADNI_SCREENING_ALLOWANCE_DAYS = 90
CLIN_TEST_MATCH_DAYS = 30
MRI_TO_CLIN_MERGE_DAYS = 30
DAYS_PER_MONTH = 30.4375


def _load_score_table(filename: str, value_cols: list[str]) -> pd.DataFrame:
    df = pd.read_csv(RAW_CLIN / filename, low_memory=False)
    df["RID_num"] = pd.to_numeric(df["RID"], errors="coerce")
    dcol = "VISDATE" if "VISDATE" in df.columns else "EXAMDATE"
    df["dt"] = pd.to_datetime(df[dcol], errors="coerce")
    df["viscode2"] = df.get("VISCODE2", pd.Series("", index=df.index)).astype(str).str.strip().str.lower()
    for c in value_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            # ADNI negative sentinel values (-1, -4) mean missing
            df.loc[df[c] < 0, c] = np.nan
    keep = ["RID_num", "dt", "viscode2"] + [c for c in value_cols if c in df.columns]
    df = df[keep].dropna(subset=["RID_num"]).copy()
    return df


def _attach_scores(
    visits: pd.DataFrame,
    score_df: pd.DataFrame,
    value_cols: list[str],
    first_dem_map: dict[float, pd.Timestamp],
) -> pd.DataFrame:
    """Attach clinical scores to DXSUM visits by (RID, VISCODE2) first, then nearest date <=30d strictly < first_dem."""
    by_rid_vc: dict[tuple[float, str], dict[str, float]] = {}
    by_rid_rows: dict[float, list[tuple[pd.Timestamp, dict[str, float]]]] = {}

    for row in score_df.itertuples(index=False):
        rid = row.RID_num
        dt = row.dt
        fd = first_dem_map.get(rid)
        if pd.notna(fd) and pd.notna(dt) and dt >= fd:
            continue  # Never pull scores from on/after Dementia diagnosis!
        vals = {c: getattr(row, c) for c in value_cols if hasattr(row, c)}
        if all(pd.isna(v) for v in vals.values()):
            continue
        vc = row.viscode2
        if vc and vc != "nan":
            by_rid_vc.setdefault((rid, vc), vals)
        if pd.notna(dt):
            by_rid_rows.setdefault(rid, []).append((dt, vals))

    out_cols = {c: [] for c in value_cols}
    for row in visits.itertuples(index=False):
        rid = row.RID_num
        dt = row.dt
        vc = row.viscode2
        matched = by_rid_vc.get((rid, vc))
        if matched is None and pd.notna(dt):
            candidates = by_rid_rows.get(rid, [])
            best = None
            best_gap = CLIN_TEST_MATCH_DAYS + 1
            for cdt, cvals in candidates:
                gap = abs((dt - cdt).days)
                if gap <= CLIN_TEST_MATCH_DAYS and gap < best_gap:
                    best_gap = gap
                    best = cvals
            matched = best
        for c in value_cols:
            out_cols[c].append(matched[c] if (matched is not None and c in matched) else np.nan)

    for c in value_cols:
        visits[c] = out_cols[c]
    return visits


def build_unified_timeline(cohort: str = "downloaded") -> dict:
    if cohort not in ("downloaded", "after_308"):
        raise ValueError(f"Unsupported cohort={cohort!r}; expected 'downloaded' or 'after_308'.")

    dx = pd.read_csv(RAW_CLIN / "DXSUM_29Nov2026.csv", low_memory=False)
    dx["RID_num"] = pd.to_numeric(dx["RID"], errors="coerce")
    dx["dt"] = pd.to_datetime(dx["EXAMDATE"], errors="coerce")
    dx["viscode2"] = dx.get("VISCODE2", pd.Series("", index=dx.index)).astype(str).str.strip().str.lower()
    dx = dx.dropna(subset=["RID_num", "dt", "DIAGNOSIS"]).sort_values(["RID_num", "dt"])

    first_any_dx = dx.groupby("RID_num")["DIAGNOSIS"].first()
    first_mci_dt = dx[dx["DIAGNOSIS"] == 2].groupby("RID_num")["dt"].min()
    first_dem_row = dx[dx["DIAGNOSIS"] == 3].groupby("RID_num").first()
    first_dem_dt = first_dem_row["dt"]
    first_dem_due = first_dem_row["DXDDUE"]
    last_dx_dt = dx.groupby("RID_num")["dt"].max()

    # Static demographics (PTDEMOG)
    demog = pd.read_csv(RAW_CLIN / "PTDEMOG_29Nov2026.csv", low_memory=False)
    demog["RID_num"] = pd.to_numeric(demog["RID"], errors="coerce")
    for c in ("PTGENDER", "PTDOBYY", "PTEDUCAT"):
        demog[c] = pd.to_numeric(demog[c], errors="coerce")
        demog.loc[demog[c] < 0, c] = np.nan
    demog_first = demog.dropna(subset=["RID_num"]).groupby("RID_num")[["PTGENDER", "PTDOBYY", "PTEDUCAT"]].first()

    # Load master manifests
    pat_df = pd.read_csv(MASTER_DIR / "master_patient_cohort_manifest.csv", dtype=str, encoding="utf-8-sig")
    surv_rids = set(
        pd.to_numeric(
            pat_df.loc[pat_df["in_mci_survival_cohort"].str.lower() == "true", "RID"],
            errors="coerce",
        ).dropna()
    )

    mri_master = pd.read_csv(MASTER_DIR / "master_mri_longitudinal_manifest.csv", dtype=str, encoding="utf-8-sig")
    mri_master["RID_num"] = pd.to_numeric(mri_master["RID"], errors="coerce")
    mri_master["img_dt"] = pd.to_datetime(mri_master["image_date"], errors="coerce")
    mri_master["nid"] = mri_master["image_id"].str.strip().str.lstrip("I")

    mri_flag_col = "is_downloaded" if cohort == "downloaded" else "is_available_after_308"
    dl_mri = mri_master[mri_master[mri_flag_col].str.lower() == "true"].copy()
    if cohort == "after_308":
        missing_folder = dl_mri["local_dataset_folder"].isna() | (dl_mri["local_dataset_folder"].astype(str).str.strip() == "")
        dl_mri.loc[missing_folder, "local_dataset_folder"] = "ADNI3_PRIORITY_308"
    dl_mci_rids = set(dl_mri["RID_num"].dropna()) & set(first_mci_dt.index)
    target_rids = (surv_rids | dl_mci_rids) & set(first_mci_dt.index)

    # 1) Filter clinical DXSUM visits strictly to [first_MCI, first_AD/Dementia)
    dx_sub = dx[dx["RID_num"].isin(target_rids)].copy()
    dx_sub["first_mci_dt"] = dx_sub["RID_num"].map(first_mci_dt)
    dx_sub["first_dem_dt"] = dx_sub["RID_num"].map(first_dem_dt)
    dx_clean = dx_sub[
        (dx_sub["dt"] >= dx_sub["first_mci_dt"])
        & (dx_sub["first_dem_dt"].isna() | (dx_sub["dt"] < dx_sub["first_dem_dt"]))
    ].copy()
    # Deduplicate same-day DXSUM entries per subject
    dx_clean = dx_clean.drop_duplicates(subset=["RID_num", "dt"], keep="first").reset_index(drop=True)

    first_dem_map = first_dem_dt.to_dict()
    dx_clean = _attach_scores(dx_clean, _load_score_table("MMSE_29Nov2026.csv", ["MMSCORE"]), ["MMSCORE"], first_dem_map)
    dx_clean = _attach_scores(dx_clean, _load_score_table("ADAS_29Nov2026.csv", ["TOTAL13", "TOTSCORE"]), ["TOTAL13", "TOTSCORE"], first_dem_map)
    dx_clean = _attach_scores(dx_clean, _load_score_table("CDR_29Nov2026.csv", ["CDRSB", "CDGLOBAL"]), ["CDRSB", "CDGLOBAL"], first_dem_map)
    dx_clean = _attach_scores(dx_clean, _load_score_table("FAQ_29Nov2026.csv", ["FAQTOTAL"]), ["FAQTOTAL"], first_dem_map)

    score_cols = ["MMSCORE", "TOTAL13", "TOTSCORE", "CDRSB", "CDGLOBAL", "FAQTOTAL"]
    dx_clean_nonempty = dx_clean[dx_clean[score_cols].notna().any(axis=1)].copy()
    dropped_empty_clin = len(dx_clean) - len(dx_clean_nonempty)

    # 2) Co-filter downloaded MRIs with DXSUM timeline
    dx_by_rid = {r: g[["dt", "DIAGNOSIS"]].values for r, g in dx_sub.groupby("RID_num")}
    dx_code_map = {1.0: "CN", 2.0: "MCI", 3.0: "Dementia"}

    mri_sub = dl_mri[dl_mri["RID_num"].isin(target_rids)].copy()
    mri_sub["first_any_dx"] = mri_sub["RID_num"].map(first_any_dx)
    mri_sub["first_mci_dt"] = mri_sub["RID_num"].map(first_mci_dt)
    mri_sub["first_dem_dt"] = mri_sub["RID_num"].map(first_dem_dt)

    nearest_dx_list = []
    for rid_val, idt in zip(mri_sub["RID_num"], mri_sub["img_dt"]):
        arr = dx_by_rid.get(rid_val)
        if arr is None or pd.isna(idt):
            nearest_dx_list.append("UNKNOWN")
            continue
        best_i = min(range(len(arr)), key=lambda i: abs((idt - arr[i][0]).days))
        nearest_dx_list.append(dx_code_map.get(float(arr[best_i][1]), "OTHER"))
    mri_sub["mri_nearest_dx"] = nearest_dx_list

    days_m = (mri_sub["img_dt"] - mri_sub["first_mci_dt"]).dt.days
    prior_non_mci = mri_sub["first_any_dx"] != 2
    pre_ok = ((~prior_non_mci) & (days_m >= -ADNI_SCREENING_ALLOWANCE_DAYS)) | (prior_non_mci & (days_m >= 0))
    before_dem = mri_sub["first_dem_dt"].isna() | (mri_sub["img_dt"] < mri_sub["first_dem_dt"])
    not_dem_visit = mri_sub["mri_nearest_dx"] != "Dementia"

    mri_clean = mri_sub[pre_ok & before_dem & not_dem_visit].copy()
    mri_dropped_pre = int((~pre_ok).sum())
    mri_dropped_at_or_post_dem = int((pre_ok & (~before_dem)).sum())
    mri_dropped_paired_dem_visit = int((pre_ok & before_dem & (~not_dem_visit)).sum())

    # 3) Merge clinical visits & clean MRIs per subject on one timeline
    clin_by_rid = {r: g.sort_values("dt").reset_index(drop=True) for r, g in dx_clean_nonempty.groupby("RID_num")}
    mri_by_rid = {r: g.sort_values(["img_dt", "nid"]).reset_index(drop=True) for r, g in mri_clean.groupby("RID_num")}

    timeline_rows: list[dict] = []
    for rid in sorted(target_rids):
        fm = first_mci_dt.loc[rid]
        fd = first_dem_dt.get(rid, pd.NaT)
        ld = last_dx_dt.loc[rid]
        if pd.notna(fd):
            stop_dt = fd
            pt_event_ad = 1 if (pd.notna(first_dem_due.get(rid)) and float(first_dem_due.get(rid)) == 1.0) else 0
            censor_reason = "AD_CONVERSION" if pt_event_ad == 1 else "NON_AD_DEMENTIA_COMPETING_CENSOR"
        else:
            stop_dt = ld
            pt_event_ad = 0
            censor_reason = "RIGHT_CENSORED"

        pt_time_months = max(0.0, (stop_dt - fm).days / DAYS_PER_MONTH)
        in_surv = rid in surv_rids

        # Static demographics
        if rid in demog_first.index:
            sex = demog_first.loc[rid, "PTGENDER"]
            dobyy = demog_first.loc[rid, "PTDOBYY"]
            educ = demog_first.loc[rid, "PTEDUCAT"]
            age_bl = float(fm.year - dobyy) if pd.notna(dobyy) else np.nan
        else:
            sex, educ, age_bl = np.nan, np.nan, np.nan

        c_df = clin_by_rid.get(rid)
        m_df = mri_by_rid.get(rid)

        events: list[dict] = []
        if c_df is not None:
            for c_row in c_df.itertuples(index=False):
                events.append(
                    {
                        "clin_dt": c_row.dt,
                        "event_dt": c_row.dt,
                        "months_from_first_mci": max(0.0, (c_row.dt - fm).days / DAYS_PER_MONTH),
                        "mask_clin": 1,
                        "mask_mri": 0,
                        "dxsum_diagnosis": dx_code_map.get(float(c_row.DIAGNOSIS), "OTHER"),
                        "MMSCORE": c_row.MMSCORE,
                        "TOTAL13": c_row.TOTAL13,
                        "TOTSCORE": c_row.TOTSCORE,
                        "CDRSB": c_row.CDRSB,
                        "CDGLOBAL": c_row.CDGLOBAL,
                        "FAQTOTAL": c_row.FAQTOTAL,
                        "matched_mris": [],
                    }
                )

        # Group ONLY exact same-day (0-day) scanner repeats (e.g., MPRAGE + MPRAGE_ND on same date).
        # Never merge 2 MRIs taken on different calendar dates!
        mri_sessions: list[dict] = []
        if m_df is not None:
            for img_dt, grp in m_df.groupby("img_dt", sort=True):
                scans = [
                    {
                        "nid": str(r.nid),
                        "folder": str(r.local_dataset_folder),
                        "img_dt": r.img_dt,
                        "nearest_dx": str(r.mri_nearest_dx),
                    }
                    for r in grp.itertuples(index=False)
                ]
                mri_sessions.append({"img_dt": img_dt, "scans": scans})

        # 1-to-1 greedy matching by closest gap (<= 30 days) between distinct MRI dates and clinical visits
        pair_candidates: list[tuple[int, int, int]] = []
        for s_idx, sess in enumerate(mri_sessions):
            for e_idx, ev in enumerate(events):
                gap = abs((sess["img_dt"] - ev["clin_dt"]).days)
                if gap <= MRI_TO_CLIN_MERGE_DAYS:
                    pair_candidates.append((gap, s_idx, e_idx))
        pair_candidates.sort(key=lambda x: (x[0], x[1], x[2]))

        used_sessions: set[int] = set()
        used_events: set[int] = set()
        for gap, s_idx, e_idx in pair_candidates:
            if s_idx in used_sessions or e_idx in used_events:
                continue
            used_sessions.add(s_idx)
            used_events.add(e_idx)
            sess = mri_sessions[s_idx]
            ev = events[e_idx]
            ev["matched_mris"] = [{**sc, "gap_days": gap} for sc in sess["scans"]]
            ev["mask_mri"] = 1
            # Causal timestamp: max(clin_dt, mri_dt) -> zero look-ahead to the exact day!
            causal_dt = max(ev["clin_dt"], sess["img_dt"])
            ev["event_dt"] = causal_dt
            ev["months_from_first_mci"] = max(0.0, (causal_dt - fm).days / DAYS_PER_MONTH)

        # Any unmatched MRI session stays as its own separate MRI_ONLY event on its exact scan date
        for s_idx, sess in enumerate(mri_sessions):
            if s_idx in used_sessions:
                continue
            t_m = max(0.0, (sess["img_dt"] - fm).days / DAYS_PER_MONTH)
            events.append(
                {
                    "clin_dt": pd.NaT,
                    "event_dt": sess["img_dt"],
                    "months_from_first_mci": t_m,
                    "mask_clin": 0,
                    "mask_mri": 1,
                    "dxsum_diagnosis": "",
                    "MMSCORE": np.nan,
                    "TOTAL13": np.nan,
                    "TOTSCORE": np.nan,
                    "CDRSB": np.nan,
                    "CDGLOBAL": np.nan,
                    "FAQTOTAL": np.nan,
                    "matched_mris": [{**sc, "gap_days": np.nan} for sc in sess["scans"]],
                }
            )

        if not events:
            continue

        events.sort(key=lambda e: (e["months_from_first_mci"], 0 if e["mask_clin"] == 1 else 1))

        # Compute counting-process intervals & time-since-last-modality deltas
        last_clin_t: float | None = None
        last_mri_t: float | None = None
        for k, ev in enumerate(events):
            t_cur = float(ev["months_from_first_mci"])
            if ev["mask_clin"] == 1:
                delta_clin = 0.0
                last_clin_t = t_cur
            else:
                delta_clin = (t_cur - last_clin_t) if last_clin_t is not None else np.nan

            if ev["mask_mri"] == 1:
                delta_mri = 0.0
                last_mri_t = t_cur
            else:
                delta_mri = (t_cur - last_mri_t) if last_mri_t is not None else np.nan

            if ev["mask_clin"] == 1 and ev["mask_mri"] == 1:
                mod = "CLIN_AND_MRI"
            elif ev["mask_clin"] == 1:
                mod = "CLIN_ONLY"
            else:
                mod = "MRI_ONLY"

            # Choose primary MRI (closest to clinical visit date, tie-break by numeric ID)
            mris = ev["matched_mris"]
            if mris:
                mris_sorted = sorted(mris, key=lambda x: (x["gap_days"] if pd.notna(x["gap_days"]) else 9999, int(x["nid"]) if x["nid"].isdigit() else 0))
                primary_mri = mris_sorted[0]
                primary_id = f"I{primary_mri['nid']}"
                primary_folder = primary_mri["folder"]
                primary_nearest_dx = primary_mri["nearest_dx"]
                all_mri_ids = ";".join(f"I{x['nid']}" for x in mris_sorted)
                mri_count = len(mris_sorted)
            else:
                primary_id, primary_folder, primary_nearest_dx, all_mri_ids, mri_count = "", "", "", "", 0

            is_last = k == len(events) - 1
            t_start = t_cur
            t_stop = pt_time_months if is_last else float(events[k + 1]["months_from_first_mci"])
            ev_interval = pt_event_ad if is_last else 0

            timeline_rows.append(
                {
                    "RID": int(rid),
                    "in_original_1154_survival_cohort": bool(in_surv),
                    "event_order": k + 1,
                    "event_date": ev["event_dt"].strftime("%Y-%m-%d"),
                    "months_from_first_mci": round(t_cur, 4),
                    "t_start": round(t_start, 4),
                    "t_stop": round(t_stop, 4),
                    "event_interval": int(ev_interval),
                    "patient_event_ad": int(pt_event_ad),
                    "patient_time_months": round(pt_time_months, 4),
                    "censor_reason": censor_reason,
                    "event_modality": mod,
                    "mask_clin": int(ev["mask_clin"]),
                    "mask_mri": int(ev["mask_mri"]),
                    "delta_t_clin_months": round(delta_clin, 4) if pd.notna(delta_clin) else np.nan,
                    "delta_t_mri_months": round(delta_mri, 4) if pd.notna(delta_mri) else np.nan,
                    "mri_image_id": primary_id,
                    "mri_scan_count_at_event": mri_count,
                    "all_mri_image_ids": all_mri_ids,
                    "mri_batch_folder": primary_folder,
                    "mri_nearest_dx": primary_nearest_dx,
                    "dxsum_diagnosis": ev["dxsum_diagnosis"],
                    "MMSCORE": ev["MMSCORE"],
                    "TOTAL13": ev["TOTAL13"],
                    "TOTSCORE": ev["TOTSCORE"],
                    "CDRSB": ev["CDRSB"],
                    "CDGLOBAL": ev["CDGLOBAL"],
                    "FAQTOTAL": ev["FAQTOTAL"],
                    "age_at_mci_baseline": round(age_bl, 2) if pd.notna(age_bl) else np.nan,
                    "sex": sex,
                    "education_years": educ,
                }
            )

    tl_df = pd.DataFrame(timeline_rows)

    # Strict anti-leakage assertions
    assert (tl_df["dxsum_diagnosis"] != "Dementia").all(), "LEAKAGE: Dementia clinical visit found in timeline!"
    assert (tl_df["mri_nearest_dx"] != "Dementia").all(), "LEAKAGE: Dementia-paired MRI found in timeline!"
    assert (tl_df["months_from_first_mci"] >= 0.0).all(), "LEAKAGE: Negative months_from_first_mci found!"

    if cohort == "downloaded":
        tl_csv = MASTER_DIR / "unified_mci_multimodal_timeline_downloaded.csv"
        ids_txt_name = "unified_mci_co_filtered_1493_image_ids.txt"
        summary_json_path = MASTER_DIR / "unified_mci_multimodal_timeline_summary.json"
    else:
        tl_csv = MASTER_DIR / "unified_mci_multimodal_timeline_after_308.csv"
        ids_txt_name = "unified_mci_co_filtered_after_308_image_ids.txt"
        summary_json_path = MASTER_DIR / "unified_mci_multimodal_timeline_after_308_summary.json"

    tl_df.to_csv(tl_csv, index=False)

    # Save exact co-filtered clean MRI IDs
    all_kept_nids = sorted(mri_clean["nid"].dropna().unique(), key=lambda x: int(x) if x.isdigit() else 0)
    (MASTER_DIR / ids_txt_name).write_text(",".join(all_kept_nids) + "\n", encoding="utf-8")

    # Patient-level summary
    pt_has_mri = tl_df.groupby("RID")["mask_mri"].max()
    pt_mri_events = tl_df[tl_df["mask_mri"] == 1].groupby("RID").size()
    pt_clin_events = tl_df[tl_df["mask_clin"] == 1].groupby("RID").size()

    summary = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": cohort,
        "participant_identifiers_included": False,
        "merge_policy": {
            "mri_to_clin_merge_days": MRI_TO_CLIN_MERGE_DAYS,
            "causal_event_timestamp": "max(clin_dt, mri_dt)",
            "same_day_repeat_grouping_days": 0,
            "merge_distinct_mri_dates": False,
        },
        "anti_leakage_checks": {
            "dementia_clinical_visits_in_timeline": 0,
            "dementia_paired_mris_in_timeline": 0,
            "pre_mci_clinical_visits_dropped": int((dx_sub["dt"] < dx_sub["first_mci_dt"]).sum()),
            "at_or_post_ad_clinical_visits_dropped": int((dx_sub["first_dem_dt"].notna() & (dx_sub["dt"] >= dx_sub["first_dem_dt"])).sum()),
            "empty_clinical_visits_dropped": int(dropped_empty_clin),
            "mri_dropped_pre_mci": mri_dropped_pre,
            "mri_dropped_at_or_post_dementia": mri_dropped_at_or_post_dem,
            "mri_dropped_paired_with_dementia_visit": mri_dropped_paired_dem_visit,
        },
        "timeline_totals": {
            "total_patients": int(tl_df["RID"].nunique()),
            "patients_with_mri": int((pt_has_mri == 1).sum()),
            "patients_clinical_only": int((pt_has_mri == 0).sum()),
            "patients_with_longitudinal_clinical_ge2": int((pt_clin_events >= 2).sum()),
            "patients_with_longitudinal_mri_events_ge2": int((pt_mri_events >= 2).sum()),
            "patients_with_ad_conversion_event": int(tl_df.groupby("RID")["patient_event_ad"].max().sum()),
            "patients_with_followup_time_gt0": int((tl_df.groupby("RID")["patient_time_months"].max() > 0).sum()),
            "total_timeline_events": int(len(tl_df)),
            "events_by_modality": tl_df["event_modality"].value_counts().to_dict(),
            "co_filtered_clean_mri_scans_total": len(all_kept_nids),
            "primary_mri_events_in_timeline": int((tl_df["mask_mri"] == 1).sum()),
        },
        "outputs": {
            "timeline_csv": tl_csv.name,
            "co_filtered_mri_ids_txt": ids_txt_name,
        },
    }
    summary_json_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build unified co-filtered longitudinal MCI clinical+MRI timeline.")
    parser.add_argument("--cohort", choices=("downloaded", "after_308"), default="downloaded")
    args = parser.parse_args()
    print(json.dumps(build_unified_timeline(cohort=args.cohort), indent=2, sort_keys=True))
