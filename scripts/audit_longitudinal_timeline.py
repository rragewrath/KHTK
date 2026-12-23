"""Rebuild the research timeline at source observation dates from local ADNI tables."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from datetime import timedelta

import pandas as pd

from deepsurv_mlp.build_cohort import (
    DEMOGRAPHICS, SCORES, SCORE_LOOKBACK_DAYS, FollowUp, diagnosis_status, parse_date, read_table,
)


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT / "results" / "longitudinal_12m"
SNAPSHOT = "29Nov2026"
SCORE_TABLES = {**{table: {col: (low, high)} for table, (col, low, high) in SCORES.items()},
                "CDR": {"CDRSB": (0, 18), "CDGLOBAL": (0, 3)}}
CLINICAL_FIELDS = ("MMSCORE", "TOTAL13", "FAQTOTAL", "CDRSB")
STATUS = {"alzheimer": 1, "other_dementia": 2, "last_followup": 0, "uncertain_diagnosis": 0}


def resolve_followup(origin, history):
    if any(day <= origin and status != {"no_dementia"} for day, status in history.items()):
        return None, "dementia_before_or_at_mci"
    last_clear = origin
    result = FollowUp(origin, origin, "last_followup")
    for day, status in sorted(history.items()):
        if day <= origin:
            continue
        if status == {"no_dementia"}:
            last_clear = day
            result = FollowUp(origin, day, "last_followup")
            continue
        if status in ({"alzheimer"}, {"other_dementia"}):
            result = FollowUp(origin, day, next(iter(status)))
        else:
            result = FollowUp(origin, last_clear, "uncertain_diagnosis")
        break
    return (result, None) if result.end > origin else (None, "no_positive_followup")


def daily_intervals(origin, end, status, clinical, mri):
    days = sorted({origin} | {day for day in clinical.keys() | mri.keys() if origin <= day < end})
    return [
        {
            "event_date": day, "t_start_day": (day - origin).days,
            "t_stop_day": (stop - origin).days, "event_interval": status if stop == end else 0,
            **clinical.get(day, {}), **mri.get(day, {}),
        }
        for day, stop in zip(days, [*days[1:], end])
    ]


def load_diagnoses(raw, targets, counts):
    fields = ("RID", "PHASE", "EXAMDATE", "DIAGNOSIS", "DXDDUE", "DXAD", "DXAPP", "DXOTHDEM")
    diagnoses = defaultdict(lambda: defaultdict(set))
    origins = {}
    for row in read_table(raw, "DXSUM", SNAPSHOT, fields):
        rid, day = row["RID"], parse_date(row["EXAMDATE"])
        if rid not in targets or day is None or row["DIAGNOSIS"] not in {"1", "2", "3"}:
            continue
        if row.get("HAS_QC_ERROR") == "1":
            counts["diagnoses_failed_qc"] += 1
            continue
        diagnoses[rid][day].add(diagnosis_status(row))
        if row["DIAGNOSIS"] == "2":
            origins[rid] = min(day, origins.get(rid, day))
    followup = {}
    for rid in sorted(targets):
        if rid not in origins:
            counts["no_valid_mci"] += 1
            continue
        result, exclusion = resolve_followup(origins[rid], diagnoses[rid])
        if exclusion:
            counts[exclusion] += 1
        else:
            followup[rid] = result
    return followup


def read_observations(raw, table, fields, followup, counts, *, baseline_only=False):
    measurements = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    for row in read_table(raw, table, SNAPSHOT, ("RID", "VISDATE", *fields)):
        rid = row["RID"]
        if rid not in followup:
            continue
        day = parse_date(row["VISDATE"])
        if day is None or row.get("DONE") == "0" or row.get("HAS_QC_ERROR") == "1":
            counts[f"{table}_rows_failed_date_or_qc"] += 1
            continue
        origin, end = followup[rid].baseline, followup[rid].end
        if baseline_only and day > origin:
            continue
        if day >= end:
            counts[f"{table}_rows_at_or_after_end"] += 1
            continue
        if not baseline_only and day < origin - timedelta(days=SCORE_LOOKBACK_DAYS):
            continue
        for col, (minimum, maximum) in fields.items():
            value = row[col]
            if col == "PTDOBYY" and (birth_date := parse_date(value)):
                value = birth_date.year
            try:
                value = float(value)
            except ValueError:
                continue
            if minimum <= value <= maximum:
                measurements[rid][day][col].add(value)

    resolved = {}
    for rid, days in measurements.items():
        resolved[rid] = {}
        for day, cols in sorted(days.items()):
            values = {col: next(iter(values)) for col, values in cols.items() if len(values) == 1}
            counts[f"{table}_conflicting_date_fields"] += len(cols) - len(values)
            if values:
                resolved[rid][day] = values
    return resolved


def mri_observations(master, scans, followup, counts):
    # Reuse the existing curated MRI eligibility list, then enforce the audited follow-up.
    ids = set((master / "unified_mci_co_filtered_1493_image_ids.txt").read_text().strip().split(","))
    scans = scans[scans["image_id"].str.removeprefix("I").isin(ids)]
    if scans["image_id"].nunique() != len(ids):
        raise ValueError("Curated MRI identifiers missing from the master manifest")
    accepted = defaultdict(lambda: defaultdict(list))
    for row in scans.itertuples(index=False):
        day = parse_date(row.image_date)
        if row.RID not in followup or day is None:
            counts["mri_without_valid_followup_or_date"] += 1
            continue
        origin, end = followup[row.RID].baseline, followup[row.RID].end
        if day >= end:
            counts["mri_at_or_after_end"] += 1
            continue
        accepted[row.RID][max(day, origin)].append((day, row.image_id, row.local_dataset_folder))

    observations = {}
    for rid, dates in accepted.items():
        observations[rid] = {}
        for available, rows in dates.items():
            # At MCI, prefer the most recent scan among eligible pre-MCI screening scans.
            rows = sorted(set(rows), key=lambda item: (-item[0].toordinal(), int(item[1].lstrip("I"))))
            day, primary, folder = rows[0]
            observations[rid][available] = {
                "mri_date": day, "mri_image_id": primary, "mri_batch_folder": folder,
                "all_mri_image_ids": ";".join(item[1] for item in rows),
            }
    return observations


def build_timeline(raw, master, out):
    counts = Counter()
    legacy = pd.read_csv(master / "unified_mci_multimodal_timeline_downloaded.csv", dtype={"RID": str})
    patients = pd.read_csv(master / "master_patient_cohort_manifest.csv", dtype=str, keep_default_na=False)
    scans = pd.read_csv(master / "master_mri_longitudinal_manifest.csv", dtype=str, keep_default_na=False)
    original = set(patients.loc[patients["in_mci_survival_cohort"].str.lower() == "true", "RID"])
    downloaded = set(scans.loc[scans["is_downloaded"].str.lower() == "true", "RID"]) - {""}
    # The historical builder used the union of Tier A and downloaded MRI people with MCI.
    dx_rows = read_table(raw, "DXSUM", SNAPSHOT, ("RID", "DIAGNOSIS"))
    with_mci = {row["RID"] for row in dx_rows if row["DIAGNOSIS"] == "2"}
    targets = (original | downloaded) & with_mci
    followup = load_diagnoses(raw, targets, counts)
    clinical = defaultdict(lambda: defaultdict(dict))
    for table, fields in SCORE_TABLES.items():
        for rid, days in read_observations(raw, table, fields, followup, counts).items():
            for day, values in days.items():
                clinical[rid][day].update(values)
    demog = read_observations(raw, "PTDEMOG", DEMOGRAPHICS, followup, counts, baseline_only=True)
    mri = mri_observations(master, scans, followup, counts)

    subject_rows, timeline_rows = [], []
    for rid, info in followup.items():
        origin = info.baseline
        demographics = {}
        for values in demog.get(rid, {}).values():
            demographics.update(values)
        age = origin.year - demographics.get("PTDOBYY", float("nan"))
        baseline_scores = {}
        for day, values in sorted(clinical[rid].items()):
            if day > origin:
                break
            for col, value in values.items():
                baseline_scores[f"baseline_{col}"] = value
                baseline_scores[f"baseline_day_{col}"] = (day - origin).days
        status = STATUS[info.outcome]
        subject_rows.append({
            "RID": rid, "mci_date": origin, "end_date": info.end,
            "duration_day": (info.end - origin).days, "status": status, "outcome": info.outcome,
            "AGE": age if 0 < age <= 120 else float("nan"),
            "SEX": demographics.get("PTGENDER"), "EDU": demographics.get("PTEDUCAT"),
            **baseline_scores,
        })
        timeline_rows.extend({"RID": rid, **row} for row in
                             daily_intervals(origin, info.end, status, clinical[rid], mri.get(rid, {})))

    subjects = pd.DataFrame(subject_rows)
    timeline = pd.DataFrame(timeline_rows)
    groups = timeline.groupby("RID", sort=False)
    previous_stop = groups["t_stop_day"].shift()
    terminal = groups.tail(1).set_index("RID")
    expected = subjects.set_index("RID").reindex(terminal.index)
    checks = {
        "non_positive_intervals": int((timeline["t_stop_day"] <= timeline["t_start_day"]).sum()),
        "discontinuous_intervals": int((previous_stop.fillna(0) != timeline["t_start_day"]).sum()),
        "duplicate_subject_dates": int(timeline.duplicated(["RID", "event_date"]).sum()),
        "nonterminal_events": int((timeline.drop(index=groups.tail(1).index)["event_interval"] != 0).sum()),
        "incorrect_terminal_events": int((terminal["event_interval"] != expected["status"]).sum()),
        "incorrect_terminal_dates": int((terminal["t_stop_day"] != expected["duration_day"]).sum()),
    }
    if any(checks.values()):
        raise ValueError(f"Timeline invariant violation: {checks}")

    old = legacy.drop_duplicates("RID").set_index("RID")["patient_event_ad"].astype(int)
    new = subjects.set_index("RID")["status"].eq(1).astype(int)
    shared = old.index.intersection(new.index)
    ad_changes = pd.crosstab(old.loc[shared].rename("legacy"), new.loc[shared].rename("audited"))
    summary = {
        "snapshot": SNAPSHOT, "target_people": len(targets), "participants": len(subjects),
        "outcomes": subjects["outcome"].value_counts().to_dict(), "intervals": len(timeline),
        "mri_days": int(timeline["mri_image_id"].notna().sum()) if "mri_image_id" in timeline else 0,
        "clinical_days": int(timeline.reindex(columns=CLINICAL_FIELDS).notna().any(axis=1).sum()),
        "legacy": {
            "participants": len(old), "ad_events": int(old.sum()),
            "zero_intervals": int((legacy["t_stop"] == legacy["t_start"]).sum()),
            "negative_intervals": int((legacy["t_stop"] < legacy["t_start"]).sum()),
            "shared_ad_label_transitions": {str(k): v for k, v in ad_changes.to_dict(orient="index").items()},
            "removed_people": len(old.index.difference(new.index)),
            "removed_ad_events": int(old.loc[old.index.difference(new.index)].sum()),
            "added_people": len(new.index.difference(old.index)),
            "added_ad_events": int(new.loc[new.index.difference(old.index)].sum()),
        },
        "validation": checks, "source_audit": dict(sorted(counts.items())),
    }
    out.mkdir(parents=True, exist_ok=True)
    subjects.to_csv(out / "audited_subjects.csv", index=False)
    timeline.to_csv(out / "audited_timeline.csv", index=False)
    (out / "timeline_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=PROJECT / "data/raw/clinical")
    parser.add_argument("--master-dir", type=Path, default=PROJECT / "data/manifests/master")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build_timeline(args.raw_dir, args.master_dir, args.output_dir), indent=2))
