"""Validate Drive embeddings and compare matched clinical and MRI landmark models."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_clinical_landmark import (
    DEFAULT_OUTPUT, HORIZON, clinical_specifications, evaluate, landmark_data,
)


def read_embeddings(scans, directory):
    audit = json.loads((directory / "drive_audit.json").read_text())
    embeddings, records = {}, []
    for row in scans.itertuples(index=False):
        key = "I" + str(row.mri_image_id).removeprefix("I")
        record = audit.get(key, {})
        status = record.get("status", "not_listed")
        checkpoint = record.get("checkpoint")
        if status == "verified_download":
            path = directory / f"{key}.npy"
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["hash"]:
                raise ValueError("Downloaded embedding hash changed")
            arr = np.load(path, allow_pickle=False)
            if arr.shape != (512,) or not np.issubdtype(arr.dtype, np.floating) or not np.isfinite(arr).all():
                status = "invalid_vector"
            elif key in embeddings:
                raise ValueError("An image appears more than once in the audited timeline")
            else:
                embeddings[key] = arr.astype(np.float64)
        records.append({
            "RID": row.RID, "image_id": key, "mri_date": row.mri_date, "t_start_day": row.t_start_day,
            "source_batch": row.mri_batch_folder, "embedding_status": status, "checkpoint_sha256": checkpoint,
            "embedding_sha256": record.get("hash"),
        })
    manifest = pd.DataFrame(records)
    versions = manifest.loc[manifest["image_id"].isin(embeddings), "checkpoint_sha256"].unique()
    if len(versions) != 1:
        raise ValueError(f"Expected one common MedicalNet checkpoint, found {len(versions)}")
    return embeddings, manifest


def counts(data):
    inside = data["residual_day"].le(HORIZON)
    return {
        "people": len(data),
        "ad_events": int((inside & data["status"].eq(1)).sum()),
        "competing_events": int((inside & data["status"].eq(2)).sum()),
        "early_censoring": int((inside & data["status"].eq(0)).sum()),
    }


def select_scans(data, manifest, cutoff):
    subset = manifest[manifest["t_start_day"].le(cutoff) & manifest["RID"].isin(data["RID"])]
    return subset.sort_values(["RID", "mri_date", "image_id"]).drop_duplicates(["RID", "mri_date"])


def longitudinal_audit(subjects, manifest, embeddings):
    sorted_scans = manifest.sort_values(["RID", "mri_date", "image_id"]).drop_duplicates(["RID", "mri_date"])
    pairs = sorted_scans.groupby("RID", sort=False).head(2)
    second = pairs[pairs.groupby("RID").cumcount().eq(1)].merge(subjects, on="RID")
    second["residual_day"] = second["duration_day"] - second["t_start_day"]
    if (second["residual_day"] <= 0).any():
        raise ValueError("Second MRI falls outside positive follow-up")
    first = pairs.drop_duplicates("RID").set_index("RID")
    if embeddings is None or second.empty:
        return counts(second)
    gaps = (pd.to_datetime(second["mri_date"]) - pd.to_datetime(second["RID"].map(first["mri_date"]))).dt.days
    first_vectors = np.stack(second["RID"].map(first["image_id"]).map(embeddings))
    second_vectors = np.stack(second["image_id"].map(embeddings))
    norms = np.linalg.norm(second_vectors - first_vectors, axis=1)
    cosine = (first_vectors * second_vectors).sum(axis=1) / (
        np.linalg.norm(first_vectors, axis=1) * np.linalg.norm(second_vectors, axis=1)
    )
    return {
        **counts(second), "median_mri_gap_days": float(gaps.median()),
        "iqr_mri_gap_days": [float(x) for x in gaps.quantile([0.25, 0.75])],
        "median_embedding_distance": float(np.median(norms)),
        "median_cosine_similarity": float(np.median(cosine)),
        "iqr_cosine_similarity": [float(x) for x in np.quantile(cosine, [0.25, 0.75])],
    }


def main(directory):
    timeline = pd.read_csv(directory / "audited_timeline.csv", dtype={"RID": str, "mri_image_id": str})
    subjects = pd.read_csv(directory / "audited_subjects.csv", dtype={"RID": str})
    scans = timeline.dropna(subset=["mri_image_id"])
    vectors, manifest = read_embeddings(scans, directory / "drive_embeddings")
    verified = manifest[manifest["image_id"].isin(vectors)]
    manifest.to_csv(directory / "mri_embedding_manifest.csv", index=False)
    audit = {
        "manifest_version": 1, "source": "batch_full_cohort_v1 and batch_baseline150_v2",
        "checkpoint_sha256": str(verified["checkpoint_sha256"].iloc[0]),
        "primary_mri_days": len(manifest), "verified_embeddings": len(verified),
        "status_counts": dict(Counter(manifest["embedding_status"])),
        "by_source_batch": manifest.groupby(["source_batch", "embedding_status"]).size().unstack(fill_value=0)
        .to_dict(orient="index"),
        "second_mri_all_manifest_dates": longitudinal_audit(subjects, manifest, None),
        "second_mri_verified": longitudinal_audit(subjects, verified, vectors),
        "landmarks": {},
    }
    for month in (6, 12, 24):
        landmark = month * HORIZON / 12
        clinical, info = landmark_data(directory, landmark)
        valid = select_scans(clinical, verified, landmark)
        raw = select_scans(clinical, manifest, landmark)
        valid_multi = valid["RID"].value_counts().loc[lambda c: c.ge(2)].index
        matched = clinical.merge(valid.drop_duplicates("RID", keep="last"), on="RID")
        acquisition_age = (pd.to_datetime(matched["mci_date"]) - pd.to_datetime(matched["mri_date"])).dt.days
        matched["mri_recency_years"] = (acquisition_age + landmark) / HORIZON
        if matched["mri_recency_years"].lt(0).any():
            raise ValueError("An MRI became available before its acquisition")
        predictors = clinical_specifications()["trends"]
        imaging = np.stack(matched["image_id"].map(vectors))
        group_counts = {
            "clinical": counts(clinical),
            "at_least_one_manifest_mri": counts(clinical[clinical["RID"].isin(raw["RID"])]),
            "at_least_one_verified_mri": counts(matched),
            "at_least_two_verified_mri_days": counts(clinical[clinical["RID"].isin(valid_multi)]),
        }
        audit["landmarks"][str(month)] = group_counts
        output = directory / "mri_matched" / f"month_{month}"
        specs = {"clinical": predictors, "clinical_scan_recency": predictors + ["mri_recency_years"],
                 "clinical_mri": predictors + ["mri_recency_years"], "clinical_mri_without_recency": predictors}
        metrics, comparison = evaluate(
            matched, {**info, **group_counts}, output, landmark=landmark,
            specifications=specs, vectors=imaging,
            components_by_model={"clinical_mri": [4, 8, 16], "clinical_mri_without_recency": [4, 8, 16]},
            comparisons=(("clinical_mri", "clinical"), ("clinical_mri", "clinical_scan_recency"),
                         ("clinical_mri_without_recency", "clinical")),
            labels={"clinical": "Clinical history", "clinical_scan_recency": "Clinical + MRI recency",
                    "clinical_mri": "Clinical + MRI embedding"},
        )
        print(f"Month {month}")
        print(metrics.to_string(index=False))
        print(comparison.to_string(index=False), flush=True)
    (directory / "mri_coverage_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    main(parser.parse_args().output_dir)
