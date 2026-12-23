"""Chuẩn bị hai nhánh lâm sàng và MRI cho một fold survival.

Chạy từ thư mục gốc bằng python -m deepsurv_mlp.fusion.inputs --fold 1
Mặc định chỉ tạo đầu vào train và validation. Không ghi dữ liệu ra đĩa.

Ví dụ dùng trong mã huấn luyện

    from deepsurv_mlp.fusion.inputs import load_fold

    data = load_fold(1)
    clinical, mri = data.train.clinical, data.train.mri
    time, event = data.train.time, data.train.event
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"
COHORT = PROCESSED / "multimodal" / "adni_mci_survival_mri_merged.csv"
MANIFEST = PROCESSED / "metadata" / "derived" / "survival_5fold_split_manifest.csv"
CLINICAL = ["AGE", "SEX", "EDU", "MMSE", "ADAS13", "FAQ"]
SCORES = ["MMSE", "ADAS13", "FAQ"]
MRI = [f"embedding_{i:03d}" for i in range(512)]
ROLES = ("train", "validation", "test")


@dataclass(frozen=True, repr=False)
class FusionSplit:
    """Các mảng cùng thứ tự RID. Chỉ clinical và mri là đầu vào mô hình."""

    rid: np.ndarray
    clinical: np.ndarray
    mri: np.ndarray
    time: np.ndarray  # tháng kể từ baseline
    event: np.ndarray  # 1 nếu ghi nhận AD, 0 nếu bị kiểm duyệt


@dataclass(frozen=True)
class FusionFold:
    """Giữ lại hai pipeline đã fit để dùng lại khi đánh giá dữ liệu mới."""

    train: FusionSplit
    validation: FusionSplit
    test: FusionSplit | None
    clinical_pipeline: Pipeline
    mri_pipeline: Pipeline


def _by_rid(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    frame["RID"] = frame["RID"].str.strip()
    if frame.RID.isna().any() or frame.RID.eq("").any() or frame.RID.duplicated().any():
        raise ValueError(f"{source}: RID must be nonempty and unique.")
    return frame.set_index("RID")


def load_split(fold=1, *, cohort_path=COHORT, manifest_path=MANIFEST, include_test=False):
    """Ghép hai bảng theo RID và giữ thứ tự của manifest trong từng tập."""
    cohort = pd.read_csv(cohort_path, dtype={"RID": "string"},
                         usecols=["RID", "time", "event", *CLINICAL, *MRI])
    manifest = pd.read_csv(manifest_path, dtype={"RID": "string"})
    cohort = _by_rid(cohort, "Cohort")
    split = _by_rid(manifest.loc[manifest["fold"] == fold].copy(), f"Fold {fold}")
    if split.empty:
        raise ValueError(f"Fold {fold} not found in manifest.")
    if set(split["role"]) != set(ROLES):
        raise ValueError("Each fold must contain exactly train, validation and test roles.")
    if not split.index.sort_values().equals(cohort.index.sort_values()):
        raise ValueError("RID sets differ between cohort and manifest.")

    def part(role):
        rows = split.loc[split["role"] == role]
        df = cohort.loc[rows.index]
        if "event" in rows and not np.array_equal(df.event.to_numpy(), rows.event.to_numpy()):
            raise ValueError(f"{role}: event labels disagree with manifest.")
        if not df.event.isin([0, 1]).all():
            raise ValueError(f"{role}: event must be 0 or 1.")
        if not np.isfinite(df.time).all() or (df.time <= 0).any():
            raise ValueError(f"{role}: follow-up time must be finite and positive.")
        if not np.isfinite(df[MRI].to_numpy(dtype=float)).all():
            raise ValueError(f"{role}: MRI embeddings must be finite.")
        return df

    return part("train"), part("validation"), part("test") if include_test else None


def prepare(train, validation, test=None, *, n_components=5) -> FusionFold:
    """Học trung vị, chuẩn hóa và PCA trên train, rồi áp dụng cho từng tập."""
    if not 1 <= n_components <= min(len(train) - 1, len(MRI)):
        raise ValueError("n_components must be positive and less than the training size.")
    if train[CLINICAL].isna().all().any():
        raise ValueError("A clinical variable has no observed training values.")

    # Cố định ba cờ thiếu để luôn có 9 cột, kể cả khi một fold đủ điểm.
    clinical = make_pipeline(
        ColumnTransformer([
            ("values", SimpleImputer(strategy="median"), CLINICAL),
            ("missing", MissingIndicator(features="all"), SCORES),
        ]),
        StandardScaler(),
    )
    mri = make_pipeline(StandardScaler(), PCA(n_components=n_components, svd_solver="full"),
                        StandardScaler())
    clinical.fit(train[CLINICAL])
    mri.fit(train[MRI])

    def transform(df):
        c = clinical.transform(df[CLINICAL]).astype(np.float32)
        m = mri.transform(df[MRI]).astype(np.float32)
        if not np.isfinite(c).all() or not np.isfinite(m).all():
            raise ValueError("Non-finite features after preprocessing.")
        return FusionSplit(
            rid=df.index.to_numpy(copy=True), clinical=c, mri=m,
            time=df.time.to_numpy(dtype=np.float64), event=df.event.to_numpy(dtype=np.int64),
        )

    return FusionFold(
        train=transform(train), validation=transform(validation),
        test=transform(test) if test is not None else None,
        clinical_pipeline=clinical, mri_pipeline=mri,
    )


def load_fold(fold=1, *, n_components=5, include_test=False,
              cohort_path=COHORT, manifest_path=MANIFEST) -> FusionFold:
    """Đọc và tiền xử lý một fold. Chỉ lấy tập test khi include_test=True."""
    parts = load_split(fold, cohort_path=cohort_path, manifest_path=manifest_path,
                       include_test=include_test)
    return prepare(*parts, n_components=n_components)


def main():
    parser = argparse.ArgumentParser(description="Check MRI and clinical fusion inputs.")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--n-components", type=int, default=5)
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    data = load_fold(args.fold, n_components=args.n_components, include_test=args.include_test)
    for role in ROLES:
        part = getattr(data, role)
        if part is not None:
            print(f"Fold {args.fold}  {role:10} clinical={part.clinical.shape}  "
                  f"MRI={part.mri.shape}  time={part.time.shape}  event={part.event.shape}")


if __name__ == "__main__":
    main()
