"""Leak-free preprocessing and sequence tensor assembly for longitudinal multimodal survival."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

DYNAMIC_CLIN_COLS: tuple[str, ...] = (
    "MMSCORE",
    "TOTAL13",
    "TOTSCORE",
    "CDRSB",
    "CDGLOBAL",
    "FAQTOTAL",
)
STATIC_DEMO_COLS: tuple[str, ...] = (
    "age_at_mci_baseline",
    "sex",
    "education_years",
)
TIME_COLS: tuple[str, ...] = (
    "months_from_first_mci",
    "delta_t_clin_months",
    "delta_t_mri_months",
)
BASE_FEATURE_COLS: tuple[str, ...] = DYNAMIC_CLIN_COLS + STATIC_DEMO_COLS


def canonical_image_id(raw: object) -> str:
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return ""
    digits = s[1:] if s.upper().startswith("I") else s
    return f"I{digits}" if digits.isdigit() else s


def load_embeddings_table(embeddings_csv: Path, expected_dim: int = 512) -> dict[str, np.ndarray]:
    """Load 512-d MedicalNet embeddings keyed by canonical 'I<digits>' image_id."""
    if not embeddings_csv.is_file():
        raise FileNotFoundError(f"Embeddings CSV not found: {embeddings_csv}")
    df = pd.read_csv(embeddings_csv, encoding="utf-8-sig")
    if "image_id" not in df.columns:
        raise ValueError(f"Embeddings CSV must contain an 'image_id' column: {embeddings_csv}")

    emb_cols = [f"embedding_{i:03d}" for i in range(expected_dim)]
    missing = [c for c in emb_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Embeddings CSV missing {len(missing)} columns (e.g. {missing[:3]}).")

    mat = df[emb_cols].to_numpy(dtype=np.float32, copy=True)
    lookup: dict[str, np.ndarray] = {}
    for idx, raw_id in enumerate(df["image_id"]):
        cid = canonical_image_id(raw_id)
        vec = mat[idx]
        if cid and np.all(np.isfinite(vec)):
            lookup[cid] = vec
    return lookup


class FoldClinicalPreprocessor:
    """Train-fold-only median imputation + standardization + missingness indicators."""

    def __init__(self, *, include_mri_time_delta: bool = True) -> None:
        self.include_mri_time_delta = bool(include_mri_time_delta)
        self.time_cols_: tuple[str, ...] = (
            TIME_COLS if self.include_mri_time_delta else ("months_from_first_mci", "delta_t_clin_months")
        )
        self.medians_: dict[str, float] = {}
        self.means_: dict[str, float] = {}
        self.stds_: dict[str, float] = {}
        self.feature_names_: list[str] = []
        self._fitted = False

    def fit(self, train_events_df: pd.DataFrame) -> "FoldClinicalPreprocessor":
        self.medians_.clear()
        self.means_.clear()
        self.stds_.clear()

        for col in BASE_FEATURE_COLS:
            vals = pd.to_numeric(train_events_df[col], errors="coerce").to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            med = float(np.median(finite)) if len(finite) > 0 else 0.0
            filled = np.where(np.isfinite(vals), vals, med)
            mean = float(np.mean(filled)) if len(filled) > 0 else 0.0
            std = float(np.std(filled)) if len(filled) > 0 else 1.0
            if not np.isfinite(std) or std < 1e-6:
                std = 1.0
            self.medians_[col] = med
            self.means_[col] = mean
            self.stds_[col] = std

        self.feature_names_ = (
            list(BASE_FEATURE_COLS)
            + [f"{c}_missing" for c in DYNAMIC_CLIN_COLS]
            + [f"log1p_{c}" for c in self.time_cols_]
        )
        self._fitted = True
        return self

    def transform_events(self, events_df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FoldClinicalPreprocessor must be fitted on training fold first.")

        n = len(events_df)
        cols_out: list[np.ndarray] = []

        for col in BASE_FEATURE_COLS:
            raw = pd.to_numeric(events_df[col], errors="coerce").to_numpy(dtype=np.float64)
            filled = np.where(np.isfinite(raw), raw, self.medians_[col])
            scaled = (filled - self.means_[col]) / self.stds_[col]
            cols_out.append(scaled.astype(np.float32))

        for col in DYNAMIC_CLIN_COLS:
            raw = pd.to_numeric(events_df[col], errors="coerce").to_numpy(dtype=np.float64)
            cols_out.append((~np.isfinite(raw)).astype(np.float32))

        for col in self.time_cols_:
            if col in events_df.columns:
                raw = pd.to_numeric(events_df[col], errors="coerce").to_numpy(dtype=np.float64)
                clipped = np.where(np.isfinite(raw) & (raw >= 0.0), raw, 0.0)
                cols_out.append(np.log1p(clipped).astype(np.float32))
            else:
                cols_out.append(np.zeros(n, dtype=np.float32))

        return np.column_stack(cols_out).astype(np.float32)

    def transform_cox_covariates(self, events_df: pd.DataFrame) -> pd.DataFrame:
        """Transform into a clean DataFrame of standardized clinical covariates for CoxPH."""
        if not self._fitted:
            raise RuntimeError("FoldClinicalPreprocessor must be fitted on training fold first.")
        out: dict[str, np.ndarray] = {}
        for col in BASE_FEATURE_COLS:
            raw = pd.to_numeric(events_df[col], errors="coerce").to_numpy(dtype=np.float64)
            filled = np.where(np.isfinite(raw), raw, self.medians_[col])
            out[col] = (filled - self.means_[col]) / self.stds_[col]
        return pd.DataFrame(out, index=events_df.index)


class FoldMriPreprocessor:
    """Train-fold-only L2 normalization + PCA + standardization for 512-d MedicalNet embeddings."""

    def __init__(self, *, n_components: int | None = 32, l2_normalize: bool = True) -> None:
        self.n_components = n_components
        self.l2_normalize = bool(l2_normalize)
        self.pca_: PCA | None = None
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None
        self.output_dim_: int = 0
        self._fitted = False

    def _l2_norm(self, mat: np.ndarray) -> np.ndarray:
        if not self.l2_normalize:
            return mat
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return mat / norms

    def fit(self, train_vectors: list[np.ndarray]) -> "FoldMriPreprocessor":
        if not train_vectors:
            raise ValueError("Cannot fit FoldMriPreprocessor on empty training vector list.")
        mat = np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in train_vectors], axis=0)
        mat = self._l2_norm(mat)

        if self.n_components is not None:
            k = max(1, min(int(self.n_components), mat.shape[0] - 1, mat.shape[1]))
            self.pca_ = PCA(n_components=k, svd_solver="full", random_state=42)
            proj = self.pca_.fit_transform(mat)
        else:
            self.pca_ = None
            proj = mat

        self.means_ = np.mean(proj, axis=0)
        stds = np.std(proj, axis=0)
        self.stds_ = np.where(np.isfinite(stds) & (stds > 1e-6), stds, 1.0)
        self.output_dim_ = int(proj.shape[1])
        self._fitted = True
        return self

    def transform_vector(self, vec: np.ndarray) -> np.ndarray:
        if not self._fitted or self.means_ is None or self.stds_ is None:
            raise RuntimeError("FoldMriPreprocessor must be fitted before transform.")
        mat = np.asarray(vec, dtype=np.float64).reshape(1, -1)
        mat = self._l2_norm(mat)
        proj = self.pca_.transform(mat) if self.pca_ is not None else mat
        scaled = (proj - self.means_) / self.stds_
        return scaled.reshape(-1).astype(np.float32)

    def transform_dict(self, lookup: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if not lookup:
            return {}
        keys = list(lookup.keys())
        mat = np.stack([np.asarray(lookup[k], dtype=np.float64).reshape(-1) for k in keys], axis=0)
        mat = self._l2_norm(mat)
        proj = self.pca_.transform(mat) if self.pca_ is not None else mat
        scaled = ((proj - self.means_) / self.stds_).astype(np.float32)
        return {k: scaled[i] for i, k in enumerate(keys)}


@dataclass
class PaddedSequenceBatch:
    rids: list[int]
    clin: np.ndarray          # (B, T, D_clin) float32
    mri: np.ndarray           # (B, T, D_mri) float32
    mask_clin: np.ndarray     # (B, T) float32
    mask_mri: np.ndarray      # (B, T) float32
    valid_mask: np.ndarray    # (B, T) bool
    t_start: np.ndarray       # (B, T) float32
    t_stop: np.ndarray        # (B, T) float32
    event_interval: np.ndarray  # (B, T) float32
    months: np.ndarray        # (B, T) float32
    patient_time: np.ndarray  # (B,) float32
    patient_event: np.ndarray  # (B,) float32
    mri_matched_events: int
    mri_total_events: int


def assemble_padded_sequences(
    events_df: pd.DataFrame,
    preprocessor: FoldClinicalPreprocessor,
    *,
    embeddings_lookup: dict[str, np.ndarray] | None = None,
    mri_dim: int = 512,
    use_mri: bool = False,
) -> PaddedSequenceBatch:
    """Convert event-level timeline DataFrame into padded patient-level causal sequences."""
    df = events_df.sort_values(["RID", "event_order"]).reset_index(drop=True)
    x_clin_all = preprocessor.transform_events(df)
    clin_dim = x_clin_all.shape[1]

    grouped = list(df.groupby("RID", sort=True))
    n_patients = len(grouped)
    max_len = max((len(g) for _, g in grouped), default=1)

    clin = np.zeros((n_patients, max_len, clin_dim), dtype=np.float32)
    mri = np.zeros((n_patients, max_len, mri_dim), dtype=np.float32)
    mask_clin = np.zeros((n_patients, max_len), dtype=np.float32)
    mask_mri = np.zeros((n_patients, max_len), dtype=np.float32)
    valid_mask = np.zeros((n_patients, max_len), dtype=bool)
    t_start = np.zeros((n_patients, max_len), dtype=np.float32)
    t_stop = np.zeros((n_patients, max_len), dtype=np.float32)
    event_interval = np.zeros((n_patients, max_len), dtype=np.float32)
    months = np.zeros((n_patients, max_len), dtype=np.float32)
    patient_time = np.zeros(n_patients, dtype=np.float32)
    patient_event = np.zeros(n_patients, dtype=np.float32)
    rids: list[int] = []

    mri_matched = 0
    mri_total = 0

    for b_idx, (rid, grp) in enumerate(grouped):
        rids.append(int(rid))
        row_indices = grp.index.to_numpy()
        seq_len = len(row_indices)

        clin[b_idx, :seq_len, :] = x_clin_all[row_indices]
        mask_clin[b_idx, :seq_len] = pd.to_numeric(grp["mask_clin"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
        valid_mask[b_idx, :seq_len] = True

        ts = pd.to_numeric(grp["t_start"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        te = pd.to_numeric(grp["t_stop"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        ev = pd.to_numeric(grp["event_interval"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        # Ensure AD event interval has strictly positive span for risk-set inclusion
        te = np.where((ev > 0.5) & (te <= ts), ts + 1e-4, te)

        t_start[b_idx, :seq_len] = ts
        t_stop[b_idx, :seq_len] = te
        event_interval[b_idx, :seq_len] = ev
        months[b_idx, :seq_len] = pd.to_numeric(grp["months_from_first_mci"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        patient_time[b_idx] = float(pd.to_numeric(grp["patient_time_months"], errors="coerce").max())
        patient_event[b_idx] = float(pd.to_numeric(grp["patient_event_ad"], errors="coerce").max())

        raw_mri_mask = pd.to_numeric(grp["mask_mri"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
        raw_mri_ids = grp["mri_image_id"].tolist()
        for t_idx in range(seq_len):
            if raw_mri_mask[t_idx] == 1:
                mri_total += 1
                if use_mri and embeddings_lookup is not None:
                    cid = canonical_image_id(raw_mri_ids[t_idx])
                    vec = embeddings_lookup.get(cid)
                    if vec is not None:
                        mri[b_idx, t_idx, :] = vec
                        mask_mri[b_idx, t_idx] = 1.0
                        mri_matched += 1

    return PaddedSequenceBatch(
        rids=rids,
        clin=clin,
        mri=mri,
        mask_clin=mask_clin,
        mask_mri=mask_mri,
        valid_mask=valid_mask,
        t_start=t_start,
        t_stop=t_stop,
        event_interval=event_interval,
        months=months,
        patient_time=patient_time,
        patient_event=patient_event,
        mri_matched_events=mri_matched,
        mri_total_events=mri_total,
    )
