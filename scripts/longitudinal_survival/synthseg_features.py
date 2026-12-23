"""Biologically grounded, eTIV-normalized SynthSeg 2.0 biomarkers and causal atrophy rates."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.longitudinal_survival.dataset import canonical_image_id

SYNTHSEG_CROSS_SECTIONAL_COLS: tuple[str, ...] = (
    "hipp_total_rel",
    "hipp_asym",
    "amyg_total_rel",
    "lat_vent_total_rel",
    "inf_lat_vent_total_rel",
    "third_vent_rel",
    "cortex_total_rel",
    "wm_total_rel",
    "subcort_gm_rel",
    "csf_rel",
    "hipp_to_inf_vent_log_ratio",
    "brain_parenchymal_frac",
)
SYNTHSEG_ATROPHY_RATE_COLS: tuple[str, ...] = (
    "delta_hipp_rel_per_yr",
    "delta_vent_rel_per_yr",
    "delta_cortex_rel_per_yr",
)
SYNTHSEG_ALL_FEATURE_COLS: tuple[str, ...] = (
    SYNTHSEG_CROSS_SECTIONAL_COLS + SYNTHSEG_ATROPHY_RATE_COLS
)

_EPS = 1e-6


def _col_val(row: pd.Series, name: str) -> float:
    val = row.get(name, np.nan)
    try:
        f = float(val)
        return f if np.isfinite(f) else 0.0
    except (TypeError, ValueError):
        return 0.0


def load_synthseg_biomarker_table(synthseg_csv: Path) -> dict[str, dict[str, float]]:
    """Load SynthSeg 2.0 volume CSV and compute 12 eTIV-normalized AD biomarkers per image_id."""
    if not synthseg_csv.is_file():
        raise FileNotFoundError(f"SynthSeg volume CSV not found: {synthseg_csv}")

    df = pd.read_csv(synthseg_csv, encoding="utf-8-sig")
    if "image_id" not in df.columns or "total_intracranial_mm3" not in df.columns:
        raise ValueError("SynthSeg CSV must contain 'image_id' and 'total_intracranial_mm3'.")

    lookup: dict[str, dict[str, float]] = {}
    for _, row in df.iterrows():
        cid = canonical_image_id(row["image_id"])
        tiv = _col_val(row, "total_intracranial_mm3")
        if not cid or tiv <= 1000.0:
            continue

        l_hipp = _col_val(row, "vol_17_left_hippocampus")
        r_hipp = _col_val(row, "vol_53_right_hippocampus")
        hipp_tot = l_hipp + r_hipp

        l_amyg = _col_val(row, "vol_18_left_amygdala")
        r_amyg = _col_val(row, "vol_54_right_amygdala")
        amyg_tot = l_amyg + r_amyg

        l_vent = _col_val(row, "vol_4_left_lateral_ventricle")
        r_vent = _col_val(row, "vol_43_right_lateral_ventricle")
        vent_tot = l_vent + r_vent

        l_inf_v = _col_val(row, "vol_5_left_inferior_lateral_ventricle")
        r_inf_v = _col_val(row, "vol_44_right_inferior_lateral_ventricle")
        inf_vent_tot = l_inf_v + r_inf_v

        third_v = _col_val(row, "vol_14_3rd_ventricle")
        csf = _col_val(row, "vol_24_csf")

        l_cort = _col_val(row, "vol_3_left_cerebral_cortex")
        r_cort = _col_val(row, "vol_42_right_cerebral_cortex")
        cort_tot = l_cort + r_cort

        l_wm = _col_val(row, "vol_2_left_cerebral_white_matter")
        r_wm = _col_val(row, "vol_41_right_cerebral_white_matter")
        wm_tot = l_wm + r_wm

        subcort_gm = sum(
            _col_val(row, c)
            for c in (
                "vol_10_left_thalamus",
                "vol_49_right_thalamus",
                "vol_11_left_caudate",
                "vol_50_right_caudate",
                "vol_12_left_putamen",
                "vol_51_right_putamen",
                "vol_13_left_pallidum",
                "vol_52_right_pallidum",
                "vol_26_left_accumbens_area",
                "vol_58_right_accumbens_area",
                "vol_28_left_ventral_dc",
                "vol_60_right_ventral_dc",
            )
        )
        cereb_stem = sum(
            _col_val(row, c)
            for c in (
                "vol_7_left_cerebellum_white_matter",
                "vol_8_left_cerebellum_cortex",
                "vol_46_right_cerebellum_white_matter",
                "vol_47_right_cerebellum_cortex",
                "vol_16_brain_stem",
            )
        )
        parenchyma = cort_tot + wm_tot + subcort_gm + hipp_tot + amyg_tot + cereb_stem

        lookup[cid] = {
            "hipp_total_rel": hipp_tot / tiv,
            "hipp_asym": (l_hipp - r_hipp) / (hipp_tot + _EPS),
            "amyg_total_rel": amyg_tot / tiv,
            "lat_vent_total_rel": vent_tot / tiv,
            "inf_lat_vent_total_rel": inf_vent_tot / tiv,
            "third_vent_rel": third_v / tiv,
            "cortex_total_rel": cort_tot / tiv,
            "wm_total_rel": wm_tot / tiv,
            "subcort_gm_rel": subcort_gm / tiv,
            "csf_rel": csf / tiv,
            "hipp_to_inf_vent_log_ratio": float(np.log((hipp_tot + 1.0) / (inf_vent_tot + 1.0))),
            "brain_parenchymal_frac": parenchyma / tiv,
        }
    return lookup


def attach_causal_synthseg_features(
    timeline_df: pd.DataFrame,
    bio_map: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Attach eTIV-normalized SynthSeg biomarkers and strictly causal longitudinal atrophy rates.

    Atrophy rates use ONLY the immediately preceding MRI scan (t_{k-1} < t_k) for the same patient,
    never looking ahead. Cross-sectional biomarkers and atrophy rates are then carried forward
    causally (LOCF) across subsequent clinical-only visits; visits prior to a patient's first MRI
    remain NaN (and ``has_synthseg_obs`` is 0).
    """
    df = timeline_df.sort_values(["RID", "event_order"]).reset_index(drop=True).copy()
    n = len(df)
    data_cols: dict[str, np.ndarray] = {c: np.full(n, np.nan, dtype=np.float64) for c in SYNTHSEG_ALL_FEATURE_COLS}
    has_obs = np.zeros(n, dtype=np.int32)

    for _, grp in df.groupby("RID", sort=True):
        idxs = grp.index.to_numpy()
        prev_t: float | None = None
        prev_vals: dict[str, float] | None = None
        last_carried: dict[str, float] | None = None

        for idx in idxs:
            mask_m = int(pd.to_numeric(df.at[idx, "mask_mri"], errors="coerce") or 0)
            t_cur = float(pd.to_numeric(df.at[idx, "months_from_first_mci"], errors="coerce") or 0.0)
            cid = canonical_image_id(df.at[idx, "mri_image_id"]) if mask_m == 1 else ""
            obs = bio_map.get(cid) if cid else None

            if obs is not None:
                cur = dict(obs)
                if prev_vals is not None and prev_t is not None:
                    dt_yr = max((t_cur - prev_t) / 12.0, 0.25)
                    cur["delta_hipp_rel_per_yr"] = (obs["hipp_total_rel"] - prev_vals["hipp_total_rel"]) / dt_yr
                    cur["delta_vent_rel_per_yr"] = (obs["lat_vent_total_rel"] - prev_vals["lat_vent_total_rel"]) / dt_yr
                    cur["delta_cortex_rel_per_yr"] = (obs["cortex_total_rel"] - prev_vals["cortex_total_rel"]) / dt_yr
                else:
                    cur["delta_hipp_rel_per_yr"] = 0.0
                    cur["delta_vent_rel_per_yr"] = 0.0
                    cur["delta_cortex_rel_per_yr"] = 0.0
                prev_t = t_cur
                prev_vals = obs
                last_carried = cur
                has_obs[idx] = 1
                for col in SYNTHSEG_ALL_FEATURE_COLS:
                    data_cols[col][idx] = cur[col]
            elif last_carried is not None:
                has_obs[idx] = 1
                for col in SYNTHSEG_ALL_FEATURE_COLS:
                    data_cols[col][idx] = last_carried[col]

    for col in SYNTHSEG_ALL_FEATURE_COLS:
        df[col] = data_cols[col]
    df["has_synthseg_obs"] = has_obs
    return df


class FoldSynthSegPreprocessor:
    """Train-fold-only median/mean/std scaling for the 15 SynthSeg biomarkers."""

    def __init__(self, cols: tuple[str, ...] = SYNTHSEG_ALL_FEATURE_COLS) -> None:
        self.cols = cols
        self.means_: dict[str, float] = {}
        self.stds_: dict[str, float] = {}
        self._fitted = False

    def fit(self, train_enriched_df: pd.DataFrame) -> "FoldSynthSegPreprocessor":
        self.means_.clear()
        self.stds_.clear()
        obs_df = train_enriched_df[train_enriched_df.get("has_synthseg_obs", 1) == 1]
        for col in self.cols:
            vals = pd.to_numeric(obs_df[col], errors="coerce").to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            mean = float(np.mean(finite)) if len(finite) > 0 else 0.0
            std = float(np.std(finite)) if len(finite) > 0 else 1.0
            if not np.isfinite(std) or std < 1e-8:
                std = 1.0
            self.means_[col] = mean
            self.stds_[col] = std
        self._fitted = True
        return self

    def transform_dataframe(self, enriched_df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("FoldSynthSegPreprocessor must be fitted on training fold first.")
        out: dict[str, np.ndarray] = {}
        for col in self.cols:
            raw = pd.to_numeric(enriched_df[col], errors="coerce").to_numpy(dtype=np.float64)
            # Unobserved (pre-MRI / clinical-only) rows map to 0.0 (training mean)
            scaled = np.where(np.isfinite(raw), (raw - self.means_[col]) / self.stds_[col], 0.0)
            out[col] = np.clip(scaled, -8.0, 8.0)
        return pd.DataFrame(out, index=enriched_df.index)
