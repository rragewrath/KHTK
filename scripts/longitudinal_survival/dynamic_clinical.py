"""Causal Dynamic Clinical Trajectory Features, Breslow Calibration, and IPCW Brier/IBS."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

CURRENT_CLIN_COLS: tuple[str, ...] = (
    "MMSCORE",
    "TOTAL13",
    "TOTSCORE",
    "CDRSB",
    "CDGLOBAL",
    "FAQTOTAL",
)
DEMO_COLS: tuple[str, ...] = (
    "age_at_mci_baseline",
    "sex",
    "education_years",
)
DYNAMIC_TRAJECTORY_COLS: tuple[str, ...] = (
    "mmse_delta_bl",
    "adas13_delta_bl",
    "cdrsb_delta_bl",
    "faq_delta_bl",
    "mmse_slope_yr",
    "adas13_slope_yr",
    "cdrsb_slope_yr",
    "faq_slope_yr",
    "mmse_running_min",
    "adas13_running_max",
    "cdrsb_running_max",
    "faq_running_max",
)
ALL_ENGINEERED_CLIN_COLS: tuple[str, ...] = (
    CURRENT_CLIN_COLS + DEMO_COLS + DYNAMIC_TRAJECTORY_COLS
)

_TRAJ_SPECS: tuple[tuple[str, str, str], ...] = (
    ("MMSCORE", "mmse", "min"),
    ("TOTAL13", "adas13", "max"),
    ("CDRSB", "cdrsb", "max"),
    ("FAQTOTAL", "faq", "max"),
)


def build_causal_dynamic_clinical_features(timeline_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal longitudinal clinical trajectory features per event.

    At every visit k (time t_k), uses ONLY observations at visits <= k:
      - LOCF current scores for all 6 clinical tests
      - Cumulative change from baseline (score(t_k) - score(t_first))
      - Annualized causal decline slope ((score(t_k) - score(t_prev)) / max(dt_yr, 0.25))
      - Running worst severity so far (min for MMSE; max for ADAS13, CDRSB, FAQ)
    """
    df = timeline_df.sort_values(["RID", "event_order"]).reset_index(drop=True).copy()
    n = len(df)

    # Pre-allocate output arrays
    out_current = {c: np.full(n, np.nan, dtype=np.float64) for c in CURRENT_CLIN_COLS}
    out_traj = {c: np.full(n, np.nan, dtype=np.float64) for c in DYNAMIC_TRAJECTORY_COLS}

    for _, grp in df.groupby("RID", sort=True):
        idxs = grp.index.to_numpy()

        # Causal LOCF for all 6 current clinical scores
        for c in CURRENT_CLIN_COLS:
            last_v = np.nan
            for idx in idxs:
                raw = pd.to_numeric(df.at[idx, c], errors="coerce")
                if pd.notna(raw) and np.isfinite(float(raw)):
                    last_v = float(raw)
                out_current[c][idx] = last_v

        # Causal trajectory stats for the 4 core cognitive/functional scores
        for raw_col, prefix, worst_mode in _TRAJ_SPECS:
            first_v = np.nan
            prev_v = np.nan
            prev_t = np.nan
            worst_v = np.nan
            last_delta = 0.0
            last_slope = 0.0

            for idx in idxs:
                t_cur = float(pd.to_numeric(df.at[idx, "months_from_first_mci"], errors="coerce") or 0.0)
                raw = pd.to_numeric(df.at[idx, raw_col], errors="coerce")
                if pd.notna(raw) and np.isfinite(float(raw)):
                    val = float(raw)
                    if not np.isfinite(first_v):
                        first_v = val
                        worst_v = val
                        last_delta = 0.0
                        last_slope = 0.0
                    else:
                        last_delta = val - first_v
                        dt_yr = max((t_cur - prev_t) / 12.0, 0.25)
                        last_slope = float(np.clip((val - prev_v) / dt_yr, -30.0, 30.0))
                        worst_v = min(worst_v, val) if worst_mode == "min" else max(worst_v, val)
                    prev_v = val
                    prev_t = t_cur

                out_traj[f"{prefix}_delta_bl"][idx] = last_delta if np.isfinite(first_v) else 0.0
                out_traj[f"{prefix}_slope_yr"][idx] = last_slope if np.isfinite(first_v) else 0.0
                out_traj[f"{prefix}_running_{worst_mode}"][idx] = worst_v

    for c in CURRENT_CLIN_COLS:
        df[f"{c}_locf"] = out_current[c]
    for c in DYNAMIC_TRAJECTORY_COLS:
        df[c] = out_traj[c]
    return df


class FoldDynamicClinicalPreprocessor:
    """Train-fold-only median imputation and Z-score scaling for dynamic clinical features."""

    def __init__(self, feature_cols: tuple[str, ...] = ALL_ENGINEERED_CLIN_COLS) -> None:
        self.feature_cols = feature_cols
        self.medians_: dict[str, float] = {}
        self.means_: dict[str, float] = {}
        self.stds_: dict[str, float] = {}
        self._fitted = False

    def _resolve_series(self, df: pd.DataFrame, col: str) -> np.ndarray:
        src_col = f"{col}_locf" if (col in CURRENT_CLIN_COLS and f"{col}_locf" in df.columns) else col
        return pd.to_numeric(df[src_col], errors="coerce").to_numpy(dtype=np.float64)

    def fit(self, train_df: pd.DataFrame) -> "FoldDynamicClinicalPreprocessor":
        self.medians_.clear()
        self.means_.clear()
        self.stds_.clear()
        for col in self.feature_cols:
            vals = self._resolve_series(train_df, col)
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
        self._fitted = True
        return self

    def transform_dataframe(self, df: pd.DataFrame, cols: tuple[str, ...] | None = None) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("FoldDynamicClinicalPreprocessor must be fitted first.")
        use_cols = cols if cols is not None else self.feature_cols
        out: dict[str, np.ndarray] = {}
        for col in use_cols:
            raw = self._resolve_series(df, col)
            filled = np.where(np.isfinite(raw), raw, self.medians_[col])
            scaled = (filled - self.means_[col]) / self.stds_[col]
            out[col] = np.clip(scaled, -8.0, 8.0)
        return pd.DataFrame(out, index=df.index)

    def transform_neural_matrix(self, df: pd.DataFrame) -> np.ndarray:
        scaled_df = self.transform_dataframe(df)
        parts = [scaled_df.to_numpy(dtype=np.float32)]
        # Add missingness flags for raw dynamic scores + log1p clinical time
        for col in CURRENT_CLIN_COLS:
            raw = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            parts.append((~np.isfinite(raw)).astype(np.float32)[:, None])
        for tcol in ("months_from_first_mci", "delta_t_clin_months"):
            raw = pd.to_numeric(df[tcol], errors="coerce").to_numpy(dtype=np.float64) if tcol in df.columns else np.zeros(len(df))
            clipped = np.where(np.isfinite(raw) & (raw >= 0.0), raw, 0.0)
            parts.append(np.log1p(clipped).astype(np.float32)[:, None])
        return np.hstack(parts).astype(np.float32)


def estimate_breslow_survival_probs(
    *,
    train_times: np.ndarray,
    train_events: np.ndarray,
    train_risks: np.ndarray,
    eval_risks: np.ndarray,
    horizons: list[float],
) -> np.ndarray:
    """Estimate calibrated survival probabilities S(h | risk) via training-fold Breslow H0(t)."""
    tr_t = np.asarray(train_times, dtype=np.float64)
    tr_e = np.asarray(train_events, dtype=np.int32)
    tr_r = np.clip(np.asarray(train_risks, dtype=np.float64), -20.0, 20.0)
    ev_r = np.clip(np.asarray(eval_risks, dtype=np.float64), -20.0, 20.0)

    # Center risks on training mean for numerical stability
    r_shift = float(np.mean(tr_r)) if len(tr_r) > 0 else 0.0
    tr_exp = np.exp(tr_r - r_shift)
    ev_exp = np.exp(ev_r - r_shift)

    event_times = np.sort(np.unique(tr_t[tr_e == 1]))
    h0_increments = []
    for t_val in event_times:
        d_i = float(np.sum((tr_t == t_val) & (tr_e == 1)))
        denom = float(np.sum(tr_exp[tr_t >= t_val]))
        h0_increments.append(d_i / denom if denom > 1e-12 else 0.0)
    cum_h0 = np.cumsum(h0_increments) if h0_increments else np.array([], dtype=np.float64)

    probs = np.ones((len(ev_exp), len(horizons)), dtype=np.float64)
    for h_idx, h in enumerate(horizons):
        if len(event_times) == 0:
            h0_at_h = 0.0
        else:
            pos = int(np.searchsorted(event_times, float(h), side="right")) - 1
            h0_at_h = float(cum_h0[pos]) if pos >= 0 else 0.0
        probs[:, h_idx] = np.clip(np.exp(-h0_at_h * ev_exp), 0.0, 1.0)
    return probs


def compute_landmark_brier_and_ibs(
    *,
    train_times: np.ndarray,
    train_events: np.ndarray,
    eval_times: np.ndarray,
    eval_events: np.ndarray,
    eval_surv_probs: np.ndarray,
    horizons: list[float],
) -> dict:
    """Compute IPCW time-dependent Brier Score at each horizon and trapezoidal IBS."""
    tr_t = np.asarray(train_times, dtype=np.float64)
    tr_c = 1 - np.asarray(train_events, dtype=np.int32)  # censoring indicator
    ev_t = np.asarray(eval_times, dtype=np.float64)
    ev_e = np.asarray(eval_events, dtype=np.int32)

    km_c = KaplanMeierFitter()
    km_c.fit(tr_t, event_observed=tr_c)

    def _g_surv(t_arr: np.ndarray) -> np.ndarray:
        vals = np.asarray(km_c.survival_function_at_times(t_arr).to_numpy(), dtype=np.float64)
        return np.clip(vals, 0.05, 1.0)

    brier_scores: list[float] = []
    brier_dict: dict[str, float] = {}
    for h_idx, h in enumerate(horizons):
        s_hat = np.asarray(eval_surv_probs[:, h_idx], dtype=np.float64)
        case_mask = (ev_t <= h) & (ev_e == 1)
        ctrl_mask = ev_t > h

        weights = np.zeros(len(ev_t), dtype=np.float64)
        if np.any(case_mask):
            weights[case_mask] = 1.0 / _g_surv(ev_t[case_mask])
        if np.any(ctrl_mask):
            g_h = float(_g_surv(np.array([h]))[0])
            weights[ctrl_mask] = 1.0 / g_h

        y_surv = ctrl_mask.astype(np.float64)  # 1 if event-free past h, 0 if converted <= h
        active = case_mask | ctrl_mask
        if np.any(active) and float(weights[active].sum()) > 0.0:
            bs = float(np.sum(weights[active] * ((y_surv[active] - s_hat[active]) ** 2)) / np.sum(weights[active]))
        else:
            bs = float("nan")
        brier_scores.append(bs)
        brier_dict[f"{int(round(h))}m"] = round(bs, 4) if np.isfinite(bs) else float("nan")

    finite_pairs = [(h, b) for h, b in zip(horizons, brier_scores) if np.isfinite(b)]
    if len(finite_pairs) >= 2:
        hs = np.array([p[0] for p in finite_pairs], dtype=np.float64)
        bs_arr = np.array([p[1] for p in finite_pairs], dtype=np.float64)
        ibs = float(np.trapezoid(bs_arr, hs) / (hs[-1] - hs[0]))
    elif len(finite_pairs) == 1:
        ibs = float(finite_pairs[0][1])
    else:
        ibs = float("nan")

    return {"brier_by_horizon": brier_dict, "ibs": round(ibs, 4) if np.isfinite(ibs) else float("nan")}
