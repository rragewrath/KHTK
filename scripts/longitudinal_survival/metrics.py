"""Counting-process Cox loss, time-dependent C-index, and landmark horizon survival metrics."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def counting_process_cox_loss(
    risk: torch.Tensor,
    t_start: torch.Tensor,
    t_stop: torch.Tensor,
    event: torch.Tensor,
) -> torch.Tensor:
    """Exact counting-process Cox partial negative log-likelihood (Breslow).

    For each event interval j with event[j] == 1 at time T_j = t_stop[j],
    the risk set R(T_j) is strictly all intervals i with t_start[i] < T_j <= t_stop[i].
    Zero future-visit / immortal-time leakage by construction.
    """
    risk = risk.reshape(-1)
    t_start = t_start.reshape(-1)
    t_stop = t_stop.reshape(-1)
    event = event.reshape(-1)

    active = t_stop > t_start
    if not bool(active.any()):
        return risk.sum() * 0.0

    risk_a = risk[active]
    ts_a = t_start[active]
    te_a = t_stop[active]
    ev_a = event[active] > 0.5

    event_indices = torch.nonzero(ev_a, as_tuple=False).reshape(-1)
    if event_indices.numel() == 0:
        return risk.sum() * 0.0

    event_times = te_a[event_indices]  # (E,)
    # Risk set matrix M[e, i] = True iff t_start[i] < T_e <= t_stop[i]
    in_risk_set = (ts_a.unsqueeze(0) < event_times.unsqueeze(1)) & (
        event_times.unsqueeze(1) <= te_a.unsqueeze(0)
    )  # (E, N_active)

    # Numerically stable masked logsumexp
    neg_inf = torch.tensor(-1e9, dtype=risk_a.dtype, device=risk_a.device)
    masked_risks = torch.where(in_risk_set, risk_a.unsqueeze(0).expand_as(in_risk_set), neg_inf)
    log_denom = torch.logsumexp(masked_risks, dim=1)
    event_risks = risk_a[event_indices]
    return -(event_risks - log_denom).mean()


def compute_counting_process_cindex(
    t_start: np.ndarray,
    t_stop: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
) -> float:
    """Time-dependent concordance on counting-process intervals.

    At every event interval j (event[j] == 1, T_j = t_stop[j]), compares risk[j]
    against all strictly longer-surviving intervals i active at T_j
    (t_start[i] < T_j < t_stop[i], or t_start[i] < T_j == t_stop[i] and event[i] == 0).
    """
    ts = np.asarray(t_start, dtype=np.float64).reshape(-1)
    te = np.asarray(t_stop, dtype=np.float64).reshape(-1)
    ev = np.asarray(event, dtype=np.int32).reshape(-1)
    rk = np.asarray(risk, dtype=np.float64).reshape(-1)

    valid = (te > ts) & np.isfinite(rk)
    ts, te, ev, rk = ts[valid], te[valid], ev[valid], rk[valid]

    event_idx = np.where(ev == 1)[0]
    if len(event_idx) == 0:
        return float("nan")

    concordant = 0.0
    comparable = 0.0
    for j in event_idx:
        t_j = te[j]
        r_j = rk[j]
        # Strictly still at risk beyond T_j (or censored right at T_j)
        at_risk = (ts < t_j) & ((te > t_j) | ((te == t_j) & (ev == 0)))
        at_risk[j] = False
        if not np.any(at_risk):
            continue
        r_others = rk[at_risk]
        comparable += float(len(r_others))
        concordant += float(np.sum(r_j > r_others)) + 0.5 * float(np.sum(r_j == r_others))

    if comparable <= 0.0:
        return float("nan")
    return float(concordant / comparable)


def compute_harrell_cindex(times: np.ndarray, events: np.ndarray, risks: np.ndarray) -> float:
    """Standard patient-level Harrell's C-index (higher risk = earlier event)."""
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    e = np.asarray(events, dtype=np.int32).reshape(-1)
    r = np.asarray(risks, dtype=np.float64).reshape(-1)
    valid = np.isfinite(t) & np.isfinite(r) & (t > 0.0)
    t, e, r = t[valid], e[valid], r[valid]

    concordant = 0.0
    comparable = 0.0
    for i in range(len(t)):
        if e[i] != 1:
            continue
        mask = (t > t[i]) | ((t == t[i]) & (e == 0))
        mask[i] = False
        if not np.any(mask):
            continue
        r_j = r[mask]
        comparable += float(len(r_j))
        concordant += float(np.sum(r[i] > r_j)) + 0.5 * float(np.sum(r[i] == r_j))

    return float(concordant / comparable) if comparable > 0.0 else float("nan")


def compute_landmark_metrics(
    *,
    patient_times: np.ndarray,
    patient_events: np.ndarray,
    event_months: np.ndarray,
    valid_mask: np.ndarray,
    interval_risks: np.ndarray,
    landmark_month: float,
    horizon_delta_months: float = 24.0,
) -> dict[str, float]:
    """Evaluate causal landmark C-index and binary horizon AUC at landmark L.

    Uses ONLY patients strictly event-free and uncensored at L (patient_time > L)
    and ONLY each patient's latest causal risk prediction with event_month <= L.
    """
    n = len(patient_times)
    rem_times: list[float] = []
    ev_flags: list[int] = []
    lm_risks: list[float] = []

    for i in range(n):
        t_p = float(patient_times[i])
        if t_p <= landmark_month:
            continue
        # Latest event observed at or before landmark_month
        eligible_steps = np.where(valid_mask[i] & (event_months[i] <= landmark_month + 1e-6))[0]
        if len(eligible_steps) == 0:
            continue
        last_step = int(eligible_steps[-1])
        r_val = float(interval_risks[i, last_step])
        if not np.isfinite(r_val):
            continue
        rem_times.append(t_p - landmark_month)
        ev_flags.append(int(patient_events[i]))
        lm_risks.append(r_val)

    rem_arr = np.asarray(rem_times, dtype=np.float64)
    ev_arr = np.asarray(ev_flags, dtype=np.int32)
    rk_arr = np.asarray(lm_risks, dtype=np.float64)

    cindex = compute_harrell_cindex(rem_arr, ev_arr, rk_arr)

    # Horizon binary AUC: positive = converted within (L, L + delta], negative = observed > L + delta
    is_pos = (ev_arr == 1) & (rem_arr <= horizon_delta_months)
    is_neg = rem_arr > horizon_delta_months
    keep = is_pos | is_neg
    if int(is_pos.sum()) >= 1 and int(is_neg.sum()) >= 1:
        auc = float(roc_auc_score(is_pos[keep].astype(int), rk_arr[keep]))
    else:
        auc = float("nan")

    return {
        "n_at_risk": int(len(rem_arr)),
        "cindex": cindex,
        "horizon_auc": auc,
        "n_horizon_pos": int(is_pos.sum()),
        "n_horizon_neg": int(is_neg.sum()),
    }
