"""Evaluate clinical risk predictions 12 months after first MCI with competing risks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.duration.hazard_regression import PHReg

from scripts.audit_longitudinal_timeline import CLINICAL_FIELDS, DEFAULT_OUTPUT


LANDMARK = HORIZON = 365.25
PENALTIES = (0.001, 0.01, 0.1)
SEED = 42


def history_features(rows, field, cutoff, baseline_value, baseline_day):
    values = rows.loc[rows["t_start_day"].le(cutoff), ["t_start_day", field]].dropna()
    history = dict(values.itertuples(index=False, name=None))
    if pd.notna(baseline_value) and pd.notna(baseline_day) and baseline_day <= cutoff:
        history.setdefault(baseline_day, baseline_value)
    ordered = sorted(history.items())
    day, latest = ordered[-1] if ordered else (np.nan, np.nan)
    annual_change = np.nan
    if len(ordered) >= 2:
        previous_day, previous = ordered[-2]
        annual_change = (latest - previous) * HORIZON / (day - previous_day)
    return {
        f"latest_{field}": latest, f"recency_{field}": (cutoff - day) / HORIZON,
        f"annual_change_{field}": annual_change,
    }


def landmark_data(input_dir, landmark=LANDMARK):
    subjects = pd.read_csv(input_dir / "audited_subjects.csv", dtype={"RID": str})
    timeline = pd.read_csv(input_dir / "audited_timeline.csv", dtype={"RID": str})
    eligible = subjects[subjects["duration_day"].gt(landmark)]
    histories = {rid: rows for rid, rows in timeline.groupby("RID", sort=False)}
    rows = []
    for row in eligible.to_dict("records"):
        for field in CLINICAL_FIELDS:
            row.update(history_features(histories[row["RID"]], field, landmark,
                                        row[f"baseline_{field}"], row[f"baseline_day_{field}"]))
        if any(pd.notna(row[f"latest_{field}"]) for field in CLINICAL_FIELDS):
            row["residual_day"] = row["duration_day"] - landmark
            rows.append(row)
    data = pd.DataFrame(rows)
    if data["RID"].duplicated().any():
        raise ValueError("Each participant must have exactly one landmark row")
    return data, {"at_risk": len(eligible), "no_clinical_score_by_landmark": len(eligible) - len(data)}


def censor_weights(train_time, train_status, time, status, horizon):
    censor_days = np.unique(train_time[(train_status == 0) & (train_time <= horizon)])
    at_risk = (train_time[None, :] >= censor_days[:, None]).sum(axis=1)
    censored = ((train_time[None, :] == censor_days[:, None]) & (train_status == 0)).sum(axis=1)
    survival = np.r_[1.0, np.cumprod(1 - censored / at_risk)]
    observed_event = (status != 0) & (time <= horizon)
    past_horizon = time > horizon
    weights = np.zeros(len(time))
    event_survival = survival[np.searchsorted(censor_days, time[observed_event], side="left")]
    horizon_survival = survival[np.searchsorted(censor_days, horizon, side="right")]
    if np.any(event_survival <= 0) or (past_horizon.any() and horizon_survival <= 0):
        raise ValueError("Censoring survival is zero at an evaluation time")
    weights[observed_event] = 1 / event_survival
    weights[past_horizon] = 1 / horizon_survival
    return weights


def ad_hazard(train, time, status, test, grid, penalty):
    event = (status == 1) & (time <= HORIZON)
    if not event.any():
        return np.zeros((len(test), len(grid)))
    followup = np.minimum(time, HORIZON)
    model = PHReg(followup, train, status=event.astype(int), ties="breslow")

    def objective(coefs):
        loss = -model.loglike(coefs) / len(train) + penalty / 2 * np.dot(coefs, coefs)
        gradient = -model.score(coefs) / len(train) + penalty * coefs
        return loss, gradient

    fit = minimize(objective, np.zeros(train.shape[1]), jac=True, method="L-BFGS-B",
                   options={"gtol": 1e-7, "ftol": 1e-12})
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError(f"Alzheimer Cox optimization failed: {fit.message}")
    counts = ((followup[event, None] == grid[None, :])).sum(axis=0)
    risk_sets = (followup[None, :] >= grid[:, None])
    baseline = counts / (risk_sets @ np.exp(train @ fit.x))
    return np.exp(test @ fit.x)[:, None] * baseline[None, :]


def cumulative_incidence(ad_hazard, competing_hazard):
    total = ad_hazard + competing_hazard
    survival_before = np.exp(-(np.cumsum(total, axis=1) - total))
    ad_share = np.divide(ad_hazard, total, out=np.zeros_like(total), where=total > 0)
    return (survival_before * -np.expm1(-total) * ad_share).sum(axis=1)


def predict(train, test, features, time, status, candidates, vectors=None):
    # All transforms are fit within the current training partition.
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_train = train[features]
    x_test = test[features]
    filled_train = np.c_[imputer.fit_transform(x_train), x_train.isna().to_numpy()]
    filled_test = np.c_[imputer.transform(x_test), x_test.isna().to_numpy()]
    pca_inputs = {}
    for components in {components for _, components in candidates}:
        combined_train, combined_test = filled_train, filled_test
        if components:
            pca = PCA(n_components=components, random_state=SEED)
            combined_train = np.c_[filled_train, pca.fit_transform(vectors[train.index])]
            combined_test = np.c_[filled_test, pca.transform(vectors[test.index])]
        scaler = StandardScaler()
        pca_inputs[components] = scaler.fit_transform(combined_train), scaler.transform(combined_test)
    grid = np.unique(time[(status != 0) & (time <= HORIZON)])
    # Sparse competing events support only a common cause-specific hazard.
    competing_counts = ((time[status == 2, None] == grid[None, :])).sum(axis=0)
    at_risk = (time[None, :] >= grid[:, None]).sum(axis=1)
    competing = np.broadcast_to(competing_counts / at_risk, (len(test), len(grid)))
    return np.stack([
        cumulative_incidence(ad_hazard(x_train, time, status, x_test, grid, penalty), competing)
        for penalty, components in candidates
        for x_train, x_test in [pca_inputs[components]]
    ])


def select_candidate(train, features, time, status, stratify, candidates, vectors):
    scores = np.zeros(len(candidates))
    for fit, validate in StratifiedKFold(3, shuffle=True, random_state=SEED).split(train, stratify):
        pred = predict(train.iloc[fit], train.iloc[validate], features, time[fit], status[fit], candidates,
                       vectors)
        weights = censor_weights(time[fit], status[fit], time[validate], status[validate], HORIZON)
        y = (time[validate] <= HORIZON) & (status[validate] == 1)
        scores += ((pred - y) ** 2 * weights).sum(axis=1)
    return candidates[np.argmin(scores)]


def observed_incidence(time, status):
    survival = 1.0
    incidence = 0.0
    for day in np.unique(time[(status != 0) & (time <= HORIZON)]):
        at_risk = np.count_nonzero(time >= day)
        ad = np.count_nonzero((time == day) & (status == 1))
        events = np.count_nonzero((time == day) & (status != 0))
        incidence += survival * ad / at_risk
        survival *= 1 - events / at_risk
    return incidence


def clinical_specifications():
    baseline = ["AGE", "SEX", "EDU", *[f"baseline_{f}" for f in CLINICAL_FIELDS]]
    latest = baseline + [f"{prefix}_{f}" for f in CLINICAL_FIELDS for prefix in ("latest", "recency")]
    trends = latest + [f"annual_change_{f}" for f in CLINICAL_FIELDS]
    return {
        "baseline": baseline, "latest": latest, "trends": trends,
        "baseline_without_cdr": [f for f in baseline if "CDRSB" not in f],
        "latest_without_cdr": [f for f in latest if "CDRSB" not in f],
        "trends_without_cdr": [f for f in trends if "CDRSB" not in f],
        "latest_without_recency": [f for f in latest if not f.startswith("recency_")],
        "trends_without_recency": [f for f in trends if not f.startswith("recency_")],
    }


CLINICAL_COMPARISONS = (
    ("latest", "baseline"), ("trends", "baseline"), ("trends", "latest"),
    ("trends_without_cdr", "baseline_without_cdr"), ("trends_without_cdr", "latest_without_cdr"),
    ("trends_without_recency", "latest_without_recency"),
)
CLINICAL_LABELS = {"baseline": "Baseline scores", "latest": "Latest scores", "trends": "Latest + trends"}


def evaluate(data, input_info, output, *, landmark=LANDMARK, specifications=None, comparisons=None,
             labels=None, vectors=None, components_by_model=None):
    specifications = specifications or clinical_specifications()
    comparisons = comparisons or CLINICAL_COMPARISONS
    labels = labels or CLINICAL_LABELS
    components_by_model = components_by_model or {}
    time, status = data["residual_day"].to_numpy(), data["status"].to_numpy()
    y = (time <= HORIZON) & (status == 1)
    early_censor = (time <= HORIZON) & (status == 0)
    competing = (time <= HORIZON) & (status == 2)
    strata = np.select([y, early_censor], [1, 0], default=3)
    if not y.any() or not (strata == 3).any() or min(np.unique(strata, return_counts=True)[1]) < 5:
        raise ValueError("The planned five folds require sufficient AD events and observed controls")
    prediction = pd.DataFrame(index=data.index, columns=list(specifications), dtype=float)
    weights = np.zeros(len(data))
    fold_number = np.full(len(data), -1)
    fold_summary = []
    for number, (train, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED)
                                             .split(data, strata), start=1):
        fold_number[test] = number
        weights[test] = censor_weights(time[train], status[train], time[test], status[test], HORIZON)
        chosen = {}
        components_chosen = {}
        for name, features in specifications.items():
            candidates = [(penalty, components) for penalty in PENALTIES
                          for components in components_by_model.get(name, [0])]
            fit = select_candidate(data.iloc[train], features, time[train], status[train], strata[train],
                                   candidates, vectors)
            prediction.loc[test, name] = predict(
                data.iloc[train], data.iloc[test], features, time[train], status[train], [fit], vectors,
            )[0]
            chosen[name], components_chosen[name] = fit
        fold_summary.append({"fold": number, "people": len(test), "ad_events": int(y[test].sum()),
                             "competing_events": int(competing[test].sum()), "penalties": chosen,
                             "pca_components": components_chosen})
    return summarize_predictions(data, prediction, weights, fold_number, fold_summary,
                                 input_info, output, landmark, comparisons, labels)


def summarize_predictions(data, prediction, weights, fold_number, fold_summary, input_info, output,
                          landmark, comparisons, labels):
    time, status = data["residual_day"].to_numpy(), data["status"].to_numpy()
    y = (time <= HORIZON) & (status == 1)
    early_censor = (time <= HORIZON) & (status == 0)
    competing = (time <= HORIZON) & (status == 2)
    if not np.isfinite(prediction.to_numpy()).all() or (fold_number < 1).any():
        raise ValueError("Incomplete out-of-fold predictions")
    if not ((prediction >= 0) & (prediction <= 1)).all().all():
        raise ValueError("Predicted cumulative incidences must be in [0,1]")

    errors = (prediction.sub(y, axis=0) ** 2).mul(weights, axis=0)
    incidence = observed_incidence(time, status)
    metrics = pd.DataFrame([
        {"model": name, "brier_ipcw": errors[name].mean(),
         "auc_ipcw": roc_auc_score(y, prediction[name], sample_weight=weights),
         "mean_predicted_risk": prediction[name].mean(), "observed_ad_incidence": incidence}
        for name in prediction
    ])
    paired = []
    rng = np.random.default_rng(SEED)
    bootstrap = rng.integers(len(data), size=(2000, len(data)))
    for model, comparator in comparisons:
        difference = (errors[model] - errors[comparator]).to_numpy()
        low, high = np.quantile(difference[bootstrap].mean(axis=1), [0.025, 0.975])
        paired.append({"model": model, "comparator": comparator, "delta_brier": difference.mean(),
                       "ci_95_low": low, "ci_95_high": high})
    comparisons = pd.DataFrame(paired)

    calibration = []
    for name in labels:
        risk = prediction[name]
        groups = np.array_split(np.argsort(risk.to_numpy(), kind="stable"), 5)
        for group, indices in enumerate(groups, start=1):
            calibration.append({"model": name, "group": group, "n": len(indices),
                                "predicted": risk.iloc[indices].mean(),
                                "observed": observed_incidence(time[indices], status[indices])})
    calibration = pd.DataFrame(calibration)
    summary = {
        **input_info, "people": len(data), "ad_events_12m": int(y.sum()),
        "competing_events_12m": int(competing.sum()),
        "censored_before_12m": int(early_censor.sum()), "observed_past_12m": int((time > HORIZON).sum()),
        "landmark_days": landmark, "horizon_days": HORIZON, "folds": fold_summary,
        "features_missing": {field: int(data[field].isna().sum()) for field in
                             clinical_specifications()["trends"]},
    }
    output.mkdir(parents=True, exist_ok=True)
    prediction.assign(RID=data["RID"], fold=fold_number, residual_day=time, status=status,
                      ipcw=weights).to_csv(output / "clinical_oof_predictions.csv", index=False)
    metrics.to_csv(output / "clinical_metrics.csv", index=False)
    comparisons.to_csv(output / "clinical_paired_brier.csv", index=False)
    calibration.to_csv(output / "clinical_calibration.csv", index=False)
    (output / "clinical_cohort_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(5.4, 5.0), layout="constrained")
    limit = 1.08 * calibration[["predicted", "observed"]].to_numpy().max()
    ax.plot([0, limit], [0, limit], color="0.5", linestyle="--", label="Ideal")
    for model, group in calibration.groupby("model", sort=False):
        ax.plot(group["predicted"], group["observed"], "o-", label=labels[model])
    ax.set(xlabel="Predicted 12-month AD risk", ylabel="Observed 12-month AD incidence",
           xlim=(0, limit), ylim=(0, limit), aspect="equal")
    ax.legend()
    fig.savefig(output / "clinical_calibration.png", dpi=160)
    plt.close(fig)
    return metrics, comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--landmark-months", type=int, choices=(6, 12, 24), default=12)
    args = parser.parse_args()
    landmark = args.landmark_months * HORIZON / 12
    patients, counts = landmark_data(args.output_dir, landmark)
    output = args.output_dir if args.landmark_months == 12 else args.output_dir / f"month_{args.landmark_months}"
    metrics, comparisons = evaluate(patients, counts, output, landmark=landmark)
    print(metrics.to_string(index=False))
    print(comparisons.to_string(index=False))
