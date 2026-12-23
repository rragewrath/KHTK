"""Exploratory clinical GRU on the same participant folds as the 12-month Cox model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from scripts.audit_longitudinal_timeline import CLINICAL_FIELDS
from scripts.run_clinical_landmark import DEFAULT_OUTPUT, HORIZON, LANDMARK, SEED, landmark_data, summarize_predictions


MONTHS = 12
HIDDEN = 8
EPOCHS = 40


def sequences_for(data, timeline):
    available = timeline[timeline["t_start_day"].le(LANDMARK)].dropna(subset=list(CLINICAL_FIELDS), how="all")
    grouped = {rid: group for rid, group in available.groupby("RID", sort=False)}
    sequences = []
    for row in data.to_dict("records"):
        group = grouped.get(row["RID"])
        baseline = np.array([row[f"baseline_{field}"] for field in CLINICAL_FIELDS], dtype=float)
        days = np.array([0.0])
        values = baseline[None, :]
        if group is not None:
            post = group[group["t_start_day"].gt(0)].sort_values("t_start_day")
            values = np.concatenate([values, post[list(CLINICAL_FIELDS)].to_numpy(dtype=float)])
            days = np.r_[days, post["t_start_day"].to_numpy(dtype=float)]
        times = np.c_[days / HORIZON, np.diff(days, prepend=0) / HORIZON]
        sequences.append((values, times))
    return sequences


def outcome_bins(time, status):
    edges = np.arange(1, MONTHS + 1) * HORIZON / MONTHS
    target = np.where(time[:, None] >= edges, 0, -100)
    events = np.flatnonzero((status != 0) & (time <= HORIZON))
    bins = np.searchsorted(edges, time[events], side="left")
    target[events, bins] = status[events]
    return torch.tensor(target, dtype=torch.long)


class ClinicalGRU(nn.Module):
    def __init__(self, channels, static_dim, ad_rate, competing_rate):
        super().__init__()
        self.gru = nn.GRU(channels, HIDDEN, batch_first=True)
        self.ad_score = nn.Linear(HIDDEN + static_dim, 1, bias=False)
        self.ad_by_month = nn.Parameter(torch.full((MONTHS,), float(np.log(ad_rate))))
        self.other = nn.Parameter(torch.tensor(float(np.log(competing_rate)), dtype=torch.float32))

    def forward(self, values, lengths, static):
        hidden, _ = self.gru(values)
        last = hidden[torch.arange(len(values)), lengths - 1]
        ad = self.ad_score(torch.cat([last, static], dim=1)) + self.ad_by_month
        return torch.stack([torch.zeros_like(ad), ad, self.other.expand_as(ad)], dim=-1)


def fit_predict(data, seq, train, test, time, status, fold):
    observed = np.concatenate([seq[i][0] for i in train])
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(observed)
    scaler = StandardScaler().fit(imputer.transform(observed))
    static = data[["AGE", "SEX", "EDU"]]
    static_imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(static.iloc[train])
    filled = np.c_[static_imputer.transform(static), static.isna().to_numpy()]
    static_scaler = StandardScaler().fit(filled[train])

    def arrays(indices):
        values = []
        for i in indices:
            scores, times = seq[i]
            scaled = scaler.transform(imputer.transform(scores))
            scaled[np.isnan(scores)] = 0
            values.append(torch.tensor(np.c_[scaled, np.isnan(scores), times], dtype=torch.float32))
        lengths = torch.tensor([len(x) for x in values])
        padded = nn.utils.rnn.pad_sequence(values, batch_first=True)
        return padded, lengths, torch.tensor(static_scaler.transform(filled[indices]), dtype=torch.float32)

    training = arrays(train)
    testing = arrays(test)
    target = outcome_bins(time[train], status[train])
    exposure = int(target.ne(-100).sum())
    torch.manual_seed(SEED + fold)
    net = ClinicalGRU(training[0].shape[-1], training[2].shape[-1],
                      (int(target.eq(1).sum()) + 0.5) / exposure,
                      (int(target.eq(2).sum()) + 0.5) / exposure)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.02)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(train)).split(64):
            optimizer.zero_grad()
            logits = net(*(tensor[batch] for tensor in training))
            loss = F.cross_entropy(logits.transpose(1, 2), target[batch], ignore_index=-100)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite GRU loss")
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
    with torch.no_grad():
        probability = torch.softmax(net(*testing), dim=-1)
        survival_before = F.pad(torch.cumprod(probability[:, :-1, 0], dim=1), (1, 0), value=1)
        return (survival_before * probability[:, :, 1]).sum(dim=1).numpy()


def run(directory):
    torch.set_num_threads(1)
    clinical, info = landmark_data(directory)
    reference = pd.read_csv(directory / "clinical_oof_predictions.csv", dtype={"RID": str})
    data = clinical.merge(reference[["RID", "fold", "trends", "ipcw"]], on="RID", validate="one_to_one")
    if len(data) != len(clinical) or len(data) != len(reference):
        raise ValueError("GRU participants must equal those in the Cox reference")
    timeline = pd.read_csv(directory / "audited_timeline.csv", dtype={"RID": str})
    sequences = sequences_for(data, timeline)
    time, status, folds = (data[col].to_numpy() for col in ("residual_day", "status", "fold"))
    prediction = pd.DataFrame({"clinical_cox": data["trends"], "clinical_gru": np.nan})
    fold_summary = []
    for fold in np.unique(folds):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        prediction.loc[test, "clinical_gru"] = fit_predict(data, sequences, train, test, time, status, fold)
        fold_summary.append({"fold": int(fold), "people": len(test), "hidden": HIDDEN, "epochs": EPOCHS})
    return summarize_predictions(
        data, prediction, data["ipcw"].to_numpy(), folds, fold_summary, info, directory / "clinical_gru",
        LANDMARK, [("clinical_gru", "clinical_cox")],
        {"clinical_cox": "Clinical Cox with trends", "clinical_gru": "Clinical GRU"},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    metrics, comparison = run(parser.parse_args().output_dir)
    print(metrics.to_string(index=False))
    print(comparison.to_string(index=False))
