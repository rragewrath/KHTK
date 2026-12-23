"""Paired five-fold GRU survival experiment on the KHTK multimodal timeline."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedShuffleSplit
import torch

from ..dataset import FoldClinicalPreprocessor, FoldMriPreprocessor, load_embeddings_table
from ..metrics import compute_counting_process_cindex
from ..run_phase3_ablation import (
    DEFAULT_EMBEDDINGS, DEFAULT_OUT_DIR, DEFAULT_TIMELINE, _collect_train_mri_vectors,
    _evaluate_predictions,
)
from ..run_synthseg_experiment import DEFAULT_SYNTHSEG_CSV
from ..splits import build_patient_5fold_splits
from ..synthseg_features import load_synthseg_biomarker_table
from . import MODALITIES, FusionGRUSurvivalNet, assemble_fusion_sequences, fit_fusion_synthseg

METHODS = ("mean", "attention")
SEED = 42
FOLDS = 5
MAX_EPOCHS = 80
PATIENCE = 15
MIN_DELTA = 1e-4
MODEL = dict(clin_dim=17, medicalnet_dim=32, synthseg_dim=15, hidden_dim=48, num_heads=4, dropout=0.3)
ADAMW = dict(lr=1e-3, weight_decay=3e-3)
REFERENCE = DEFAULT_OUT_DIR / "patient_5fold_split_multimodal.csv"
RESULTS = DEFAULT_OUT_DIR / "fusion_5fold"


def split_fold(split: pd.DataFrame, fold: int) -> tuple[set, set, set]:
    """Split outer training patients before fitting any preprocessing."""
    outer = split.loc[split.fold != fold].sort_values("RID")
    test = set(split.loc[split.fold == fold, "RID"])
    sampler = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED + fold)
    tr, val = next(sampler.split(outer.RID, outer.patient_event_ad))
    train, valid = set(outer.iloc[tr].RID), set(outer.iloc[val].RID)
    if not test or train & valid or train & test or valid & test or split.RID.duplicated().any():
        raise ValueError("Overlapping or invalid patient partitions.")
    return train, valid, test


def prepare_fold(timeline, split, fold, medicalnet, biomarkers):
    parts = [timeline[timeline.RID.isin(ids)] for ids in split_fold(split, fold)]
    train = parts[0]
    clinical = FoldClinicalPreprocessor(include_mri_time_delta=False).fit(train)
    synthseg = fit_fusion_synthseg(train, biomarkers)
    vectors = _collect_train_mri_vectors(train, medicalnet)
    pca = FoldMriPreprocessor(n_components=MODEL["medicalnet_dim"]).fit(vectors)
    projected = pca.transform_dict(medicalnet)
    return tuple(
        assemble_fusion_sequences(
            part, clinical, medicalnet_lookup=projected, medicalnet_dim=pca.output_dim_,
            synthseg_biomarkers=biomarkers, synthseg_preprocessor=synthseg,
        )
        for part in parts
    )


def fit_model(method, fold, train, val, *, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    """Fit one full-batch Cox model. The held-out fold is never passed here."""
    seed = SEED + fold
    torch.manual_seed(seed)
    model = FusionGRUSurvivalNet(fusion=method, **MODEL)
    optimizer = torch.optim.AdamW(model.parameters(), **ADAMW)
    tr_inputs, val_inputs = train.model_inputs(), val.model_inputs()
    y = val.timeline
    valid = y.valid_mask
    history = []
    best, best_epoch, state = -np.inf, 0, None
    torch.manual_seed(seed)  # pair dropout draws after query initialization
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = train.cox_loss(model(**tr_inputs))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at {fold=} {method=} {epoch=}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        model.eval()
        with torch.inference_mode():
            risk = model(**val_inputs).numpy()[valid]
        score = compute_counting_process_cindex(
            y.t_start[valid], y.t_stop[valid], y.event_interval[valid], risk,
        )
        if not np.isfinite(risk).all() or not np.isfinite(score):
            raise FloatingPointError(f"Invalid validation predictions at {fold=} {method=} {epoch=}")
        history.append(dict(fold=fold, method=method, epoch=epoch, train_cox_loss=loss.item(),
                            validation_td_cindex=score))
        if score > best + MIN_DELTA:
            best, best_epoch, state = score, epoch, copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break
    if state is None:
        raise RuntimeError("No validation checkpoint was selected.")
    model.load_state_dict(state)
    return model.eval(), best_epoch, history


@torch.inference_mode()
def score_test(model, batch):
    inputs = batch.model_inputs()
    risk, weights = model(**inputs, return_weights=True)
    available = torch.stack(
        [inputs[k].bool() for k in ("mask_clin", "mask_medicalnet", "mask_synthseg")], -1
    ) & inputs["valid_mask"].unsqueeze(-1)
    torch.testing.assert_close(weights.sum(-1), available.any(-1).float())
    if not torch.isfinite(risk).all() or weights[~available].ne(0).any():
        raise FloatingPointError("Nonfinite test risk or weight assigned to a missing source.")
    metrics = _evaluate_predictions(batch.timeline, risk.numpy())
    if not np.isfinite(list(metrics.values())).all():
        raise FloatingPointError("Undefined held-out metric.")
    complete = weights[available.all(-1)]
    # Aggregates over visits with all three sources. No patient identifiers.
    stats = dict(n_complete=len(complete))
    for i, source in enumerate(MODALITIES):
        stats[source] = float(complete[:, i].double().mean()) if len(complete) else None
    return metrics, stats, risk.numpy()


def paired_td_bootstrap(y, mean_risk, attention_risk, *, seed, draws=2000):
    """Resample patients within a fold, always pairing the two models' predictions.

    Compress eligible interval comparisons to patient-pair counts. Each repeat of
    a patient retains all their intervals, and a pair has multiplicity n_i * n_j.
    """
    mask = y.valid_mask & (y.t_stop > y.t_start)
    patient = np.nonzero(mask)[0]
    n = len(y.rids)
    start, stop, event = y.t_start[mask], y.t_stop[mask], y.event_interval[mask]
    cases = np.flatnonzero(event == 1)
    times = stop[cases, None]
    left, right = np.nonzero((start < times) & ((stop > times) | ((stop == times) & (event == 0))))
    left = cases[left]
    pairs = patient[left] * n + patient[right]

    def wins(risk):
        r = risk[mask]
        return (r[left] > r[right]).astype(float) + 0.5 * (r[left] == r[right])

    denom = np.bincount(pairs, minlength=n*n).reshape(n, n).astype(float)
    diff = wins(attention_risk) - wins(mean_risk)
    numer = np.bincount(pairs, weights=diff, minlength=n*n).reshape(n, n)
    if not denom.sum():
        raise ValueError("No comparable intervals.")
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1/n), size=draws).astype(float)
    top = ((counts @ numer) * counts).sum(axis=1)
    bottom = ((counts @ denom) * counts).sum(axis=1)
    samples = np.divide(top, bottom, out=np.full(draws, np.nan), where=bottom > 0)
    return float(numer.sum() / denom.sum()), samples


def run(output: Path, checkpoints: Path | None = None):
    started = time.perf_counter()
    torch.set_num_threads(2)
    timeline = pd.read_csv(DEFAULT_TIMELINE, low_memory=False)
    timeline["RID"] = pd.to_numeric(timeline["RID"]).astype(int)
    split, cohort = build_patient_5fold_splits(timeline, n_splits=FOLDS, seed=SEED)
    reference = pd.read_csv(REFERENCE)
    pd.testing.assert_frame_equal(
        split.sort_values("RID").reset_index(drop=True),
        reference.sort_values("RID").reset_index(drop=True), check_dtype=False,
    )
    medicalnet = load_embeddings_table(DEFAULT_EMBEDDINGS)
    biomarkers = load_synthseg_biomarker_table(DEFAULT_SYNTHSEG_CSV)
    files = [DEFAULT_TIMELINE, DEFAULT_EMBEDDINGS, DEFAULT_SYNTHSEG_CSV, REFERENCE]
    protocol = dict(
        cohort=cohort, model=MODEL, optimizer=ADAMW, seed=SEED, fold_seed="42 + fold",
        max_epochs=MAX_EPOCHS, patience=PATIENCE, min_delta=MIN_DELTA, validation_fraction=0.2,
        validation_metric="td_cindex", validation_split="patient_event_ad stratified by RID",
        preprocessing_fit="inner train only", max_grad_norm=2.0, device="cpu", threads=2,
        versions=dict(torch=str(torch.__version__), numpy=np.__version__, pandas=pd.__version__,
                      sklearn=sklearn.__version__),
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    )
    for directory in (output, checkpoints):
        if directory is not None and directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Choose an empty output directory: {directory}")
    output.mkdir(parents=True, exist_ok=True)
    if checkpoints is not None:
        checkpoints.mkdir(parents=True, exist_ok=True)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    rows, histories, complete, boot = [], [], [], []
    tested = set()
    for fold in range(FOLDS):
        train, val, test = prepare_fold(timeline, split, fold, medicalnet, biomarkers)
        if tested.intersection(test.timeline.rids):
            raise ValueError("A participant occurs in more than one held-out fold.")
        tested.update(test.timeline.rids)
        counts = dict(n_train=len(train.timeline.rids), n_val=len(val.timeline.rids),
                      n_test=len(test.timeline.rids), test_events=int(test.timeline.patient_event.sum()))
        print(f"Fold {fold} {counts}", flush=True)
        fitted = {}
        for method in METHODS:
            t0 = time.perf_counter()
            model, epoch, history = fit_model(method, fold, train, val)
            elapsed = time.perf_counter() - t0
            histories.extend(history)
            run_info = dict(best_epoch=epoch, epochs_run=len(history), train_seconds=round(elapsed, 3),
                            best_val_td=history[epoch-1]["validation_td_cindex"])
            fitted[method] = model, run_info
            if checkpoints is not None:
                torch.save(model.state_dict(), checkpoints / f"fold{fold}_{method}.pt")
            print(f"  {method} epoch={epoch}/{len(history)} time={elapsed:.1f}s", flush=True)
        # Both checkpoints are fixed before either model sees the held-out fold.
        risks, td = {}, {}
        for method, (model, run_info) in fitted.items():
            metrics, stats, risks[method] = score_test(model, test)
            td[method] = metrics["td_cindex"]
            rows.append(dict(fold=fold, method=method, **counts, **run_info, **metrics))
            complete.append(dict(fold=fold, method=method, **stats))
            print(f"  {method} test TD C-index={td[method]:.5f}", flush=True)
        delta, samples = paired_td_bootstrap(test.timeline, risks["mean"], risks["attention"],
                                             seed=SEED + 1000 + fold)
        np.testing.assert_allclose(delta, td["attention"] - td["mean"], atol=1e-12)
        boot.append(samples)
        for name, records in (("fold_metrics", rows), ("history", histories), ("complete_weights", complete)):
            pd.DataFrame(records).to_csv(output / f"{name}.csv", index=False)

    if tested != set(split.RID):
        raise ValueError("Incomplete test coverage.")
    samples = np.mean(boot, axis=0)
    if not np.isfinite(samples).all():
        raise ValueError("A bootstrap sample has no comparable pairs.")
    ci = np.quantile(samples, [0.025, 0.975]).tolist()
    table = pd.DataFrame(rows)
    summary = {}
    for key in metrics:
        paired = table.pivot(index="fold", columns="method", values=key)
        diff = paired.attention - paired["mean"]
        summary[key] = {m: dict(mean=float(paired[m].mean()), sd=float(paired[m].std(ddof=0)))
                        for m in METHODS}
        summary[key].update(attention_minus_mean=float(diff.mean()), attention_wins=int((diff > 0).sum()))
    summary["td_cindex"].update(paired_patient_bootstrap_95=ci, draws=len(samples))
    summary["total_seconds"] = round(time.perf_counter() - started, 3)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary["td_cindex"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument("--checkpoint-dir", type=Path, help="Optional private folder for ten state dicts.")
    args = parser.parse_args()
    run(args.output_dir, args.checkpoint_dir)
