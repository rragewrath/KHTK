"""So sánh hai mô hình đơn nguồn và ba phương pháp fusion trên các fold cố định.

Từ gốc dự án, chạy python -m scripts.modeling.run_fusion_experiment --seeds 5
Mặc định chỉ chấm validation. Mỗi seed thay đổi khởi tạo và dropout, giữ nguyên RID.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

ROOT = Path(__file__).resolve().parents[2]
if not __package__:  # Chạy trực tiếp từ PyCharm.
    sys.path.insert(0, str(ROOT))

from deepsurv_mlp import metrics
from deepsurv_mlp.deepsurv import DeepSurv
from deepsurv_mlp.fusion.inputs import COHORT, MANIFEST, load_fold
from deepsurv_mlp.multimodal_deepsurv import FUSIONS, MultimodalDeepSurv
from scripts.modeling.fusion_report import write_report

# Giữ cố định đối chứng của bước 5 khi thêm các biến thể ablation.
MODELS = ("clinical", "mri", "early", "gated", "attention")
HORIZONS = (12, 24, 36)
GRID = np.arange(37, dtype=float)
SCORES = ["c_index", *(f"brier_{h}m" for h in HORIZONS), "ibs_0_36m"]
TRAINING = dict(hidden=(8,), activation="tanh", dropout=0.1, lr=1e-3,
                weight_decay=1e-3, batch_size=None, monitor="loss")


def fit_model(method, data, seed, args, *, attention_lambda=0., modality_dropout=0.):
    """Cùng cách dừng sớm và cấu hình mạng dự báo cho các mô hình."""
    settings = dict(TRAINING, device=args.device, max_epochs=args.max_epochs,
                    patience=args.patience)
    if method in FUSIONS:
        settings.update(embedding_dim=args.embedding_dim, attention_lambda=attention_lambda,
                        modality_dropout=modality_dropout)
    return fit_configured(method, data.train, data.validation, seed, settings)


def fit_configured(method, tr, va, seed, settings):
    """Fit từ các tham số tường minh, chỉ nhận train và validation."""
    if method in FUSIONS:
        model = MultimodalDeepSurv(method, seed=seed, **settings)
        return model.fit(tr, va)
    model = DeepSurv(seed=seed, **settings)
    return model.fit(getattr(tr, method), tr.time, tr.event,
                     getattr(va, method), va.time, va.event)


def score_predictions(train, target, risk, survival):
    """IPCW lấy phân phối kiểm duyệt từ train. IBS dùng lưới tháng 0 đến 36."""
    if risk.shape != target.time.shape or survival.shape != (len(risk), len(GRID)):
        raise ValueError("Predictions must align with the evaluation rows and monthly grid.")
    if not np.isfinite(risk).all() or not np.isfinite(survival).all():
        raise ValueError("Non-finite predictions.")
    if (survival < 0).any() or (survival > 1).any() or (np.diff(survival, axis=1) > 1e-6).any():
        raise ValueError("Invalid survival curves.")
    times, g = metrics.kaplan_meier(train.time, 1 - train.event)
    if (min(train.time.max(), target.time.max()) <= GRID[-1]
            or metrics.step_eval(times, g, GRID[-1]) <= 0):
        raise ValueError("Insufficient follow-up to estimate the full 0-36 month interval.")
    c = metrics.concordance_index(target.time, target.event, risk)
    if not np.isfinite(c):
        raise ValueError("No comparable survival pairs for the C-index.")
    cohorts = (train.time, train.event, target.time, target.event)
    scores = {"c_index": c}
    for h in HORIZONS:
        scores[f"brier_{h}m"] = metrics.brier_score(*cohorts, survival[:, h], h)
    scores["ibs_0_36m"] = metrics.integrated_brier(*cohorts, survival, GRID)
    return scores


def summarize_weights(weights):
    """Tổng hợp theo lượt chạy, cột 0 là lâm sàng và cột 1 là MRI."""
    if (weights.ndim != 2 or weights.shape[1] != 2 or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.allclose(weights.sum(axis=1), 1, atol=1e-6)):
        raise ValueError("Invalid modality weights.")
    mri = weights[:, 1].astype(float)
    return dict(clinical_mean=float(weights[:, 0].mean()), mri_mean=mri.mean(), mri_sd=mri.std(),
                mri_q25=np.quantile(mri, 0.25), mri_median=np.median(mri),
                mri_q75=np.quantile(mri, 0.75), fraction_mri_over_half=(mri > .5).mean())


def summarize_runs(runs, reference="clinical"):
    """Lấy trung bình các seed trong từng fold, sau đó cho mỗi fold trọng số bằng nhau."""
    by_fold = runs.groupby(["model", "fold"], sort=False, as_index=False)[SCORES].mean()
    by_seed = runs.groupby(["model", "seed"], sort=False, as_index=False)[SCORES].mean()
    baseline = by_fold[by_fold.model == reference].set_index("fold")
    for col in ("c_index", "ibs_0_36m"):
        by_fold[f"{col}_vs_{reference}"] = by_fold[col] - by_fold.fold.map(baseline[col])
    grouped = by_fold.groupby("model", sort=False)
    summary = grouped[SCORES].mean().join(grouped[SCORES].std().add_suffix("_fold_sd"))
    for col in (f"c_index_vs_{reference}", f"ibs_0_36m_vs_{reference}"):
        summary[col] = grouped[col].mean()
    return by_fold, by_seed, summary.reset_index()


def experiment_config(args, models, reference):
    """Lưu cùng cấu hình và dấu vết đầu vào cho các thí nghiệm fusion."""
    return dict(
        folds=args.folds, seeds=list(range(args.seeds)), models=models, reference=reference,
        evaluation=args.evaluate, n_components=args.n_components,
        embedding_dim=args.embedding_dim, device=args.device, optimizer="Adam",
        training=dict(TRAINING, max_epochs=args.max_epochs, patience=args.patience),
        brier_months=HORIZONS, ibs_grid_months=GRID.tolist(),
        versions=dict(python=sys.version.split()[0], torch=str(torch.__version__),
                      numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__),
        inputs_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (args.cohort, args.manifest)},
    )


def run_experiment(args, *, models=MODELS, reference="clinical", report=None, model_settings=None):
    out = args.out / args.run_name
    if out.exists():
        raise FileExistsError(f"Output already exists. Choose a new --run-name: {out}")
    rows, curves, weights = [], [], []
    unique_eval = set()
    config = experiment_config(args, models, reference)
    if model_settings is not None:
        if set(model_settings) != set(models):
            raise ValueError("Provide settings for every model in the comparison.")
        config["training_by_model"] = model_settings
        config["training"] = {k: v for k, v in model_settings[reference].items()
                              if all(opts.get(k) == v for opts in model_settings.values())}
    for fold in args.folds:
        data = load_fold(fold, n_components=args.n_components, include_test=args.evaluate == "test",
                         cohort_path=args.cohort, manifest_path=args.manifest)
        target = getattr(data, args.evaluate)
        if args.evaluate == "test" and unique_eval.intersection(target.rid):
            raise ValueError("Test sets must be disjoint across folds.")
        unique_eval.update(target.rid)
        for seed in config["seeds"]:
            for method in models:
                if model_settings is None:
                    model = fit_model(method, data, seed, args)
                else:
                    model = fit_configured(method, data.train, data.validation, seed,
                                           model_settings[method])
                x = target if method in FUSIONS else getattr(target, method)
                risk = model.predict_risk(x)
                survival = model.predict_survival(x, GRID)
                scores = score_predictions(data.train, target, risk, survival)
                key = dict(model=method, fold=fold, seed=seed)
                best = model.best_epoch_
                history = model.history_
                rows.append(dict(**key, evaluation=args.evaluate, n_train=len(data.train.rid),
                                 n_eval=len(target.rid), events_eval=int(target.event.sum()),
                                 epochs=len(history["train_loss"]), best_epoch=best + 1,
                                 best_val_loss=history["val_loss"][best], **scores))
                curves.append(pd.DataFrame({**key, "epoch": np.arange(1, len(history["train_loss"]) + 1),
                                            **history}))
                if method in FUSIONS and method != "early":
                    w = model.predict_weights(target)
                    weights.append(dict(**key, evaluation=args.evaluate, **summarize_weights(w)))
        print(f"Fold {fold} complete | {len(rows)} fits", flush=True)

    runs = pd.DataFrame(rows)
    by_fold, by_seed, summary = summarize_runs(runs, reference)
    history = pd.concat(curves, ignore_index=True)
    weight_stats = pd.DataFrame(weights)
    config.update(n_unique_evaluated=len(unique_eval), n_fits=len(runs))
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for name, table in [("metrics_per_run", runs), ("metrics_by_fold", by_fold),
                        ("metrics_by_seed", by_seed), ("metrics_summary", summary),
                        ("learning_curves", history), ("fusion_weights", weight_stats)]:
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
    reporter = write_report if report is None else report
    reporter(out, config, summary, by_fold, history, weight_stats, runs)
    print(f"Evaluation: {args.evaluate} | {len(unique_eval)} distinct participants")
    print(summary[["model", *SCORES]].to_string(index=False, float_format="%.4f"))
    print(f"Results: {out}")
    return out


def parse_args(argv=None, *, default_out=ROOT / "results" / "fusion_experiments",
               description="Compare DeepSurv models on fixed patient folds.", validation_only=False,
               parser=None, default_max_epochs=200):
    p = parser if parser is not None else argparse.ArgumentParser(description=description)
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5], choices=range(1, 6))
    p.add_argument("--seeds", type=int, default=5, help="Number of initializations, starting from 0.")
    if validation_only:
        p.set_defaults(evaluate="validation")
    else:
        p.add_argument("--evaluate", choices=["validation", "test"], default="validation",
                       help="Use test only after the experiment protocol is frozen.")
    p.add_argument("--n-components", type=int, default=5)
    p.add_argument("--embedding-dim", type=int, default=8)
    p.add_argument("--max-epochs", type=int, default=default_max_epochs)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--device", default="cpu")
    p.add_argument("--cohort", type=Path, default=COHORT)
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--out", type=Path, default=default_out)
    p.add_argument("--run-name", default=datetime.now().strftime("fusion_%Y%m%d_%H%M%S"))
    args = p.parse_args(argv)
    if len(set(args.folds)) != len(args.folds):
        p.error("--folds must contain distinct fold numbers")
    if min(args.seeds, args.max_epochs, args.patience, args.embedding_dim, args.n_components) < 1:
        p.error("Counts and dimensions must be positive")
    if not args.run_name or args.run_name in (".", "..") or Path(args.run_name).name != args.run_name:
        p.error("--run-name must be a single directory name")
    return args


if __name__ == "__main__":
    torch.set_num_threads(1)
    run_experiment(parse_args())
