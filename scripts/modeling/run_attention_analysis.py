"""Chạy từ gốc dự án bằng python -m scripts.modeling.run_attention_analysis."""

import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if not __package__:  # Chạy trực tiếp từ PyCharm.
    sys.path.insert(0, str(ROOT))

from deepsurv_mlp.fusion.inputs import load_fold
from scripts.modeling import attention_analysis as analysis
from scripts.modeling import run_fusion_experiment as experiment
from scripts.modeling.attention_report import write_report


def parse_args(argv=None):
    return experiment.parse_args(
        argv, validation_only=True, default_out=ROOT / "results" / "attention_analysis",
        default_max_epochs=500, description="Analyze attention stability and input sensitivity on validation.",
    )


def summarize(tables):
    """Lấy trung bình seed trong cùng fold, sau đó cho các fold trọng số bằng nhau."""
    by_fold = tables["metrics_per_run"].groupby(["model", "fold"], sort=False)[
        [*experiment.SCORES, "clinical_mean", "mri_mean", "mri_sd", "fraction_mri_over_half",
         "rho_mri", "rho_clinical", "rho_gap", "agreement", "always_clinical"]
    ].mean()
    stability = tables["stability_by_fold"].set_index(["model", "fold"])
    diagnostics = by_fold.join(stability, validate="one_to_one")
    tables["metrics_by_fold"] = diagnostics.reset_index()
    tables["summary"] = diagnostics.drop(columns=["valid_weight_pairs", "valid_risk_pairs"]).groupby(
        level="model", sort=False
    ).mean().reset_index()
    effects = tables["interventions_per_run"].groupby(["model", "condition", "fold"], sort=False)[
        [*experiment.SCORES, "c_index_drop", "ibs_increase", "mean_abs_risk_change"]
    ].mean()
    tables["interventions_by_fold"] = effects.reset_index()
    tables["intervention_summary"] = effects.groupby(
        level=["model", "condition"], sort=False
    ).mean().reset_index()


def check_analysis_args(args):
    if args.evaluate != "validation":
        raise ValueError("Attention analysis uses validation only.")
    if args.seeds < 2:
        raise ValueError("Stability requires at least two seeds.")
    out = args.out / args.run_name
    if out.exists():
        raise FileExistsError(f"Output already exists. Choose a new --run-name: {out}")
    return out


def collect_analysis(args, *, label="", attention_lambda=0., modality_dropout=0.):
    """Đo một cấu hình huấn luyện trên validation. Chỉ trả thống kê tổng hợp."""
    check_analysis_args(args)
    config = experiment.experiment_config(args, analysis.MODELS, reference="full")
    runs, histograms, interventions, stability, seed_pairs = [], [], [], [], []
    unique_eval = set()
    for fold in args.folds:
        data = load_fold(fold, n_components=args.n_components, include_test=False,
                         cohort_path=args.cohort, manifest_path=args.manifest)
        val = data.validation
        unique_eval.update(val.rid)
        for method in analysis.MODELS:
            key = dict(model=method, fold=fold)
            # Dùng cùng tập validation và thứ tự RID cho mọi seed trong fold.
            mri_weights, risks = [], []
            for seed in config["seeds"]:
                model = experiment.fit_model(method, data, seed, args,
                                             attention_lambda=attention_lambda,
                                             modality_dropout=modality_dropout)
                stats, conditions, weights, risk = analysis.analyze_fit(model, data.train, val)
                run = dict(**key, seed=seed)
                runs.append(dict(**run, n_eval=len(val.rid), evaluation="validation", **stats))
                histograms.extend({**run, **row} for row in analysis.distribution(weights))
                interventions.extend({**run, **row} for row in conditions)
                mri_weights.append(weights[:, 1])
                risks.append(risk)
            summary, pairs = analysis.seed_stability(mri_weights, risks)
            stability.append({**key, **summary})
            seed_pairs.extend({**key, **pair} for pair in pairs)
        print(f"{label}Fold {fold} complete | {len(runs)} fits", flush=True)

    tables = {
        "metrics_per_run": pd.DataFrame(runs),
        "weight_distribution": pd.DataFrame(histograms),
        "interventions_per_run": pd.DataFrame(interventions),
        "stability_by_fold": pd.DataFrame(stability),
        "seed_pairs": pd.DataFrame(seed_pairs),
    }
    summarize(tables)
    config.update(n_unique_evaluated=len(unique_eval), n_fits=len(runs),
                  mask="zero after train standardization, before encoders",
                  uniform="equal weights at inference, unchanged baseline hazard")
    return config, tables


def run_analysis(args):
    config, tables = collect_analysis(args)
    out = args.out / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
    write_report(out, config, tables)
    print(tables["summary"][["model", "mri_mean", "mean_person_sd", "rho_weight",
                             "rho_risk", "rho_gap"]].to_string(index=False, float_format="%.4f"))
    print(f"Results: {out}")
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    run_analysis(parse_args())
