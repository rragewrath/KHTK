"""Thí nghiệm 2 × 2 cho KL và modality dropout trên cùng ba mô hình của bước 8."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from deepsurv_mlp.fusion.regularization import MASK_SEED_OFFSET, validate_regularization
from scripts.modeling.regularization_report import write_report
from scripts.modeling import run_attention_analysis as previous
from scripts.modeling import run_fusion_experiment as experiment


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare regularized attention on validation.")
    parser.add_argument("--attention-lambda", type=float, default=.1, help="KL coefficient.")
    parser.add_argument("--modality-dropout", type=float, default=.2, help="Total probability of hiding one input.")
    parser.add_argument("--workers", type=int, default=1, help="Number of CPU processes for the four settings.")
    return experiment.parse_args(
        argv, parser=parser, validation_only=True, default_max_epochs=500,
        default_out=ROOT / "results" / "regularized_attention",
    )


def settings(args):
    validate_regularization(args.attention_lambda, args.modality_dropout)
    if not args.attention_lambda or not args.modality_dropout:
        raise ValueError("Both strengths must be positive. The control settings already use zero.")
    if args.workers < 1 or (args.workers > 1 and args.device != "cpu"):
        raise ValueError("Use one worker on GPU and at least one on CPU.")
    return {
        "control": dict(attention_lambda=0., modality_dropout=0.),
        "kl": dict(attention_lambda=args.attention_lambda, modality_dropout=0.),
        "dropout": dict(attention_lambda=0., modality_dropout=args.modality_dropout),
        "combined": dict(attention_lambda=args.attention_lambda, modality_dropout=args.modality_dropout),
    }


def paired_changes(by_fold):
    """Trừ đối chứng cùng kiến trúc và fold sau khi lấy trung bình các seed."""
    keys = ["model", "fold"]
    columns = ["c_index", "ibs_0_36m", "mean_person_sd", "mri_sd", "rho_weight",
               "rho_risk", "switch_fraction", "agreement", "rho_gap"]
    frame = by_fold.set_index(["variant", *keys], verify_integrity=True)[columns]
    control = frame.loc["control"].sort_index()
    parts = []
    for variant in ("kl", "dropout", "combined"):
        current = frame.loc[variant].sort_index()
        if not current.index.equals(control.index):
            raise ValueError("Every setting must match control models and folds.")
        diff = (current - control).add_prefix("delta_")
        parts.append(diff.assign(variant=variant).reset_index())
    changes = pd.concat(parts, ignore_index=True)
    groups = ["model", "variant"]
    summary = changes.groupby(groups, sort=False).mean(numeric_only=True).drop(columns="fold")
    wins = changes.assign(
        sd_lower=changes.delta_mean_person_sd < -1e-9,
        rho_higher=changes.delta_rho_weight > 1e-9,
        rho_defined=changes.delta_rho_weight.notna(),
        c_higher=changes.delta_c_index > 1e-9,
        ibs_lower=changes.delta_ibs_0_36m < -1e-9,
    ).groupby(groups)[["sd_lower", "rho_higher", "rho_defined", "c_higher", "ibs_lower"]].sum()
    return changes, summary.join(wins).reset_index()


def _fit_setting(job):
    args, name, params = job
    if args.workers > 1:
        torch.set_num_threads(1)
    return previous.collect_analysis(args, label=f"[{name}] ", **params)


def run_experiment(args):
    out = previous.check_analysis_args(args)
    variants = settings(args)
    jobs = [(args, name, params) for name, params in variants.items()]
    # Mỗi tiến trình có luồng ngẫu nhiên PyTorch riêng. Chỉ chuyển về số liệu tổng hợp.
    if args.workers == 1:
        results = list(map(_fit_setting, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            results = list(pool.map(_fit_setting, jobs))

    base, first = results[0]
    if any(config != base for config, _ in results):
        raise ValueError("Input files or experiment settings changed across runs.")
    config = dict(base, variants=variants, reference="control",
                  n_fits=sum(cfg["n_fits"] for cfg, _ in results),
                  penalty="mean KL(weights || uniform) over unmasked training rows",
                  modality_dropout="one branch at most per row, equally likely, before encoders",
                  mask_seed_offset=MASK_SEED_OFFSET)
    tables = {
        name: pd.concat([frames[name].assign(variant=variant)
                         for variant, (_, frames) in zip(variants, results)], ignore_index=True)
        for name in first
    }
    tables["paired_by_fold"], tables["paired_summary"] = paired_changes(tables["metrics_by_fold"])
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
    write_report(out, config, tables)
    print(tables["summary"][["model", "variant", "c_index", "ibs_0_36m", "mean_person_sd",
                             "rho_weight"]].to_string(index=False, float_format="%.5f"))
    print(f"Results: {out}")
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    run_experiment(parse_args())
