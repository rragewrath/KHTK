"""So sánh embedding 4, 8, 16 chiều của Residual Attention trên validation."""

import json
import sys
from copy import copy
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from deepsurv_mlp.fusion.inputs import load_fold
from scripts.modeling import attention_analysis as analysis
from scripts.modeling import run_fusion_experiment as exp

WIDTHS = (4, 8, 16)
REFERENCE = 8
REGULARIZATION = dict(attention_lambda=.1, modality_dropout=.2)


def parse_args(argv=None):
    return exp.parse_args(argv, validation_only=True, default_max_epochs=500,
                          default_out=ROOT / "results" / "attention_sensitivity",
                          description="Compare Residual Attention at 4, 8 and 16 dimensions.")


def summarize(runs, stability):
    """Ghép cùng fold và seed, lấy trung bình qua seed trước khi so sánh fold."""
    keys = ["fold", "seed"]
    index = runs.set_index([*keys, "width"], verify_integrity=True)
    if set(runs.width) != set(WIDTHS) or not runs.groupby(keys).size().eq(len(WIDTHS)).all():
        raise ValueError("Each fold and seed needs exactly one run per width.")
    paired = index[exp.SCORES].copy()
    for col in ("c_index", "ibs_0_36m"):
        base = index[col].xs(REFERENCE, level="width")
        paired["delta_" + col] = index[col] - base.reindex(index.index.droplevel("width")).to_numpy()
    paired = paired.reset_index()
    by_fold = paired.groupby(["width", "fold"]).mean().drop(columns="seed")
    stats = stability.set_index(["width", "fold"], verify_integrity=True)
    if not by_fold.index.sort_values().equals(stats.index.sort_values()):
        raise ValueError("Missing or unmatched fold stability statistics.")
    by_fold = by_fold.join(stats)
    for col in ("mean_person_sd", "rho_weight"):
        base = by_fold[col].xs(REFERENCE)
        by_fold["delta_" + col] = by_fold[col] - base.reindex(by_fold.index.get_level_values("fold")).to_numpy()
    summary = by_fold.groupby(level="width").mean()
    summary["c_higher_folds"] = (by_fold.delta_c_index > 1e-9).groupby(level="width").sum()
    summary["ibs_lower_folds"] = (by_fold.delta_ibs_0_36m < -1e-9).groupby(level="width").sum()
    return paired, by_fold.reset_index(), summary.reset_index()


def run_sensitivity(args):
    if args.evaluate != "validation" or args.seeds < 2 or args.embedding_dim != REFERENCE:
        raise ValueError("Use validation with at least two seeds and the fixed reference dimension 8.")
    out = args.out / args.run_name
    if out.exists():
        raise FileExistsError(f"Choose a new --run-name. Already exists: {out}")
    config = exp.experiment_config(args, ["residual"], reference=REFERENCE)
    config.pop("embedding_dim")
    config["embedding_dims"] = WIDTHS
    config["training"].update(REGULARIZATION)
    runs, stability, pairs, seen = [], [], [], set()
    for fold in args.folds:
        data = load_fold(fold, n_components=args.n_components, include_test=False,
                         cohort_path=args.cohort, manifest_path=args.manifest)
        val = data.validation
        seen.update(val.rid)
        for width in WIDTHS:
            opts = copy(args)
            opts.embedding_dim = width
            weights, risks = [], []
            for seed in config["seeds"]:
                model = exp.fit_model("residual", data, seed, opts, **REGULARIZATION)
                risk = model.predict_risk(val)
                w = model.predict_weights(val)
                scores = exp.score_predictions(data.train, val, risk, model.predict_survival(val, exp.GRID))
                runs.append(dict(width=width, fold=fold, seed=seed, evaluation="validation",
                                 n_eval=len(val.rid), best_epoch=model.best_epoch_ + 1,
                                 **scores, **exp.summarize_weights(w)))
                weights.append(w[:, 1])
                risks.append(risk)
            stats, seed_pairs = analysis.seed_stability(weights, risks)
            stability.append(dict(width=width, fold=fold, **stats))
            pairs.extend(dict(width=width, fold=fold, **row) for row in seed_pairs)
        print(f"Fold {fold} complete | {len(runs)} fits", flush=True)

    metrics = pd.DataFrame(runs)
    paired, by_fold, summary = summarize(metrics, pd.DataFrame(stability))
    config.update(n_fits=len(runs), n_unique_evaluated=len(seen))
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for name, table in [("metrics_per_run", metrics), ("paired_per_run", paired),
                        ("metrics_by_fold", by_fold), ("summary", summary), ("seed_pairs", pd.DataFrame(pairs))]:
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
    lines = [
        "# Độ nhạy theo số chiều encoder của Residual Attention", "",
        f"Validation trên {len(seen)} người khác nhau, {len(args.folds)} fold và {args.seeds} seed. "
        f"PCA MRI giữ {args.n_components} thành phần. Hệ số KL bằng 0,1 và modality dropout bằng 20%.", "",
        "| D mỗi nhánh | C-index ↑ | IBS ↓ | SD qua seed ↓ | ρ trọng số ↑ | Δ C-index | Δ IBS |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary.itertuples():
        lines.append(f"| {r.width} | {r.c_index:.4f} | {r.ibs_0_36m:.5f} | "
                     f"{100*r.mean_person_sd:.2f} điểm % | {r.rho_weight:.3f} | "
                     f"{r.delta_c_index:+.4f} | {r.delta_ibs_0_36m:+.5f} |")
    lines += ["", "Δ lấy điểm của từng cấu hình trừ mốc 8 chiều trong cùng fold và seed. "
              "Trung bình qua seed rồi trung bình đều qua fold. SD đo dao động trọng số MRI của cùng người. "
              "ρ là tương quan hạng Spearman giữa các cặp seed. Cùng một người có thể xuất hiện trong "
              "validation của nhiều fold. Chưa chấm điểm test.", "",
              "[Từng fold](metrics_by_fold.csv) · [Từng lượt](metrics_per_run.csv) · [Cấu hình](config.json)", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(summary[["width", "c_index", "ibs_0_36m", "mean_person_sd", "rho_weight"]].to_string(index=False))
    print(f"Results: {out}")
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    run_sensitivity(parse_args())
