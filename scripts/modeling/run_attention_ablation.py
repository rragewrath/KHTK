"""Ablation trên validation với năm cách kết hợp, hoặc bảy khi thêm --extended.

Chạy từ gốc dự án bằng python -m scripts.modeling.run_attention_ablation --seeds 5
Kết quả từng lượt chỉ được so sánh với đối chứng có cùng fold và seed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
if not __package__:  # Cho phép chạy trực tiếp từ PyCharm.
    sys.path.insert(0, str(ROOT))

from scripts.modeling import fusion_report as plots
from scripts.modeling import run_fusion_experiment as experiment

NAMES = {
    "mean": "Mean Fusion",
    "global_weighted": "Global Weighted",
    "gated": "Gated Fusion",
    "attention": "Attention Fusion",
    "early": "Early Fusion",
}
REFERENCES = ("mean", "global_weighted", "gated", "early")
PAIRS = [("attention", ref) for ref in REFERENCES] + [
    ("global_weighted", "mean"), ("gated", "global_weighted"),
]
EXTENDED_NAMES = {**NAMES, "additive": "Additive Attention", "residual": "Residual Attention"}
VARIANT_PAIRS = [("additive", "attention"), ("residual", "early"),
                 ("additive", "early"), ("residual", "attention")]
EXTENDED_PAIRS = PAIRS + VARIANT_PAIRS + [
    ("additive", "mean"), ("residual", "mean"), ("residual", "additive"),
]


def paired_deltas(runs, pairs=PAIRS):
    """Hiệu = điểm phương pháp đang xét trừ điểm đối chứng trên cùng fold, seed."""
    scores = runs.set_index(["fold", "seed", "model"], verify_integrity=True)[experiment.SCORES]
    wide = scores.unstack("model")
    methods = {method for pair in pairs for method in pair}
    if set(wide.columns.levels[1]) != methods or not np.isfinite(wide.to_numpy()).all():
        raise ValueError("Every fold and seed must contain scores for all compared methods.")
    parts = []
    for model, reference in pairs:
        delta = wide.xs(model, axis=1, level="model") - wide.xs(reference, axis=1, level="model")
        parts.append(delta.add_prefix("delta_").assign(model=model, reference=reference))
    return pd.concat(parts).reset_index()


def summarize_pairs(deltas):
    keys = ["model", "reference"]
    cols = ["delta_" + key for key in experiment.SCORES]
    by_fold = deltas.groupby(keys + ["fold"], sort=False, as_index=False)[cols].mean()
    by_pair = by_fold.groupby(keys, sort=False)
    summary = by_pair[cols].mean()
    for metric, direction in [("c_index", 1), ("ibs_0_36m", -1)]:
        change = by_fold["delta_" + metric] * direction
        wins = change.gt(1e-12)
        ties = change.abs().le(1e-12)
        counts = by_fold.assign(wins=wins, ties=ties).groupby(keys)[["wins", "ties"]].sum()
        summary[metric + "_wins"] = counts.wins
        summary[metric + "_ties"] = counts.ties
        summary[metric + "_losses"] = by_pair.size() - counts.wins - counts.ties
    return by_fold, summary.reset_index()


def plot_deltas(path, by_fold, context, *, extended=False):
    comparisons = VARIANT_PAIRS if extended else [("attention", ref) for ref in REFERENCES]
    table = by_fold.pivot(index=["model", "reference"], columns="fold",
                          values="delta_c_index").loc[comparisons]
    short = {"attention": "Attention", "additive": "Additive", "residual": "Residual",
             "early": "Early", "gated": "Gated", "global_weighted": "Global", "mean": "Mean"}
    rows = [f"{short[model]} − {short[ref]}" for model, ref in comparisons]
    labels = [f"Fold {f}" for f in table.columns] + ["Trung bình"]
    table["mean"] = table.mean(axis=1)
    values = table.to_numpy()
    limit = max(np.abs(values).max(), .0001)
    fig = plots._figure("Chênh lệch C-index theo cặp", context, 5)
    ax = fig.add_axes([.235, .23, .72, .47])
    plots._style(ax)
    cmap = LinearSegmentedColormap.from_list("delta", ["#a84422", "#f1f4f7", plots.TEAL])
    ax.imshow(values, aspect="auto", cmap=cmap, vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(labels)), labels)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), rows)
    ax.axvline(len(labels) - 1.5, color="white", linewidth=4)
    for (i, j), value in np.ndenumerate(values):
        color = "white" if abs(value) > .62 * limit else plots.INK
        label = "0.0000" if abs(value) < .00005 else f"{value:+.4f}"
        ax.text(j, i, label, ha="center", va="center", color=color,
                fontsize=11, weight="bold" if j == len(labels) - 1 else "normal")
    fig.text(.045, .115, "Mỗi ô lấy C-index của phương pháp đứng trước trừ phương pháp đứng sau, trung bình theo seed.",
             color=plots.MUTED, fontsize=10)
    fig.text(.045, .052, "Dương     Phương pháp đầu cao hơn", color=plots.TEAL, weight="bold")
    fig.text(.50, .052, "Âm     Phương pháp đầu thấp hơn", color="#a84422", weight="bold")
    fig.savefig(path, dpi=150)


def write_ablation_report(out, config, summary, by_fold, history, weights, runs):
    extended = "additive" in config["models"]
    names = EXTENDED_NAMES if extended else NAMES
    deltas = paired_deltas(runs, EXTENDED_PAIRS if extended else PAIRS)
    fold_deltas, pairs = summarize_pairs(deltas)
    for name, frame in [("paired_deltas", deltas), ("paired_by_fold", fold_deltas),
                        ("paired_summary", pairs)]:
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")

    context = (f"Validation   /   {len(config['folds'])} fold   /   {len(config['seeds'])} seed"
               f"   /   {config['n_unique_evaluated']} người khác nhau")
    plots._performance(out / "performance.png", by_fold, context, names)
    plots._learning(out / "learning_curves.png", history, context, names)
    plot_deltas(out / "attention_deltas.png", fold_deltas, context, extended=extended)

    dim = config["embedding_dim"]
    weight_means = weights.groupby("model")[["mri_mean", "mri_sd"]].mean()
    title = ("# So sánh Additive Attention và Residual Attention" if extended else
             "# Học trọng số riêng từng người có cải thiện dự báo?")
    lines = [title, "", context, ""]
    indexed = pairs.set_index(["model", "reference"])
    for model, ref in (VARIANT_PAIRS[:2] if extended else [("attention", "mean")]):
        contrast = indexed.loc[(model, ref)]
        lines.append(f"- **{names[model]} so với {names[ref]}** có Δ C-index "
                     f"{contrast.delta_c_index:+.4f} và Δ IBS {contrast.delta_ibs_0_36m:+.5f}.")
    joined = "Early Fusion và Residual Attention" if extended else "Early Fusion"
    lines += [
        "", "C-index cao hơn cho thấy xếp hạng tốt hơn. IBS thấp hơn cho thấy sai số dự báo nhỏ hơn.", "",
        f"{len(runs)} lượt huấn luyện dùng cùng phân hoạch, PCA {config['n_components']} thành phần "
        f"và encoder {dim} chiều cho mỗi nhánh. {joined} trả về {2*dim} chiều. "
        f"Các phương pháp còn lại trả về {dim} chiều.", "",
        "| Phương pháp | C-index ↑ | Brier 12 tháng ↓ | 24 tháng ↓ | 36 tháng ↓ | IBS 0–36 ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(f"| {names[row.model]} | {row.c_index:.4f} | {row.brier_12m:.4f} | "
                     f"{row.brier_24m:.4f} | {row.brier_36m:.4f} | {row.ibs_0_36m:.5f} |")
    lines += ["", "![Hiệu năng theo fold](performance.png)", "", "## So sánh theo cặp", "",
              "Mỗi chênh lệch lấy điểm của phương pháp đang xét trừ điểm đối chứng trên cùng fold và seed. "
              "C-index tăng và IBS giảm là cải thiện. Số fold tốt hơn được tính sau khi lấy trung bình các seed.", "",
              "| Phương pháp | Đối chứng | Δ C-index | Fold C-index cao hơn | Δ IBS | Fold IBS thấp hơn |",
              "|---|---|---:|---:|---:|---:|"]
    n = len(config["folds"])
    for row in pairs.itertuples():
        lines.append(f"| {names[row.model]} | {names[row.reference]} | {row.delta_c_index:+.4f} | "
                     f"{row.c_index_wins}/{n} | {row.delta_ibs_0_36m:+.5f} | {row.ibs_0_36m_wins}/{n} |")
    lines += ["", "![Attention so với đối chứng](attention_deltas.png)", "",
              "## Trọng số của nhánh MRI", "",
              "Mean Fusion chia đều. Global Weighted học một tỷ lệ chung trong mỗi lượt. "
              "Gated và Attention cho phép tỷ lệ thay đổi giữa những người trong cùng lượt.", "",
              "| Phương pháp | Trung bình | Độ lệch chuẩn giữa người trong mỗi lượt |",
              "|---|---:|---:|"]
    for method in names:
        if method == "early":
            continue
        stats = weight_means.loc[method]
        lines.append(f"| {names[method]} | {stats.mri_mean:.1%} | {100*stats.mri_sd:.2f} điểm % |")
    if extended:
        lines += ["", "Với Residual Attention, bảng ghi trọng số softmax w trước khi cộng đường tắt. "
                  "Mỗi vector được nhân với 0,5 + w rồi ghép cột. Khi chia đều, đầu ra trùng với Early Fusion."]
    limit = config["training"]["max_epochs"]
    lines += ["", "Hai cột thống kê đều được lấy trung bình qua các lượt. Trọng số phản ánh cách kết hợp "
              "hai nhánh, không xác định mức độ quan trọng lâm sàng.", "",
              "## Giới hạn", "",
              f"Có {(runs.best_epoch == limit).sum()}/{len(runs)} lượt chọn epoch cuối cùng ({limit}). "
              "Validation được dùng để dừng sớm và có thể lặp người giữa các fold. "
              "Kết quả chỉ dùng cho phát triển mô hình. Tập test được giữ riêng.", "",
              "![Quá trình học](learning_curves.png)", "",
              "[Điểm từng lượt](metrics_per_run.csv) · [Chênh lệch từng cặp](paired_deltas.csv) · "
              "[Tổng hợp theo cặp](paired_summary.csv) · [Trọng số](fusion_weights.csv) · "
              "[Cấu hình](config.json)", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare fusion methods on validation with paired folds and seeds.")
    parser.add_argument("--extended", action="store_true",
                        help="Include additive and residual attention in the comparison.")
    return experiment.parse_args(
        argv, parser=parser, validation_only=True, default_out=ROOT / "results" / "attention_ablation",
    )


def run_ablation(args):
    if args.evaluate != "validation":
        raise ValueError("Attention ablation uses validation only.")
    names = EXTENDED_NAMES if args.extended else NAMES
    return experiment.run_experiment(args, models=tuple(names), reference="mean",
                                     report=write_ablation_report)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run_ablation(parse_args())
