"""Báo cáo từ các thống kê đã tổng hợp, không nhận dữ liệu từng người."""
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

NAMES = {"clinical": "Lâm sàng", "mri": "MRI", "early": "Early Fusion",
         "gated": "Gated Fusion", "attention": "Attention Fusion"}
INK, MUTED, GRID = "#17324c", "#526a7d", "#dfe7ec"
TEAL, BLUE = "#00786d", "#3154a4"


def _figure(title, subtitle, height):
    fig = Figure(figsize=(12, height), facecolor="white")
    fig.text(.045, 1 - .48 / height, title, fontsize=19, weight="bold", color=INK)
    fig.text(.045, 1 - .83 / height, subtitle, fontsize=11, color=MUTED)
    return fig


def _style(ax):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, labelsize=10, colors=MUTED, pad=7)


def _performance(path, by_fold, context, names=NAMES):
    fig = _figure("So sánh khả năng dự báo", context, 5.4 + .55 * (len(names) - 5))
    for x0, col, title, color in [
        (.19, "c_index", "C-index   ↑   cao hơn tốt hơn", TEAL),
        (.61, "ibs_0_36m", "IBS 0–36 tháng   ↓   thấp hơn tốt hơn", BLUE),
    ]:
        ax = fig.add_axes([x0, .22, .29, .49])
        _style(ax)
        ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold", pad=14)
        ax.grid(axis="x", color=GRID)
        for i, model in enumerate(names):
            values = by_fold.loc[by_fold.model == model, col].to_numpy()
            mean = values.mean()
            ax.hlines(i, values.min(), values.max(), color=color, alpha=.55, linewidth=2)
            ax.scatter(values, np.full(len(values), i), s=43, color=color, alpha=.35, lw=0)
            ax.scatter(mean, i, s=90, color=color, edgecolor="white", marker="D", zorder=3)
            label = f"{mean:.5f}" if col == "ibs_0_36m" else f"{mean:.4f}"
            ax.text(1.04, i, label, transform=ax.get_yaxis_transform(), va="center",
                    weight="bold", color=color, fontsize=11)
        ax.set_ylim(len(names) - .5, -.5)
        ax.set_yticks(range(len(names)), list(names.values()) if col == "c_index" else [])
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=.08)
    fig.text(.045, .06, "Mỗi chấm là trung bình các seed trong một fold. Hình thoi là trung bình các fold.",
             fontsize=10, color=MUTED)
    fig.savefig(path, dpi=155)


def _learning(path, history, context, names=NAMES):
    fig = _figure("Cox loss theo epoch", context, 9.5 + 1.4 * (len(names) - 5))
    axes = fig.subplots(len(names), 2, sharex=True, sharey="col")
    fig.subplots_adjust(left=.215 if len(names) > 5 else .17, right=.955, top=.84, bottom=.11,
                        hspace=.28, wspace=.19)
    for i, (method, name) in enumerate(names.items()):
        subset = history[history.model == method]
        for j, (metric, label, color) in enumerate([("train_loss", "Train", BLUE),
                                                   ("val_loss", "Validation", TEAL)]):
            ax = axes[i, j]
            _style(ax)
            ax.grid(color=GRID, linewidth=.7)
            if i == 0:
                ax.set_title(label, loc="left", fontsize=13, color=color, weight="bold", pad=10)
            if j == 0:
                fig.text(.045, ax.get_position().y0 + ax.get_position().height / 2,
                         name, va="center", fontsize=10, color=INK, weight="bold")
            for _, trace in subset.groupby(["fold", "seed"]):
                ax.plot(trace.epoch, trace[metric], color=color, linewidth=1,
                        alpha=.32 if len(subset) > len(trace) else .9)
            ax.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
    fig.text(.045, .039, "Mỗi đường ứng với một fold và một seed. Hai cột có thang đo riêng. Đường kết thúc khi dừng huấn luyện.",
             fontsize=10, color=MUTED)
    fig.savefig(path, dpi=145)


def _weights(path, stats, context):
    fig = _figure("Trọng số trung bình của hai nguồn dữ liệu", context, 5.2)
    for x0, method in [(.095, "gated"), (.58, "attention")]:
        ax = fig.add_axes([x0, .23, .38, .47])
        _style(ax)
        means = stats[stats.model == method].groupby("fold").mri_mean.mean()
        ax.set_title(NAMES[method], loc="left", fontsize=12, weight="bold", color=INK, pad=12)
        y = np.arange(len(means))
        ax.barh(y, 1 - means, color=BLUE, height=.68)
        ax.barh(y, means, left=1 - means, color=TEAL, height=.68)
        for i, w in enumerate(means):
            for center, value in [((1 - w) / 2, 1 - w), (1 - w / 2, w)]:
                if value >= .16:
                    ax.text(center, i, f"{value:.1%}", color="white", weight="bold",
                            ha="center", va="center")
        ax.set_yticks(y, [f"Fold {f}" for f in means.index])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    fig.text(.095, .06, "■  Lâm sàng", color=BLUE, weight="bold")
    fig.text(.225, .06, "■  MRI", color=TEAL, weight="bold")
    fig.text(.365, .06, "Trọng số mô tả cách mô hình phối hợp hai nguồn.", color=MUTED)
    fig.savefig(path, dpi=155)


def write_report(out: Path, config, summary, by_fold, history, weights, runs):
    split = config["evaluation"]
    context = (f"{split.capitalize()}   /   {len(config['folds'])} fold   /   "
               f"{len(config['seeds'])} seed   /   {config['n_unique_evaluated']} người khác nhau")
    _performance(out / "performance.png", by_fold, context)
    _learning(out / "learning_curves.png", history, context)
    _weights(out / "fusion_weights.png", weights, context)

    note = ("Validation cũng dùng để chọn epoch. Một người có thể xuất hiện trong nhiều tập "
            "validation. Kết quả này phục vụ phát triển mô hình. Lượt chạy không chấm tập test."
            if split == "validation" else
            "Mỗi mô hình chọn epoch trên validation. Điểm test là đánh giá nội bộ theo fold. "
            "Cần tính đến việc cùng một người có thể từng được dùng khi chọn mô hình ở fold khác.")
    lines = ["# DeepSurv kết hợp MRI và dữ liệu lâm sàng", "", context, "",
             f"Đã huấn luyện {config['n_fits']} mô hình. {note}", "",
             "| Mô hình | C-index ↑ | Brier 12 tháng | 24 tháng | 36 tháng | IBS 0–36 ↓ |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        lines.append(f"| {NAMES[row.model]} | {row.c_index:.4f} | {row.brier_12m:.4f} | "
                     f"{row.brier_24m:.4f} | {row.brier_36m:.4f} | {row.ibs_0_36m:.4f} |")
    pivot = by_fold.pivot(index="fold", columns="model", values="c_index")
    difference = pivot["attention"] - pivot["early"]
    limit = config["training"]["max_epochs"]
    at_limit = int((runs.best_epoch == limit).sum())
    means = weights.groupby("model").mri_mean.mean()
    lines.extend(["", "Điểm cao hơn tốt hơn với C-index. Điểm thấp hơn tốt hơn với Brier và IBS. "
                  "Trọng số IPCW dùng phân phối kiểm duyệt ước lượng trên train. IBS tích phân theo tháng.",
                  "", f"Sau khi lấy trung bình theo seed, Attention Fusion có C-index cao hơn "
                  f"Early Fusion ở {(difference > 0).sum()}/{len(difference)} fold. "
                  f"Chênh lệch trung bình (Attention trừ Early) là {difference.mean():+.4f}.",
                  "", "![Điểm theo fold](performance.png)", "",
                  "## Quá trình huấn luyện", "",
                  f"Có {at_limit}/{len(runs)} lượt chọn đúng epoch cuối cùng trong giới hạn "
                  f"{limit} epoch. Mỗi lượt chọn epoch theo Cox loss trên validation.",
                  "", "![Cox loss](learning_curves.png)", "",
                  "## Trọng số kết hợp", "", "![Trọng số](fusion_weights.png)", "",
                  f"Trung bình trên các lượt, trọng số MRI là {means['attention']:.1%} với Attention "
                  f"Fusion và {means['gated']:.1%} với Gated Fusion. "
                  "Trọng số thuộc về hai nguồn đầu vào. Không thể suy ra quan hệ nhân quả "
                  "hoặc xác định vùng não từ các trọng số này.", "",
                  "## Đọc các bảng kết quả", "",
                  "- [Từng lượt](metrics_per_run.csv) ghi seed, fold, epoch tốt nhất và điểm số.",
                  "- [Từng fold](metrics_by_fold.csv) lấy trung bình theo seed. "
                  "[Từng seed](metrics_by_seed.csv) lấy trung bình theo fold.",
                  "- [Tổng hợp](metrics_summary.csv) tính trung bình và độ lệch chuẩn giữa các "
                  "trung bình fold. Các cột `vs_clinical` lấy điểm mô hình trừ điểm lâm sàng. "
                  "Độ lệch chuẩn mô tả dao động giữa các fold.",
                  "- [Cox loss](learning_curves.csv), [trọng số](fusion_weights.csv) "
                  "và [cấu hình](config.json) dùng để kiểm tra lại thí nghiệm.", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
