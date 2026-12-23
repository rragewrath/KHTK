"""Báo cáo bước 8 từ chỉ số tổng hợp, không dùng dữ liệu từng người."""

import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

from scripts.modeling import fusion_report as plots
from scripts.modeling.run_attention_ablation import EXTENDED_NAMES as NAMES

CONDITIONS = {"mask_clinical": "Che lâm sàng", "mask_mri": "Che MRI", "uniform": "Ép 50/50"}


def plot_distribution(path, context, hist):
    fig = plots._figure("Phân bố trọng số attention", context, 5.1)
    groups = hist.groupby("model", sort=False)
    axes = fig.subplots(1, groups.ngroups, sharey=True, squeeze=False)[0]
    fig.subplots_adjust(left=.09, right=.97, top=.66, bottom=.22, wspace=.17)
    for ax, (method, data) in zip(axes, groups):
        plots._style(ax)
        ax.grid(axis="y", color=plots.GRID)
        ax.set_title(NAMES[method], color=plots.INK, fontsize=12, weight="bold", pad=10)
        for source, color, offset in [("clinical", plots.BLUE, -.021), ("mri", plots.TEAL, .021)]:
            bars = data[data.source == source].groupby("left").fraction.mean()
            ax.bar(bars.index + .05 + offset, bars, width=.04, color=color)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.text(.045, .065, "■  Lâm sàng", color=plots.BLUE, weight="bold")
    fig.text(.2, .065, "■  MRI", color=plots.TEAL, weight="bold")
    fig.text(.31, .065, "Chiều cao là tỷ lệ người trong mỗi khoảng trọng số, trung bình qua các lượt.",
             fontsize=10, color=plots.MUTED)
    fig.savefig(path, dpi=150)


def plot_stability(path, context, stability):
    fig = plots._figure("Độ ổn định thứ hạng giữa các seed", context, 5.2)
    groups = stability.groupby("model", sort=False)
    for x, column, title, color in [
        (.21, "rho_weight", "Trọng số MRI", plots.BLUE),
        (.63, "rho_risk", "Điểm dự báo", plots.TEAL),
    ]:
        ax = fig.add_axes([x, .26, .28, .42])
        plots._style(ax)
        ax.set_title(title, loc="left", color=plots.INK, fontsize=12, weight="bold", pad=12)
        ax.grid(axis="x", color=plots.GRID)
        ax.axvline(0, color=plots.MUTED, lw=1)
        for i, (_, frame) in enumerate(groups):
            vals = frame[column].dropna()
            ax.scatter(vals, np.full(len(vals), i), s=54, alpha=.45, color=color, lw=0)
            if len(vals):
                ax.scatter(vals.mean(), i, marker="D", color=color, edgecolor="white", s=90)
            label = f"{vals.mean():.2f}" if len(vals) else "–"
            ax.text(1.04, i, label, va="center", color=color, weight="bold", transform=ax.get_yaxis_transform())
        ax.set_xticks([-1, -.5, 0, .5, 1])
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(groups.ngroups - .5, -.5)
        ax.set_yticks(range(groups.ngroups), [NAMES[k] for k in groups.groups] if column == "rho_weight" else [])
    fig.text(.045, .085, "Mỗi chấm là hệ số Spearman trung bình giữa các cặp seed trong một fold. "
             "Hình thoi là trung bình các fold.", color=plots.MUTED, fontsize=10)
    fig.savefig(path, dpi=150)


def plot_interventions(path, context, stats):
    fig = plots._figure("Thay đổi hiệu năng khi giữ nguyên mô hình đã học", context, 5.8)
    colors = [plots.BLUE, plots.TEAL, "#a84422"]
    for x, metric, title in [(.21, "c_index_drop", "Mức giảm C-index"),
                              (.62, "ibs_increase", "Mức tăng IBS 0–36 tháng")]:
        ax = fig.add_axes([x, .28, .32, .45])
        plots._style(ax)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color=plots.INK, pad=12)
        ax.grid(axis="x", color=plots.GRID)
        ax.axvline(0, color=plots.MUTED, lw=1)
        table = stats.pivot(index="model", columns="condition", values=metric).loc[stats.model.unique()]
        y = np.arange(len(table))
        for index, (condition, color) in enumerate(zip(CONDITIONS, colors)):
            ax.barh(y + (index - 1) * .22, table[condition], height=.19, color=color)
        ax.invert_yaxis()
        ax.set_yticks(y, [NAMES[k] for k in table.index] if metric == "c_index_drop" else [])
        ax.xaxis.set_major_locator(MaxNLocator(4))
    for x, label, color in zip([.045, .26, .44], CONDITIONS.values(), colors):
        fig.text(x, .135, f"■  {label}", color=color, weight="bold")
    fig.text(.045, .055, "Giá trị dương biểu thị hiệu năng giảm so với dự báo gốc trên cùng người, fold và seed.",
             color=plots.MUTED, fontsize=10)
    fig.savefig(path, dpi=150)


def _fmt(value, spec=".3f"):
    return format(value, spec) if np.isfinite(value) else "–"


def write_report(out, config, tables):
    n_folds, n_seeds = len(config["folds"]), len(config["seeds"])
    context = (f"Validation   /   {n_folds} fold   /   {n_seeds} seed"
               f"   /   {config['n_unique_evaluated']} người khác nhau")
    summary, effects = tables["summary"], tables["intervention_summary"]
    plot_distribution(out / "weight_distribution.png", context, tables["weight_distribution"])
    plot_stability(out / "seed_stability.png", context, tables["stability_by_fold"])
    plot_interventions(out / "interventions.png", context, effects)

    folds = tables["metrics_by_fold"]
    defined = folds.dropna(subset=["rho_risk", "rho_weight"])
    higher = (defined.rho_risk > defined.rho_weight).sum()
    changes = tables["interventions_by_fold"]
    lines = [
        "# Độ ổn định và khả năng giải thích của attention", "", context, "",
        f"{config['n_fits']} lượt huấn luyện. Các phép thay đổi đầu vào và trọng số chỉ áp dụng khi dự báo. "
        "Trong một lượt, cả bốn điều kiện dùng chung tập validation, mạng dự báo và hazard nền học trên train.", "",
        "## Trọng số có ổn định khi đổi seed?", "",
        "| Mô hình | Lâm sàng | MRI | SD trong từng người | Đổi nguồn ưu tiên | ρ trọng số | ρ điểm dự báo |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(f"| {NAMES[row.model]} | {row.clinical_mean:.1%} | {row.mri_mean:.1%} | "
                     f"{row.mean_person_sd * 100:.2f} điểm % | {row.switch_fraction:.1%} | "
                     f"{_fmt(row.rho_weight)} | {_fmt(row.rho_risk)} |")
    lines += [
        "", "Hai cột đầu là trọng số trung bình. Với Residual, hệ số nhân mỗi vector bằng 0,5 cộng trọng số. "
        "SD đo độ lệch chuẩn của trọng số MRI qua seed cho cùng người trong cùng fold, sau đó lấy trung bình. "
        "Đổi nguồn ưu tiên nghĩa là có seed cho MRI trên 50% và seed khác dưới 50%. "
        "Một thay đổi nhỏ quanh 50% cũng có thể làm đổi nguồn.", "",
        "![Phân bố trọng số](weight_distribution.png)", "",
        "ρ là tương quan hạng Spearman giữa hai seed trên cùng những người trong một fold. "
        "Giá trị gần 1 cho thấy thứ hạng ít thay đổi. "
        "Một thứ hạng ổn định vẫn có thể đi kèm thay đổi lớn về giá trị.", "",
        (f"**{higher}/{len(defined)} tổ hợp mô hình và fold** có thứ hạng điểm dự báo ổn định hơn "
         "thứ hạng trọng số MRI." if len(defined) else "Không đủ cặp seed có thứ hạng xác định."), "",
        "![Tương quan giữa các seed](seed_stability.png)", "",
        "## Mô hình nhạy với từng nguồn và trọng số đến đâu?", "",
        "| Mô hình | Điều kiện | C-index | IBS 0–36 | Giảm C-index | Tăng IBS |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        name = NAMES[row.model]
        lines.append(f"| {name} | Gốc | {row.c_index:.4f} | {row.ibs_0_36m:.5f} | – | – |")
        for effect in effects[effects.model == row.model].itertuples():
            group = changes[(changes.model == row.model) & (changes.condition == effect.condition)]
            c_worse = (group.c_index_drop > 1e-9).sum()
            ibs_worse = (group.ibs_increase > 1e-9).sum()
            lines.append(f"| {name} | {CONDITIONS[effect.condition]} | {effect.c_index:.4f} | "
                         f"{effect.ibs_0_36m:.5f} | {effect.c_index_drop:+.4f} ({c_worse}/{n_folds}) | "
                         f"{effect.ibs_increase:+.5f} ({ibs_worse}/{n_folds}) |")
    lines += [
        "", "Hai cột cuối dương khi hiệu năng giảm. Số trong ngoặc đếm các fold có chỉ số xấu đi "
        "sau khi lấy trung bình qua seed. [Xem từng fold](interventions_by_fold.csv).", "",
        "Che một nguồn bằng vector 0 sau chuẩn hóa theo train, "
        "trước encoder, rồi tính lại attention. Vector trung bình có thể khác các đầu vào thường gặp. "
        "Ép 50/50 giữ cả hai nguồn và chỉ đổi phép kết hợp. Với Residual, phép này giữ nguyên hai vector ghép cột.", "",
        "![Độ nhạy](interventions.png)", "",
        "## Nguồn có trọng số lớn hơn có làm thay đổi dự báo nhiều hơn?", "",
        "Độ nhạy của một nguồn là độ thay đổi tuyệt đối của log-risk khi che nguồn đó. "
        "Hai cột ρ theo nguồn so sánh trọng số với độ nhạy tương ứng. "
        "ρ chênh lệch so sánh trọng số MRI với độ nhạy MRI trừ độ nhạy lâm sàng.", "",
        "| Mô hình | ρ lâm sàng | ρ MRI | ρ chênh lệch | Chọn theo trọng số | Luôn chọn lâm sàng | Fold trọng số tốt hơn |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        group = folds[folds.model == row.model].dropna(subset=["agreement", "always_clinical"])
        wins = (group.agreement - group.always_clinical > 1e-9).sum()
        count = f"{wins}/{len(group)}" if len(group) else "–"
        lines.append(f"| {NAMES[row.model]} | {_fmt(row.rho_clinical)} | {_fmt(row.rho_mri)} | "
                     f"{_fmt(row.rho_gap)} | {_fmt(row.agreement, '.1%')} | {_fmt(row.always_clinical, '.1%')} | {count} |")
    lines += [
        "", "Hai tỷ lệ đo độ chính xác khi chọn nguồn gây thay đổi lớn hơn trên cùng các trường hợp không hòa. "
        "Bỏ trường hợp trọng số MRI cách 0,5 hoặc hai độ nhạy cách nhau tối đa 10⁻⁷.", "",
        "## Giới hạn", "",
        "- Đây là độ nhạy của mô hình với phép che đã chọn. Không suy ra quan hệ nhân quả, "
        "tầm quan trọng lâm sàng, vị trí vùng não hay hiệu năng sau khi huấn luyện lại một nguồn.",
        "- Validation được dùng để dừng sớm. Một người có thể xuất hiện trong nhiều fold. "
        "Tập test được giữ riêng.",
        "- Lấy trung bình các seed hoặc cặp seed trong mỗi fold, rồi trung bình đều các fold. "
        "Bỏ qua tương quan không xác định khi một dãy hằng. Dấu – chỉ giá trị không xác định hoặc không áp dụng.",
        "", "[Chỉ số từng lượt](metrics_per_run.csv) · [Cặp seed](seed_pairs.csv) · "
        "[Chỉ số theo fold](metrics_by_fold.csv) · [Thay đổi từng lượt](interventions_per_run.csv) · "
        "[Cấu hình](config.json)", "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
