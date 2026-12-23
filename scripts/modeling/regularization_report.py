"""Báo cáo so sánh regularization giữa các cấu hình cùng kiến trúc."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from scripts.modeling import fusion_report as plot
from scripts.modeling.run_attention_ablation import EXTENDED_NAMES as NAMES

LABELS = {"control": "Gốc", "kl": "KL", "dropout": "Modality dropout", "combined": "KL + dropout"}


def fmt(value, spec=".3f"):
    return format(value, spec) if np.isfinite(value) else "–"


def plot_changes(path, context, paired):
    metrics = [
        ("delta_mean_person_sd", "SD qua seed ↓\n(điểm %)", -1, 100, "+.2f"),
        ("delta_rho_weight", "ρ trọng số ↑", 1, 1, "+.3f"),
        ("delta_c_index", "C-index ↑", 1, 1, "+.4f"),
        ("delta_ibs_0_36m", "IBS 0–36 tháng ↓", -1, 1, "+.6f"),
    ]
    ordered = [(model, v) for model in paired.model.unique() for v in LABELS if v != "control"]
    values = paired.set_index(["model", "variant"]).loc[ordered]
    raw = values[[key for key, *_ in metrics]].to_numpy()
    scales = np.maximum(np.nan_to_num(np.abs(raw)).max(axis=0), 1e-12)
    colors = raw / scales * [direction for _, _, direction, _, _ in metrics]
    fig = plot._figure("Chênh lệch so với cùng kiến trúc ở cấu hình gốc", context, 7.8)
    ax = fig.add_axes([.32, .17, .64, .58])
    plot._style(ax)
    cmap = LinearSegmentedColormap.from_list("difference", ["#ae4525", "#f2f5f7", plot.TEAL])
    ax.imshow(colors, aspect="auto", cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(metrics)), [title for _, title, *_ in metrics])
    ax.xaxis.tick_top()
    labels = [f"{NAMES[m].split()[0]}   /   {LABELS[v]}" for m, v in ordered]
    ax.set_yticks(range(len(ordered)), labels)
    for i in range(3, len(ordered), 3):
        ax.axhline(i - .5, color="white", lw=4)
    for (i, j), value in np.ndenumerate(raw):
        scale, spec = metrics[j][-2:]
        label = fmt(value * scale, spec)
        if np.isfinite(value) and float(label) == 0:
            label = "≈ 0" if value != 0 else "0"
        ax.text(j, i, label, ha="center", va="center", fontsize=11,
                color="white" if abs(colors[i, j]) > .62 else plot.INK)
    fig.text(.045, .095, "■  Cải thiện", color=plot.TEAL, weight="bold")
    fig.text(.21, .095, "■  Giảm hiệu quả", color="#ae4525", weight="bold")
    fig.text(.435, .095, "Màu được chuẩn hóa riêng theo từng cột.", color=plot.MUTED)
    fig.text(.045, .043, "Mũi tên chỉ chiều mong muốn. SD thấp hơn có thể do trọng số co về 50/50. "
             "Cần đọc cùng ρ và độ phân tán giữa người.", fontsize=10, color=plot.MUTED)
    fig.savefig(path, dpi=150)


def write_report(out, config, tables):
    folds = len(config["folds"])
    seeds = len(config["seeds"])
    params = config["variants"]["combined"]
    lam, prob = params["attention_lambda"], params["modality_dropout"]
    context = (f"Validation   /   {folds} fold   /   {seeds} seed   /   "
               f"{config['n_unique_evaluated']} người khác nhau   /   {config['n_fits']} lượt huấn luyện")
    paired = tables["paired_summary"]
    plot_changes(out / "changes.png", context, paired)
    summary = tables["summary"].set_index(["model", "variant"])
    effects = tables["intervention_summary"].set_index(["model", "variant", "condition"])
    best_c = summary.c_index.idxmax()
    best_ibs = summary.ibs_0_36m.idxmin()
    combined = paired[paired.variant == "combined"]
    ranks = combined.delta_rho_weight.dropna()
    lines = [
        "# Regularization có giúp trọng số attention ổn định hơn?", "", context, "",
        f"**{NAMES[best_c[0]]} ({LABELS[best_c[1]]})** đạt C-index trung bình cao nhất "
        f"({summary.c_index.max():.4f}). **{NAMES[best_ibs[0]]} ({LABELS[best_ibs[1]]})** "
        f"có IBS thấp nhất ({summary.ibs_0_36m.min():.5f}).", "",
        f"Khi kết hợp hai cách, độ lệch chuẩn trọng số MRI của cùng người qua seed giảm ở "
        f"{(combined.delta_mean_person_sd < -1e-9).sum()}/{len(combined)} kiến trúc. "
        + (f"Tương quan hạng của trọng số tăng ở {(ranks > 1e-9).sum()}/{len(ranks)} kiến trúc."
           if len(ranks) else "Tương quan hạng không xác định."), "",
        "## Cách huấn luyện", "",
        f"- **KL** cộng {lam:g} × KL(w ‖ [0.5, 0.5]) vào Cox loss, tính trung bình trên hàng đủ hai nguồn.",
        f"- **Modality dropout** che lâm sàng với xác suất {prob / 2:.1%}, che MRI với xác suất "
        f"{prob / 2:.1%} hoặc giữ cả hai với xác suất {1 - prob:.1%}.",
        "- **Kết hợp** dùng cả hai cách. Đối chứng giữ nguyên quy trình bước 8. "
        "Mỗi kiến trúc dùng cùng fold và seed cho cả bốn cấu hình.", "",
        "![Chênh lệch theo cấu hình](changes.png)", "",
        "## Dự báo và độ ổn định", "",
        "SD qua seed đo độ lệch chuẩn của trọng số MRI khi đổi seed cho cùng một người trong một fold. "
        "SD giữa người đo độ phân tán trong từng lượt. Cả hai dùng đơn vị điểm phần trăm. "
        "ρ là tương quan hạng Spearman giữa các cặp seed. SD qua seed có thể giảm "
        "khi mọi trọng số tiến về 50/50, dù thứ hạng giữa người vẫn biến động.", "",
        "| Kiến trúc | Cấu hình | C-index ↑ | IBS ↓ | MRI | SD qua seed ↓ | SD giữa người | ρ trọng số ↑ | ρ dự báo ↑ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in config["models"]:
        for variant, label in LABELS.items():
            x = summary.loc[(model, variant)]
            lines.append(f"| {NAMES[model]} | {label} | {x.c_index:.4f} | {x.ibs_0_36m:.5f} | "
                         f"{x.mri_mean:.1%} | {100*x.mean_person_sd:.2f} | {100*x.mri_sd:.2f} | "
                         f"{fmt(x.rho_weight)} | {fmt(x.rho_risk)} |")
    lines += [
        "", "## Số fold cải thiện so với đối chứng cùng kiến trúc", "",
        "Lấy trung bình các seed hoặc cặp seed trong mỗi fold, rồi cho mỗi fold trọng số bằng nhau. "
        "Chỉ so sánh ρ ở những fold xác định được hệ số của cả hai cấu hình. "
        "Dấu – biểu thị giá trị không xác định.", "",
        "| Kiến trúc | Cấu hình | SD qua seed thấp hơn | ρ trọng số cao hơn | C-index cao hơn | IBS thấp hơn |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in paired.sort_values("model", kind="stable").itertuples():
        rho = f"{row.rho_higher}/{row.rho_defined}" if row.rho_defined else "–"
        lines.append(f"| {NAMES[row.model]} | {LABELS[row.variant]} | {row.sd_lower}/{folds} | "
                     f"{rho} | {row.c_higher}/{folds} | {row.ibs_lower}/{folds} |")
    lines += [
        "", "## Độ nhạy khi che nguồn ở thời điểm dự báo", "",
        "Đặt đầu vào của một nhánh về 0 sau chuẩn hóa theo train rồi tính lại dự báo. "
        "Hai cột cuối đo tỷ lệ chọn đúng nguồn làm thay đổi log-risk nhiều hơn về trị tuyệt đối, "
        "trên cùng các trường hợp không hòa.", "",
        "| Kiến trúc | Cấu hình | C-index che lâm sàng | C-index che MRI | Theo trọng số | Luôn chọn lâm sàng |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model in config["models"]:
        for variant, label in LABELS.items():
            x = summary.loc[(model, variant)]
            c = effects.loc[(model, variant, "mask_clinical")]
            m = effects.loc[(model, variant, "mask_mri")]
            lines.append(f"| {NAMES[model]} | {label} | {c.c_index:.4f} | {m.c_index:.4f} | "
                         f"{fmt(x.agreement, '.1%')} | {fmt(x.always_clinical, '.1%')} |")
    lines += [
        "", "## Giới hạn", "",
        "- Chỉ huấn luyện dùng phạt KL và che ngẫu nhiên. Dừng sớm theo Cox loss gốc trên validation đủ hai nguồn. "
        "Một người có thể xuất hiện ở nhiều fold. Các so sánh này mang tính thăm dò. Tập test được giữ riêng.",
        "- Vector trung bình có thể khác đầu vào thật. Trọng số cho biết hành vi của mạng, "
        "không xác định mức đóng góp lâm sàng. Với Residual, hệ số nhân mỗi vector bằng 0,5 cộng trọng số.",
        "", "[Cấu hình](config.json) · [Tổng hợp](summary.csv) · [Từng lượt](metrics_per_run.csv) · "
        "[Chênh lệch theo fold](paired_by_fold.csv) · [Cặp seed](seed_pairs.csv) · "
        "[Độ nhạy](intervention_summary.csv)", "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
