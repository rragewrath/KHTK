#!/usr/bin/env python3
"""Generate crisp, large-font, 100% Vietnamese IEEE-ready figures (vector PDF + 350 DPI PNG)
from frozen KHTK benchmark outputs so every axis label and number renders at >=8pt in print.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results" / "longitudinal_survival"
REPORT_FIG_DIR = REPO_ROOT / "scientific_report" / "figures" / "longitudinal_survival"
RESULTS_FIG_DIR = RESULTS_DIR / "figures"


def _configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 11.5,
            "axes.titlesize": 12.2,
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 10.0,
            "figure.dpi": 350,
            "savefig.dpi": 350,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_both(fig: plt.Figure, stem: str) -> None:
    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for out_dir in (REPORT_FIG_DIR, RESULTS_FIG_DIR):
        fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=350)
        fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def generate_all_vietnamese_figures() -> None:
    _configure_ieee_style()

    p3 = pd.read_csv(RESULTS_DIR / "phase3_ablation_table.csv")
    ss = pd.read_csv(RESULTS_DIR / "synthseg_benchmark_table.csv")
    km_npz = np.load(RESULTS_DIR / "phase3_oof_km_arrays.npz")
    hr_df = pd.read_csv(RESULTS_DIR / "dynamic_clinical_hazard_ratios.csv")
    dyn_summary = json.loads((RESULTS_DIR / "dynamic_clinical_benchmark_summary.json").read_text(encoding="utf-8"))

    # ==========================================================================
    # FIG 1: TD C-index Comparison (N=1,233 & N=686) — incl. SynthSeg 2.0 & Dual-Attn
    # ==========================================================================
    fusion_summary = json.loads((RESULTS_DIR / "fusion_5fold" / "summary.json").read_text(encoding="utf-8"))

    def _lookup_td(src: str, cohort: str, model: str) -> tuple[float, float]:
        if src == "p3":
            row = p3[(p3["cohort"] == cohort) & (p3["model"] == model)].iloc[0]
            return float(row["td_cindex_mean"]), float(row["td_cindex_std"])
        if src == "ss":
            row = ss[(ss["cohort"] == cohort) & (ss["model"] == model)].iloc[0]
            return float(row["td_cindex_mean"]), float(row["td_cindex_std"])
        # fusion_5fold summary.json
        m_obj = fusion_summary["td_cindex"][model]
        return float(m_obj["mean"]), float(m_obj["sd"])

    left_specs = [
        ("p3", "full_mci_N1233", "cox_baseline_clin", "Cox nền tĩnh (t=0)", "#5f6368"),
        ("p3", "full_mci_N1233", "cox_tv_clin", "TV-Cox (Chuỗi lâm sàng)", "#188038"),
        ("p3", "full_mci_N1233", "gru_attn_clin", "GRU+Attn (Chuỗi lâm sàng)", "#188038"),
        ("p3", "full_mci_N1233", "gru_attn_res_gated_pca32", "Res-Gated + MedNet", "#1a73e8"),
        ("p3", "full_mci_N1233", "gru_attn_res_gated_pca32_shuffled_ctrl", "Res-Gated + MedNet xáo trộn", "#9aa0a6"),
        ("ss", "full_mci", "gru_attn_res_gated_synthseg", "Res-Gated + SynthSeg 2.0", "#0b57d0"),
        ("ss", "full_mci", "gru_attn_res_gated_synthseg_shuffled_ctrl", "Res-Gated + SynthSeg xáo trộn", "#9aa0a6"),
        ("fu", "", "attention", "Dual-Attention (3 nguồn)", "#00796b"),
        ("fu", "", "mean", "Masked Mean (3 nguồn)", "#4db6ac"),
    ]

    right_specs = [
        ("p3", "mri_present_N686", "cox_baseline_clin", "Cox nền tĩnh (t=0)", "#5f6368"),
        ("p3", "mri_present_N686", "cox_tv_clin", "TV-Cox (Chuỗi lâm sàng)", "#188038"),
        ("ss", "mri_present", "cox_tv_clin_plus_synthseg", "TV-Cox + SynthSeg 2.0", "#0b57d0"),
        ("ss", "mri_present", "cox_tv_clin_plus_synthseg_shuffled_ctrl", "TV-Cox + SynthSeg xáo trộn", "#9aa0a6"),
        ("p3", "mri_present_N686", "gru_attn_clin", "GRU+Attn (Chuỗi lâm sàng)", "#188038"),
        ("ss", "mri_present", "gru_attn_res_gated_synthseg", "Res-Gated + SynthSeg 2.0", "#0b57d0"),
        ("p3", "mri_present_N686", "gru_attn_res_gated_pca32", "Res-Gated + MedNet", "#1a73e8"),
        ("ss", "mri_present", "gru_attn_mri_only_synthseg", "GRU+Attn (Chỉ MRI SynthSeg)", "#00897b"),
        ("ss", "mri_present", "cox_tv_mri_only_synthseg", "TV-Cox (Chỉ MRI SynthSeg)", "#26a69a"),
        ("p3", "mri_present_N686", "cox_tv_mri_only_pca16", "TV-Cox (Chỉ MRI MedNet)", "#e37400"),
        ("p3", "mri_present_N686", "gru_attn_mri_only_pca32", "GRU+Attn (Chỉ MRI MedNet)", "#f9ab00"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.75), sharey=False)
    for ax, specs, title, xmin, xmax, pad_x in [
        (axes[0], left_specs, "Toàn quần thể MCI (N = 1,233 | 303 AD)", 0.72, 0.935, 0.006),
        (axes[1], right_specs, "Nhóm có ảnh MRI (N = 686 | 177 AD)", 0.45, 1.05, 0.014),
    ]:
        means, stds, lbls, colors = [], [], [], []
        for src, ckey, mkey, lbl, col in specs:
            mu, sd = _lookup_td(src, ckey, mkey)
            means.append(mu)
            stds.append(sd)
            lbls.append(lbl)
            colors.append(col)

        y = np.arange(len(lbls))
        bars = ax.barh(y, means, xerr=stds, color=colors, alpha=0.92, capsize=3, height=0.66)
        for idx_b, lbl in enumerate(lbls):
            if "SynthSeg" in lbl and "xáo trộn" not in lbl:
                bars[idx_b].set_edgecolor("#102542")
                bars[idx_b].set_linewidth(1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(lbls, fontsize=9.8)
        ax.invert_yaxis()
        ax.set_xlabel("TD C-index 5-fold (Trung bình ± ĐLC)", fontsize=10.8)
        ax.set_title(title, fontweight="bold", fontsize=11.6, pad=6)
        ax.set_xlim(xmin, xmax)
        for idx_r, (mu, sd) in enumerate(zip(means, stds)):
            ax.text(
                mu + sd + pad_x,
                idx_r,
                f"{mu:.4f}",
                va="center",
                fontsize=9.3,
                fontweight="bold",
            )

    fig.tight_layout(w_pad=1.8)
    _save_both(fig, "fig1_model_comparison_td_cindex")

    # ==========================================================================
    # FIG 2: Landmark 0m (AUC@24m) vs Landmark 12m (AUC@36m) — incl. SynthSeg 2.0
    # ==========================================================================
    focus_specs = [
        ("p3", "cox_baseline_clin", "Cox tĩnh\n(t=0)"),
        ("p3", "cox_tv_clin", "TV-Cox\n(Lâm sàng)"),
        ("ss", "cox_tv_clin_plus_synthseg", "TV-Cox\n+SynthSeg"),
        ("p3", "gru_attn_clin", "GRU+Attn\n(Lâm sàng)"),
        ("p3", "gru_attn_res_gated_pca32", "Res-Gated\n+MedNet"),
        ("ss", "gru_attn_res_gated_synthseg", "Res-Gated\n+SynthSeg"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.05), sharey=True)
    for ax, (p3_cohort, ss_cohort, title) in zip(
        axes,
        [
            ("full_mci_N1233", "full_mci", "Toàn quần thể MCI (N = 1,233)\nLM0: 68 AD | LM12: 128 AD"),
            ("mri_present_N686", "mri_present", "Nhóm có ảnh MRI (N = 686)\nLM0: 15 AD (1–5/fold) | LM12: 67 AD"),
        ],
    ):
        v0_list, v12_list, lbls = [], [], []
        for src, mkey, lbl in focus_specs:
            df_src = p3 if src == "p3" else ss
            ckey = p3_cohort if src == "p3" else ss_cohort
            row = df_src[(df_src["cohort"] == ckey) & (df_src["model"] == mkey)].iloc[0]
            v0_list.append(float(row["lm0_auc24_mean"]))
            v12_list.append(float(row["lm12_auc36_mean"]))
            lbls.append(lbl)

        x = np.arange(len(lbls))
        w = 0.37
        c0 = ["#5f6368" if "SynthSeg" not in l else "#188038" for l in lbls]
        c12 = ["#1a73e8" if "SynthSeg" not in l else "#0b57d0" for l in lbls]
        ax.bar(x - w / 2, v0_list, width=w, label="Mốc 0 tháng → AUC@24m", color="#5f6368", alpha=0.86)
        bars12 = ax.bar(x + w / 2, v12_list, width=w, label="Mốc 12 tháng → AUC@36m", color=c12, alpha=0.92)
        for idx_b, l in enumerate(lbls):
            if "SynthSeg" in l:
                bars12[idx_b].set_edgecolor("#102542")
                bars12[idx_b].set_linewidth(1.1)
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=9.6)
        ax.set_ylim(0.75, 0.965)
        ax.set_title(title, fontweight="bold", fontsize=11.8, pad=6)
        for xi, (v0, v12) in enumerate(zip(v0_list, v12_list)):
            ax.text(xi - w / 2, v0 + 0.004, f"{v0:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
            ax.text(xi + w / 2, v12 + 0.004, f"{v12:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    axes[0].set_ylabel("ROC-AUC trung bình 5-fold", fontsize=11.4)
    axes[0].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout(w_pad=1.5)
    _save_both(fig, "fig2_landmark_horizon_auc")

    # ==========================================================================
    # FIG 3: Kaplan-Meier 12-Month Landmark — Full 2-col, crisp Vietnamese
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.15), sharey=True)
    for ax, (prefix, model_key, title) in zip(
        axes,
        [
            ("full", "cox_tv_clin", "TV-Cox (Chuỗi lâm sàng) tại mốc 12 tháng"),
            ("full", "gru_attn_clin", "GRU + Causal Attention tại mốc 12 tháng"),
        ],
    ):
        t_all = km_npz[f"{prefix}_patient_time"]
        e_all = km_npz[f"{prefix}_patient_event"]
        r12 = km_npz[f"{prefix}_{model_key}_r12"]

        mask = (t_all > 12.0) & np.isfinite(r12)
        rem_t = t_all[mask] - 12.0
        ev = e_all[mask]
        rk = r12[mask]

        q1, q2 = np.percentile(rk, [33.33, 66.67])
        groups = np.where(rk <= q1, "Nguy cơ thấp (T1)", np.where(rk <= q2, "Trung bình (T2)", "Nguy cơ cao (T3)"))
        lr = multivariate_logrank_test(rem_t, groups, ev)

        kmf = KaplanMeierFitter()
        for grp_name, col in [
            ("Nguy cơ thấp (T1)", "#188038"),
            ("Trung bình (T2)", "#f9ab00"),
            ("Nguy cơ cao (T3)", "#d93025"),
        ]:
            gmask = groups == grp_name
            kmf.fit(
                rem_t[gmask],
                event_observed=ev[gmask],
                label=f"{grp_name} (n={int(gmask.sum())}, AD={int(ev[gmask].sum())})",
            )
            kmf.plot_survival_function(ax=ax, ci_show=True, color=col, linewidth=2.2)

        ax.set_title(f"{title}\nLog-rank $\\chi^2 = {lr.test_statistic:.1f}$, $p = {lr.p_value:.2e}$", fontweight="bold", fontsize=11.4, pad=6)
        ax.set_xlabel("Số tháng sau mốc Landmark 12 tháng", fontsize=11.2)
        ax.set_xlim(0, 84)
        ax.set_ylim(0.0, 1.03)
        ax.legend(loc="lower left", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.92)

    axes[0].set_ylabel("Xác suất chưa chuyển đổi sang AD", fontsize=11.5)
    fig.tight_layout(w_pad=1.6)
    _save_both(fig, "fig3_kaplan_meier_12m_landmark")

    # ==========================================================================
    # FIG 4: Dynamic Clinical Hazard Ratios & IPCW IBS — Full 2-col Vietnamese
    # ==========================================================================
    feat_vi = {
        "TOTAL13": "Điểm ADAS13 (TOTAL13)",
        "TOTSCORE": "Điểm ADAS11 (TOTSCORE)",
        "adas13_running_max": "ADAS13 cực đại tích lũy",
        "adas13_delta_bl": "Δ ADAS13 so với nền",
        "adas13_slope_yr": "Tốc độ tăng ADAS13 / năm",
        "FAQTOTAL": "Điểm FAQ hiện tại",
        "faq_running_max": "FAQ cực đại tích lũy",
        "faq_delta_bl": "Δ FAQ so với nền",
        "faq_slope_yr": "Tốc độ tăng FAQ / năm",
        "CDRSB": "Điểm CDR-SB hiện tại",
        "cdrsb_running_max": "CDR-SB cực đại tích lũy",
        "cdrsb_delta_bl": "Δ CDR-SB so với nền",
        "cdrsb_slope_yr": "Tốc độ tăng CDR-SB / năm",
        "MMSCORE": "Điểm MMSE hiện tại",
        "MMSE": "Điểm MMSE hiện tại",
        "mmse_running_min": "MMSE cực tiểu tích lũy",
        "mmse_delta_bl": "Δ MMSE so với nền",
        "mmse_slope_yr": "Tốc độ giảm MMSE / năm",
        "education_years": "Số năm học vấn",
        "age_at_mci_baseline": "Tuổi tại mốc MCI nền",
        "sex": "Giới tính",
        "APOE4": "Số alen APOE4",
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.35))
    top = hr_df.reindex(hr_df["coef_mean"].abs().sort_values(ascending=False).index).head(10).copy()
    y = np.arange(len(top))
    colors = ["#d93025" if c > 0 else "#188038" for c in top["coef_mean"]]
    xerr_low = np.maximum(0.0, top["hr_mean"] - top["hr_ci95_low"])
    xerr_high = np.maximum(0.0, top["hr_ci95_high"] - top["hr_mean"])

    axes[0].axvline(1.0, color="#202124", linestyle="--", linewidth=1.2)
    axes[0].errorbar(
        top["hr_mean"], y, xerr=[xerr_low, xerr_high],
        fmt="o", color="#202124", ecolor="#5f6368", capsize=3.5, markersize=5.5, linewidth=1.4,
    )
    axes[0].scatter(top["hr_mean"], y, c=colors, s=52, zorder=5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([feat_vi.get(f, f) for f in top["feature"]], fontsize=10.4)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Tỷ số nguy cơ (HR) / 1 ĐLC (TB & CI 95%)", fontsize=11.0)
    axes[0].set_title("A. Top 10 yếu tố lâm sàng theo thời gian (TV-Cox)", fontweight="bold", fontsize=11.8, pad=6)

    models_out = dyn_summary["models"]
    order = [
        ("cox_baseline_static", "Cox tĩnh\n(t=0)"),
        ("cox_tv_current_only", "TV-Cox\n(Hiện tại)"),
        ("cox_tv_dynamic_engineered", "TV-Cox\n(+Quỹ đạo)"),
        ("deepsurv_dynamic_mlp", "DeepSurv\nMLP"),
        ("gru_attn_dynamic", "GRU+\nAttn"),
    ]
    x = np.arange(len(order))
    w = 0.36
    ibs0 = [models_out[k]["lm0_ibs_mean"] for k, _ in order]
    ibs12 = [models_out[k]["lm12_ibs_mean"] for k, _ in order]
    axes[1].bar(x - w / 2, ibs0, width=w, label="IBS mốc 0 tháng (12–36m)", color="#5f6368", alpha=0.88)
    axes[1].bar(x + w / 2, ibs12, width=w, label="IBS mốc 12 tháng (24–48m)", color="#1a73e8", alpha=0.92)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in order], fontsize=10.2)
    axes[1].set_ylabel("IPCW IBS (Thấp hơn = Tốt hơn)", fontsize=11.0)
    axes[1].set_title("B. Hiệu chỉnh xác suất sống sót (IPCW IBS)", fontweight="bold", fontsize=11.8, pad=6)
    axes[1].set_ylim(0.0, max(max(ibs0), max(ibs12)) * 1.44)
    for xi, (v0, v12) in enumerate(zip(ibs0, ibs12)):
        axes[1].text(xi - w / 2, v0 + 0.003, f"{v0:.3f}", ha="center", va="bottom", fontsize=9.6, fontweight="bold")
        axes[1].text(xi + w / 2, v12 + 0.003, f"{v12:.3f}", ha="center", va="bottom", fontsize=9.6, fontweight="bold")
    axes[1].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(w_pad=2.0)
    _save_both(fig, "fig4_dynamic_clinical_hr_and_calibration")

    # ==========================================================================
    # FIG 5: MedicalNet 512D vs SynthSeg 2.0 15D (3 crisp panels, Vietnamese)
    # ==========================================================================
    def _get(df: pd.DataFrame, cohort: str, model: str, col: str) -> float:
        return float(df[(df["cohort"] == cohort) & (df["model"] == model)][col].iloc[0])

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.1))

    # Panel A: MRI-Only
    ax = axes[0]
    labels_a = ["MedNet\nTV-Cox", "MedNet\nGRU+Attn", "SynthSeg\nTV-Cox", "SynthSeg\nGRU+Attn"]
    td_a = [
        _get(p3, "mri_present_N686", "cox_tv_mri_only_pca16", "td_cindex_mean"),
        _get(p3, "mri_present_N686", "gru_attn_mri_only_pca32", "td_cindex_mean"),
        _get(ss, "mri_present", "cox_tv_mri_only_synthseg", "td_cindex_mean"),
        _get(ss, "mri_present", "gru_attn_mri_only_synthseg", "td_cindex_mean"),
    ]
    auc_a = [
        _get(p3, "mri_present_N686", "cox_tv_mri_only_pca16", "lm12_auc36_mean"),
        _get(p3, "mri_present_N686", "gru_attn_mri_only_pca32", "lm12_auc36_mean"),
        _get(ss, "mri_present", "cox_tv_mri_only_synthseg", "lm12_auc36_mean"),
        _get(ss, "mri_present", "gru_attn_mri_only_synthseg", "lm12_auc36_mean"),
    ]
    x = np.arange(len(labels_a))
    w = 0.37
    ax.bar(x - w / 2, td_a, width=w, label="TD C-index", color=["#e37400", "#f9ab00", "#1a73e8", "#188038"], alpha=0.92)
    ax.bar(x + w / 2, auc_a, width=w, label="LM12 AUC@36m", color=["#e37400", "#f9ab00", "#1a73e8", "#188038"], alpha=0.45, hatch="//")
    ax.axhline(0.5, color="#5f6368", linestyle="--", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=9.8)
    ax.set_ylim(0.45, 0.83)
    ax.set_ylabel("Điểm TB 5-fold", fontsize=11.0)
    ax.set_title("A. Chỉ dùng MRI (N = 686)\nSynthSeg +0.10 đến +0.16", fontweight="bold", fontsize=11.2, pad=6)
    for xi, (v1, v2) in enumerate(zip(td_a, auc_a)):
        ax.text(xi - w * 0.56, v1 + 0.008, f"{v1:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        ax.text(xi + w * 0.56, v2 + 0.008, f"{v2:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9.2, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Early Screening
    ax = axes[1]
    labels_b = ["Lâm sàng\ncơ bản", "Cơ bản +\nXáo trộn", "Cơ bản +\nSynthSeg thật"]
    td_b = [
        _get(ss, "mri_present", "cox_tv_basic_clin", "td_cindex_mean"),
        _get(ss, "mri_present", "cox_tv_basic_clin_plus_synthseg_shuffled_ctrl", "td_cindex_mean"),
        _get(ss, "mri_present", "cox_tv_basic_clin_plus_synthseg", "td_cindex_mean"),
    ]
    lm0_b = [
        _get(ss, "mri_present", "cox_tv_basic_clin", "lm0_cindex_mean"),
        _get(ss, "mri_present", "cox_tv_basic_clin_plus_synthseg_shuffled_ctrl", "lm0_cindex_mean"),
        _get(ss, "mri_present", "cox_tv_basic_clin_plus_synthseg", "lm0_cindex_mean"),
    ]
    xb = np.arange(len(labels_b))
    ax.bar(xb - w / 2, td_b, width=w, label="TD C-index", color=["#5f6368", "#9aa0a6", "#188038"], alpha=0.92)
    ax.bar(xb + w / 2, lm0_b, width=w, label="LM0 C-index", color=["#5f6368", "#9aa0a6", "#1a73e8"], alpha=0.72)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=9.8)
    ax.set_ylim(0.60, 0.83)
    ax.set_title("B. Sàng lọc sớm (N = 686)\n+0.038 LM0 C-index", fontweight="bold", fontsize=11.2, pad=6)
    for xi, (v1, v2) in enumerate(zip(td_b, lm0_b)):
        ax.text(xi - w / 2, v1 + 0.005, f"{v1:.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
        ax.text(xi + w / 2, v2 + 0.005, f"{v2:.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9.2, frameon=True, facecolor="white", framealpha=0.92)

    # Panel C: Full Cohort TD C-index
    ax = axes[2]
    labels_c = ["Cox\ntĩnh", "TV-Cox\n(Clin)", "GRU+Attn\n(Clin)", "ResGated\n+MedNet", "ResGated\n+SynthSeg"]
    td_c = [
        _get(p3, "full_mci_N1233", "cox_baseline_clin", "td_cindex_mean"),
        _get(p3, "full_mci_N1233", "cox_tv_clin", "td_cindex_mean"),
        _get(p3, "full_mci_N1233", "gru_attn_clin", "td_cindex_mean"),
        _get(p3, "full_mci_N1233", "gru_attn_res_gated_pca32", "td_cindex_mean"),
        _get(ss, "full_mci", "gru_attn_res_gated_synthseg", "td_cindex_mean"),
    ]
    sd_c = [
        _get(p3, "full_mci_N1233", "cox_baseline_clin", "td_cindex_std"),
        _get(p3, "full_mci_N1233", "cox_tv_clin", "td_cindex_std"),
        _get(p3, "full_mci_N1233", "gru_attn_clin", "td_cindex_std"),
        _get(p3, "full_mci_N1233", "gru_attn_res_gated_pca32", "td_cindex_std"),
        _get(ss, "full_mci", "gru_attn_res_gated_synthseg", "td_cindex_std"),
    ]
    xc = np.arange(len(labels_c))
    ax.bar(xc, td_c, yerr=sd_c, capsize=3, width=0.58, color=["#5f6368", "#188038", "#0d652d", "#e37400", "#1a73e8"], alpha=0.92)
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c, fontsize=9.4)
    ax.set_ylim(0.76, 0.905)
    ax.set_title("C. Toàn quần thể (N = 1,233)\nĐỉnh: SynthSeg (0.8523)", fontweight="bold", fontsize=11.2, pad=6)
    for xi, (v, sd) in enumerate(zip(td_c, sd_c)):
        ax.text(xi, v + sd + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    fig.tight_layout(w_pad=1.4)
    _save_both(fig, "fig5_medicalnet_vs_synthseg_comparison")
    print("Generated crisp Vietnamese vector PDF + 350 DPI PNG for fig1..fig5!")


if __name__ == "__main__":
    generate_all_vietnamese_figures()
