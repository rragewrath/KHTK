#!/usr/bin/env python3
"""Generate publication-ready Phase 3 Longitudinal Survival comparison & Kaplan-Meier figures."""
from __future__ import annotations

import json
import shutil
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
FIG_DIR = RESULTS_DIR / "figures"
REPORT_FIG_DIR = REPO_ROOT / "scientific_report" / "figures" / "longitudinal_survival"


def generate_figures() -> dict:
    summary = json.loads((RESULTS_DIR / "phase3_ablation_summary.json").read_text(encoding="utf-8"))
    tbl = pd.read_csv(RESULTS_DIR / "phase3_ablation_table.csv")
    km_npz = np.load(RESULTS_DIR / "phase3_oof_km_arrays.npz")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 180,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    # ------------------------------------------------------------------
    # Figure 1: 5-Fold Time-Dependent C-index Comparison + Shuffled Ctrl
    # ------------------------------------------------------------------
    label_map = {
        "cox_baseline_clin": "Static Cox (t=0)",
        "cox_tv_clin": "Time-Varying Cox (Clin)",
        "cox_tv_mri_pca16": "TV-Cox + MRI PCA-16",
        "cox_tv_mri_pca32": "TV-Cox + MRI PCA-32",
        "cox_tv_mri_pca32_shuffled_ctrl": "TV-Cox + Shuffled MRI (Ctrl)",
        "gru_attn_clin": "Causal GRU+Attn (Clin)",
        "gru_attn_res_gated_pca32": "Res-Gated GRU+Attn (MM)",
        "gru_attn_res_gated_pca32_shuffled_ctrl": "Res-Gated + Shuffled MRI (Ctrl)",
        "cox_tv_mri_only_pca16": "TV-Cox (MRI-only PCA-16)",
        "gru_attn_mri_only_pca32": "GRU+Attn (MRI-only PCA-32)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=False)
    for ax, (cohort_key, title) in zip(
        axes,
        [
            ("full_mci_N1233", "Full MCI Cohort (N = 1,233 | 303 AD events)"),
            ("mri_present_N686", "MRI-Present MCI Cohort (N = 686 | 177 AD events)"),
        ],
    ):
        sub = tbl[tbl["cohort"] == cohort_key].copy()
        sub = sub[sub["model"].isin(label_map)].copy()
        sub["label"] = sub["model"].map(label_map)
        y = np.arange(len(sub))
        colors = []
        for m in sub["model"]:
            if "shuffled" in m:
                colors.append("#9aa0a6")
            elif "mri_only" in m:
                colors.append("#e37400")
            elif "mri" in m or "gated" in m:
                colors.append("#1a73e8")
            elif "baseline" in m:
                colors.append("#5f6368")
            else:
                colors.append("#188038")

        ax.barh(y, sub["td_cindex_mean"], xerr=sub["td_cindex_std"], color=colors, alpha=0.88, capsize=3, height=0.66)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["label"])
        ax.invert_yaxis()
        ax.set_xlabel("5-Fold Time-Dependent C-index (Mean ± SD)")
        ax.set_title(title, fontweight="bold")
        xmin = 0.48 if cohort_key == "mri_present_N686" else 0.72
        ax.set_xlim(xmin, 0.94)
        for idx_r, row in enumerate(sub.itertuples(index=False)):
            ax.text(
                row.td_cindex_mean + row.td_cindex_std + 0.004,
                idx_r,
                f"{row.td_cindex_mean:.4f}",
                va="center",
                fontsize=8.5,
            )

    fig.suptitle(
        "Longitudinal Survival Benchmark: Dynamic Clinical vs. Frozen MedicalNet MRI Fusion & Shuffled-MRI Control",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    f1 = FIG_DIR / "fig1_model_comparison_td_cindex.png"
    fig.savefig(f1, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Landmark 0m (AUC@24m) vs Landmark 12m (AUC@36m)
    # ------------------------------------------------------------------
    focus_models = [
        "cox_baseline_clin",
        "cox_tv_clin",
        "cox_tv_mri_pca16",
        "gru_attn_clin",
        "gru_attn_res_gated_pca32",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)
    for ax, (cohort_key, title) in zip(
        axes,
        [
            ("full_mci_N1233", "Full MCI Cohort (N = 1,233)"),
            ("mri_present_N686", "MRI-Present Cohort (N = 686)"),
        ],
    ):
        sub = tbl[(tbl["cohort"] == cohort_key) & (tbl["model"].isin(focus_models))].copy()
        sub["ord"] = sub["model"].map({m: i for i, m in enumerate(focus_models)})
        sub = sub.sort_values("ord")
        x = np.arange(len(sub))
        w = 0.35
        ax.bar(x - w / 2, sub["lm0_auc24_mean"], width=w, label="Landmark 0m → 24m AUC", color="#5f6368", alpha=0.85)
        ax.bar(x + w / 2, sub["lm12_auc36_mean"], width=w, label="Landmark 12m → 36m AUC", color="#1a73e8", alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([label_map[m] for m in sub["model"]], rotation=20, ha="right", fontsize=8.5)
        ax.set_ylim(0.75, 0.96)
        ax.set_title(title, fontweight="bold")
        for xi, (v0, v12) in enumerate(zip(sub["lm0_auc24_mean"], sub["lm12_auc36_mean"])):
            ax.text(xi - w / 2, v0 + 0.004, f"{v0:.3f}", ha="center", va="bottom", fontsize=8)
            ax.text(xi + w / 2, v12 + 0.004, f"{v12:.3f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylabel("5-Fold Mean Horizon ROC-AUC")
    axes[0].legend(loc="lower right")
    fig.suptitle("Dynamic Prognostic Horizon AUC: Baseline (0m→24m) vs. 12-Month Landmark (12m→36m)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    f2 = FIG_DIR / "fig2_landmark_horizon_auc.png"
    fig.savefig(f2, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Out-of-Fold Kaplan-Meier Risk Stratification (12m Landmark)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    km_stats: dict[str, dict] = {}
    for ax, (prefix, model_key, title) in zip(
        axes,
        [
            ("full", "cox_tv_clin", "Full MCI (N=1,233) — Time-Varying Cox @ 12m Landmark"),
            ("full", "gru_attn_clin", "Full MCI (N=1,233) — Causal GRU+Attn @ 12m Landmark"),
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
        groups = np.where(rk <= q1, "Low Risk (T1)", np.where(rk <= q2, "Intermediate Risk (T2)", "High Risk (T3)"))

        lr = multivariate_logrank_test(rem_t, groups, ev)
        km_stats[model_key] = {
            "n_at_risk_12m": int(mask.sum()),
            "n_events_post_12m": int(ev.sum()),
            "logrank_stat": round(float(lr.test_statistic), 2),
            "logrank_p_value": float(lr.p_value),
        }

        kmf = KaplanMeierFitter()
        for grp_name, col in [
            ("Low Risk (T1)", "#188038"),
            ("Intermediate Risk (T2)", "#f9ab00"),
            ("High Risk (T3)", "#d93025"),
        ]:
            gmask = groups == grp_name
            kmf.fit(rem_t[gmask], event_observed=ev[gmask], label=f"{grp_name} (n={int(gmask.sum())}, AD={int(ev[gmask].sum())})")
            kmf.plot_survival_function(ax=ax, ci_show=True, color=col, linewidth=2.0)

        ax.set_title(f"{title}\nLog-rank $\\chi^2={lr.test_statistic:.1f}$, $p={lr.p_value:.2e}$", fontweight="bold", fontsize=10)
        ax.set_xlabel("Months After 12-Month Landmark")
        ax.set_xlim(0, 84)
        ax.set_ylim(0.0, 1.03)
        ax.legend(loc="lower left", fontsize=8.5)

    axes[0].set_ylabel("Alzheimer's-Free Survival Probability")
    fig.suptitle("Out-of-Fold Kaplan-Meier Risk Stratification at 12-Month Landmark", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    f3 = FIG_DIR / "fig3_kaplan_meier_12m_landmark.png"
    fig.savefig(f3, bbox_inches="tight")
    plt.close(fig)

    # Mirror figures into scientific_report/figures/longitudinal_survival/
    for fp in (f1, f2, f3):
        shutil.copy2(fp, REPORT_FIG_DIR / fp.name)

    out_stats = {"figures": [f1.name, f2.name, f3.name], "kaplan_meier_12m": km_stats}
    (RESULTS_DIR / "phase4_figure_stats.json").write_text(json.dumps(out_stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out_stats, indent=2))
    return out_stats


if __name__ == "__main__":
    generate_figures()
