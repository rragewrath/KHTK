#!/usr/bin/env python3
"""Generate Figure 5: Head-to-head comparison of MedicalNet 512D vs SynthSeg 2.0 Volumetrics."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results" / "longitudinal_survival"
FIG_DIR = RESULTS_DIR / "figures"
REPORT_FIG_DIR = REPO_ROOT / "scientific_report" / "figures" / "longitudinal_survival"


def main() -> None:
    p3 = pd.read_csv(RESULTS_DIR / "phase3_ablation_table.csv")
    ss = pd.read_csv(RESULTS_DIR / "synthseg_benchmark_table.csv")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    def _get(df: pd.DataFrame, cohort: str, model: str, col: str) -> float:
        row = df[(df["cohort"] == cohort) & (df["model"] == model)]
        return float(row[col].iloc[0])

    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 180, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: MRI-Only Standalone Signal (N = 686)
    ax = axes[0]
    labels_a = [
        "MedicalNet\n(TV-Cox PCA-16)",
        "MedicalNet\n(GRU+Attn PCA-32)",
        "SynthSeg 2.0\n(TV-Cox 15D)",
        "SynthSeg 2.0\n(GRU+Attn 15D)",
    ]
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
    w = 0.35
    ax.bar(x - w / 2, td_a, width=w, label="TD C-index", color=["#e37400", "#f9ab00", "#1a73e8", "#188038"], alpha=0.9)
    ax.bar(x + w / 2, auc_a, width=w, label="LM 12m AUC@36m", color=["#e37400", "#f9ab00", "#1a73e8", "#188038"], alpha=0.45, hatch="//")
    ax.axhline(0.5, color="#5f6368", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_ylim(0.45, 0.82)
    ax.set_ylabel("5-Fold Mean Score")
    ax.set_title("A. MRI-Only Signal (N = 686)\nSynthSeg +0.11 to +0.16 over MedicalNet", fontweight="bold")
    for xi, (v1, v2) in enumerate(zip(td_a, auc_a)):
        ax.text(xi - w / 2, v1 + 0.006, f"{v1:.3f}", ha="center", va="bottom", fontsize=7.8)
        ax.text(xi + w / 2, v2 + 0.006, f"{v2:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax.legend(loc="upper left", fontsize=8)

    # Panel B: Early Screening (Basic Clinical + SynthSeg vs Shuffled Ctrl, N=686)
    ax = axes[1]
    labels_b = ["Basic Clin\n(Age/Sex/Edu/MMSE)", "Basic Clin +\nShuffled SynthSeg", "Basic Clin +\nReal SynthSeg"]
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
    ax.bar(xb - w / 2, td_b, width=w, label="TD C-index", color=["#5f6368", "#9aa0a6", "#188038"], alpha=0.9)
    ax.bar(xb + w / 2, lm0_b, width=w, label="Landmark 0m C-index", color=["#5f6368", "#9aa0a6", "#1a73e8"], alpha=0.7)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=8.5)
    ax.set_ylim(0.60, 0.82)
    ax.set_title("B. Early Screening Value (N = 686)\n+0.038 Landmark 0m C-index", fontweight="bold")
    for xi, (v1, v2) in enumerate(zip(td_b, lm0_b)):
        ax.text(xi - w / 2, v1 + 0.004, f"{v1:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(xi + w / 2, v2 + 0.004, f"{v2:.3f}", ha="center", va="bottom", fontsize=8)
    ax.legend(loc="upper left", fontsize=8)

    # Panel C: Full Dynamic Clinical Fusion (N = 1,233)
    ax = axes[2]
    labels_c = [
        "Static Cox\n(t=0)",
        "TV-Cox\n(Clin)",
        "GRU+Attn\n(Clin)",
        "Res-Gated\n+MedicalNet",
        "Res-Gated\n+SynthSeg",
    ]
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
    ax.bar(xc, td_c, yerr=sd_c, capsize=3, width=0.58, color=["#5f6368", "#188038", "#0d652d", "#e37400", "#1a73e8"], alpha=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c, fontsize=8.2)
    ax.set_ylim(0.76, 0.90)
    ax.set_title("C. Full Cohort TD C-index (N = 1,233)\nBest: Res-Gated + SynthSeg (0.8523)", fontweight="bold")
    for xi, (v, sd) in enumerate(zip(td_c, sd_c)):
        ax.text(xi, v + sd + 0.003, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8)

    fig.suptitle("MRI Representation Matters: Frozen MedicalNet 512D vs. SynthSeg 2.0 Anatomical Volumetrics", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_p = FIG_DIR / "fig5_medicalnet_vs_synthseg_comparison.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_p, REPORT_FIG_DIR / out_p.name)
    print(f"Saved {out_p} and mirrored to {REPORT_FIG_DIR / out_p.name}")


if __name__ == "__main__":
    main()
