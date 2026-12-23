"""Bước 12. Đánh giá nội bộ cấu hình Attention đã khóa và ba đối chứng."""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from deepsurv_mlp.fusion.inputs import COHORT, MANIFEST
from scripts.modeling import fusion_report as plots
from scripts.modeling import run_fusion_experiment as exp
from scripts.modeling.run_attention_ablation import paired_deltas, summarize_pairs
from scripts.modeling.run_final_attention import load_config

NAMES = {"clinical": "Lâm sàng", "mri": "MRI", "early": "Early Fusion",
         "residual": "Residual Attention"}
PAIRS = [("residual", other) for other in ("clinical", "mri", "early")]
DEFAULT_OUT = ROOT / "results" / "attention_test" / "step12"


def model_settings(config):
    """Giữ chung cách tối ưu, tách riêng hai hệ số regularization của Attention."""
    residual = dict(config["model"])
    if residual.pop("fusion") != "residual":
        raise ValueError("Step 12 requires the selected Residual Attention model.")
    early = dict(residual, attention_lambda=0.0, modality_dropout=0.0)
    common = {k: v for k, v in residual.items()
              if k not in {"embedding_dim", "attention_lambda", "modality_dropout"}}
    return {"clinical": common, "mri": common.copy(), "early": early, "residual": residual}


def check_test_partition(manifest, folds):
    """Kiểm tra đủ và không lặp người trong các tập test trước khi fit."""
    df = pd.read_csv(manifest, usecols=["RID", "fold", "role"], dtype={"RID": "string"})
    ids = df.RID.str.strip()
    test = ids[df.role == "test"]
    if (set(df.fold) != set(folds) or ids.isna().any() or ids.eq("").any()
            or test.duplicated().any() or set(test) != set(ids)):
        raise ValueError("Every participant must occur exactly once across all test folds.")


def write_report(out, config, summary, by_fold, history, weights, runs):
    """Báo cáo điểm test và so sánh ghép cặp sau khi đã chạy đủ các mô hình."""
    deltas = paired_deltas(runs, PAIRS)
    fold_changes, changes = summarize_pairs(deltas)
    for name, frame in [("paired_per_run", deltas), ("paired_by_fold", fold_changes),
                        ("paired_summary", changes)]:
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")

    events = runs.groupby("fold").events_eval.first().sum()
    context = (f"Test nội bộ   /   {len(config['folds'])} fold   /   "
               f"{len(config['seeds'])} seed   /   {config['n_unique_evaluated']} người   /   "
               f"{events} biến cố")
    plots._performance(out / "performance.png", by_fold, context, NAMES)
    lines = [
        "# Bước 12. Đánh giá Residual Attention trên tập test", "", context, "",
        f"Mỗi người thuộc đúng một tập test. Tổng cộng {len(runs)} lượt huấn luyện. "
        "Mỗi fold học tiền xử lý và hazard nền trên train, dùng validation để dừng sớm. "
        "Điểm báo cáo là trung bình qua seed rồi trung bình đều qua fold.", "",
        "| Mô hình | C-index ↑ | Brier 12 tháng ↓ | 24 tháng ↓ | 36 tháng ↓ | IBS 0–36 ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary.itertuples():
        lines.append(f"| {NAMES[r.model]} | {r.c_index:.5f} | {r.brier_12m:.5f} | "
                     f"{r.brier_24m:.5f} | {r.brier_36m:.5f} | {r.ibs_0_36m:.6f} |")
    lines += [
        "", "![So sánh theo fold](performance.png)", "",
        "## Chênh lệch của Residual Attention so với đối chứng", "",
        "Lấy điểm Residual Attention trừ điểm đối chứng trên cùng fold và seed. "
        "Đếm số fold có kết quả tốt hơn sau khi lấy trung bình qua seed.", "",
        "| Đối chứng | Δ C-index ↑ | Fold cao hơn | Δ IBS ↓ | Fold thấp hơn |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in changes.itertuples():
        lines.append(f"| {NAMES[r.reference]} | {r.delta_c_index:+.5f} | {r.c_index_wins} | "
                     f"{r.delta_ibs_0_36m:+.6f} | {r.ibs_0_36m_wins} |")
    lines += [
        "", "Một người có thể tham gia chọn cấu hình trên validation ở fold khác. "
        "Các seed dùng chung người tham gia và các tập train chồng lắp giữa các fold. "
        "Đây là so sánh mô tả trên cùng một cohort. Cần kiểm chứng thêm trên cohort độc lập.", "",
        "[Cấu hình](config.json) · [Điểm từng lượt](metrics_per_run.csv) · "
        "[Điểm từng fold](metrics_by_fold.csv) · [Chênh lệch từng fold](paired_by_fold.csv)", "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_test(out=DEFAULT_OUT, *, cohort=COHORT, manifest=MANIFEST):
    config = load_config()
    if config["folds"] != [1, 2, 3, 4, 5] or config["seeds"] != [0, 1, 2, 3, 4]:
        raise ValueError("Use the complete Step 11 fold and seed schedule.")
    check_test_partition(manifest, config["folds"])
    model = config["model"]
    args = argparse.Namespace(
        folds=config["folds"], seeds=len(config["seeds"]), evaluate="test",
        n_components=config["n_components"], embedding_dim=model["embedding_dim"],
        max_epochs=model["max_epochs"], patience=model["patience"], device=model["device"],
        cohort=cohort, manifest=manifest, out=out.parent, run_name=out.name,
    )
    return exp.run_experiment(args, models=tuple(NAMES), reference="early",
                              model_settings=model_settings(config), report=write_report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="New output directory.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run_test(args.out)
