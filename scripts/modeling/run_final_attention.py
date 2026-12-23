"""Chạy lại cấu hình Attention đã chốt ở bước 11 trên validation."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from deepsurv_mlp.fusion.inputs import COHORT, MANIFEST, load_fold
from deepsurv_mlp.multimodal_deepsurv import MultimodalDeepSurv
from scripts.modeling import run_fusion_experiment as exp

CONFIG = ROOT / "configs" / "attention_final.json"


def load_config():
    """Đọc cấu hình độc lập với thư mục kết quả cục bộ của bước 10."""
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    required = {
        "fusion", "embedding_dim", "hidden", "activation", "dropout", "batch_norm",
        "lr", "weight_decay", "grad_clip", "batch_size", "monitor", "max_epochs",
        "patience", "attention_lambda", "modality_dropout", "device",
    }
    if set(config) != {"folds", "seeds", "n_components", "model"} or set(config["model"]) != required:
        raise ValueError("Unexpected or missing fields in attention_final.json.")
    return config


def run_validation(config, *, cohort=COHORT, manifest=MANIFEST):
    """Dùng cùng cách tính chỉ số với bước 10 và chỉ trả về số liệu tổng hợp."""
    rows = []
    for fold in config["folds"]:
        data = load_fold(fold, n_components=config["n_components"], include_test=False,
                         cohort_path=cohort, manifest_path=manifest)
        val = data.validation
        for seed in config["seeds"]:
            model = MultimodalDeepSurv(seed=seed, **config["model"]).fit(data.train, val)
            scores = exp.score_predictions(data.train, val, model.predict_risk(val),
                                           model.predict_survival(val, exp.GRID))
            rows.append(dict(fold=fold, seed=seed, evaluation="validation",
                             n_eval=len(val.rid), best_epoch=model.best_epoch_ + 1,
                             **scores, **exp.summarize_weights(model.predict_weights(val))))
        print(f"Fold {fold} complete | {len(rows)} fits", flush=True)
    return pd.DataFrame(rows)


def step10_reference(folder, config):
    """Kiểm tra nguồn dữ liệu và thiết lập trước khi đối chiếu từng lượt."""
    source = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    model = config["model"]
    width = model["embedding_dim"]
    expected = {
        "folds": config["folds"], "seeds": config["seeds"], "evaluation": "validation",
        "models": [model["fusion"]], "n_components": config["n_components"],
        "device": model["device"], "optimizer": "Adam", "brier_months": list(exp.HORIZONS),
        "ibs_grid_months": exp.GRID.tolist(),
        "training": {k: v for k, v in model.items()
                     if k not in {"fusion", "embedding_dim", "device", "batch_norm", "grad_clip"}},
        "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (COHORT, MANIFEST)},
    }
    for key, value in expected.items():
        if source.get(key) != value:
            raise ValueError(f"Step 10 mismatch in {key}.")
    if width not in source["embedding_dims"]:
        raise ValueError("Selected dimension missing from Step 10.")
    runs = pd.read_csv(folder / "metrics_per_run.csv")
    return runs.loc[runs.width == width].drop(columns="width")


def verify_runs(actual, reference):
    """Ghép theo fold và seed, cho phép làm tròn CSV đến 10 chữ số có nghĩa."""
    def indexed(frame):
        return frame.set_index(["fold", "seed"], verify_integrity=True).sort_index()

    # CSV có thể được đọc thành cột số nguyên nếu mọi giá trị đều là 0 hoặc 1.
    pd.testing.assert_frame_equal(indexed(actual), indexed(reference), check_like=True,
                                  check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-step10", type=Path, metavar="DIR",
                        help="Compare with an existing Step 10 directory.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = load_config()
    reference = step10_reference(args.verify_step10, config) if args.verify_step10 else None
    runs = run_validation(config)
    if reference is not None:
        verify_runs(runs, reference)
        print(f"All {len(runs)} validation runs match Step 10.")
    by_fold = runs.groupby("fold")[exp.SCORES].mean()
    print(by_fold.to_string())
    print("Validation mean across folds")
    print(by_fold.mean().to_string())


if __name__ == "__main__":
    main()
