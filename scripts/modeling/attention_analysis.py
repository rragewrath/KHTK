"""Chẩn đoán attention theo lượt huấn luyện và theo fold trên validation."""

from copy import deepcopy
from itertools import combinations

import numpy as np
import pandas as pd

from deepsurv_mlp.multimodal_deepsurv import FUSIONS
from scripts.modeling import run_fusion_experiment as experiment


MODELS = ("attention", "additive", "residual")
BINS = np.linspace(0, 1, 11)


def rank_correlation(x, y):
    """Spearman với hạng trung bình khi bằng nhau. Hằng số không có thứ hạng."""
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(pd.Series(x).rank(), pd.Series(y).rank())[0, 1])


def distribution(weights):
    """Mỗi nguồn có mười khoảng, tính theo tỷ lệ trong cùng lượt."""
    rows = []
    for col, source in enumerate(("clinical", "mri")):
        counts, _ = np.histogram(weights[:, col], bins=BINS)
        for i, count in enumerate(counts):
            rows.append(dict(source=source, left=BINS[i], right=BINS[i + 1],
                             fraction=count / len(weights)))
    return rows


def weight_alignment(mri_weight, clinical_change, mri_change):
    """Đối chiếu trọng số gốc với độ thay đổi tuyệt đối của log-risk khi che nguồn."""
    gap = mri_change - clinical_change
    # Loại các trường hợp hòa của cả hai phép so sánh, kể cả ở đối chứng.
    valid = (np.abs(mri_weight - .5) > 1e-7) & (np.abs(gap) > 1e-7)
    match = (mri_weight[valid] > .5) == (gap[valid] > 0)
    return dict(
        rho_mri=rank_correlation(mri_weight, mri_change),
        rho_clinical=rank_correlation(1 - mri_weight, clinical_change),
        rho_gap=rank_correlation(mri_weight, gap),
        n_comparable=int(valid.sum()),
        agreement=match.mean() if valid.any() else np.nan,
        always_clinical=(gap[valid] < 0).mean() if valid.any() else np.nan,
    )


def seed_stability(mri_weights, risks):
    """Hai ma trận (seed, người) dùng cùng thứ tự của một FusionSplit duy nhất."""
    w = np.asarray(mri_weights, dtype=float)
    r = np.asarray(risks, dtype=float)
    if w.ndim != 2 or w.shape != r.shape or w.shape[0] < 2 or w.shape[1] < 2:
        raise ValueError("Expected aligned weights and risks from at least two seeds and people.")
    if not np.isfinite(w).all() or not np.isfinite(r).all() or (w < 0).any() or (w > 1).any():
        raise ValueError("Invalid weights or risks.")
    pairs = []
    for a, b in combinations(range(len(w)), 2):
        pairs.append(dict(seed_a=a, seed_b=b, rho_weight=rank_correlation(w[a], w[b]),
                          rho_risk=rank_correlation(r[a], r[b])))
    correlations = pd.DataFrame(pairs)
    switched = (w.min(axis=0) < .5 - 1e-7) & (w.max(axis=0) > .5 + 1e-7)
    stats = dict(
        mean_person_sd=w.std(axis=0).mean(), switch_fraction=switched.mean(),
        rho_weight=correlations.rho_weight.mean(), rho_risk=correlations.rho_risk.mean(),
        valid_weight_pairs=correlations.rho_weight.count(),
        valid_risk_pairs=correlations.rho_risk.count(),
    )
    return stats, pairs


def uniform_copy(model):
    """Giữ encoder, mạng dự báo và hazard nền. Chỉ thay phép kết hợp bằng 50/50."""
    if model.fusion not in MODELS:
        raise ValueError("Expected an attention model.")
    fixed = deepcopy(model)
    # Residual cộng (w - 0.5) * z vào từng nhánh, nên w = 0.5 chính là ghép cột.
    fixed.fusion = "early" if model.fusion == "residual" else "mean"
    fixed.model_.fusion = FUSIONS[fixed.fusion](model.embedding_dim).eval()
    return fixed


def analyze_fit(model, train, validation):
    """Đánh giá nguyên trạng, che từng nguồn và bỏ biến thiên của trọng số."""
    c, m = validation.clinical, validation.mri
    weights = model.predict_weights(validation)
    stats = experiment.summarize_weights(weights)
    risk = model.predict_risk(validation)
    survival = model.predict_survival(validation, experiment.GRID)
    full = experiment.score_predictions(train, validation, risk, survival)
    changes, rows = {}, []
    # Đầu vào đã chuẩn hóa theo train. Che nguồn trước encoder, để query được tính lại.
    for condition, predictor, features in (
        ("mask_clinical", model, (np.zeros_like(c), m)),
        ("mask_mri", model, (c, np.zeros_like(m))),
        ("uniform", uniform_copy(model), (c, m)),
    ):
        changed_risk = predictor.predict_risk(features)
        changed_survival = predictor.predict_survival(features, experiment.GRID)
        scores = experiment.score_predictions(train, validation, changed_risk, changed_survival)
        changes[condition] = np.abs(changed_risk - risk)
        rows.append(dict(
            condition=condition, **scores,
            c_index_drop=full["c_index"] - scores["c_index"],
            ibs_increase=scores["ibs_0_36m"] - full["ibs_0_36m"],
            mean_abs_risk_change=changes[condition].mean(),
        ))
    alignment = weight_alignment(weights[:, 1], changes["mask_clinical"], changes["mask_mri"])
    metrics = dict(best_epoch=model.best_epoch_ + 1, **full, **stats, **alignment)
    return metrics, rows, weights, risk
