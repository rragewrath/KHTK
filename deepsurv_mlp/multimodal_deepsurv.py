"""DeepSurv với hai nhánh lâm sàng và MRI đã qua tiền xử lý.

Chạy từ thư mục gốc bằng python -m deepsurv_mlp.multimodal_deepsurv --fold 1

    data = load_fold(1)
    model = MultimodalDeepSurv(fusion="attention").fit(data.train, data.validation)
    risk = model.predict_risk(data.validation)
    survival = model.predict_survival(data.validation, [12, 24, 36])
    weights = model.predict_weights(data.validation)

save/load lưu mạng và hazard nền. Đầu vào khi dự báo phải được biến đổi
bằng đúng hai pipeline của tập train, kể cả sau khi nạp lại mô hình.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from torch import Tensor, nn

if __package__:
    from .deepsurv import DeepSurv, _MLP, cox_ph_loss
    from .fusion.additive_attention import AdditiveAttentionFusion
    from .fusion.attention_fusion import AttentionFusion
    from .fusion.early_fusion import EarlyFusion
    from .fusion.encoders import ModalityEncoders
    from .fusion.gated_fusion import GatedFusion
    from .fusion.global_weighted_fusion import GlobalWeightedFusion
    from .fusion.inputs import FusionSplit, load_fold
    from .fusion.mean_fusion import MeanFusion
    from .fusion.regularization import MASK_SEED_OFFSET, attention_kl, drop_modality, validate_regularization
    from .fusion.residual_attention import ResidualAttentionFusion
    from .metrics import concordance_index
else:  # Chạy trực tiếp file trong PyCharm.
    from deepsurv import DeepSurv, _MLP, cox_ph_loss
    from fusion.additive_attention import AdditiveAttentionFusion
    from fusion.attention_fusion import AttentionFusion
    from fusion.early_fusion import EarlyFusion
    from fusion.encoders import ModalityEncoders
    from fusion.gated_fusion import GatedFusion
    from fusion.global_weighted_fusion import GlobalWeightedFusion
    from fusion.inputs import FusionSplit, load_fold
    from fusion.mean_fusion import MeanFusion
    from fusion.regularization import MASK_SEED_OFFSET, attention_kl, drop_modality, validate_regularization
    from fusion.residual_attention import ResidualAttentionFusion
    from metrics import concordance_index


FUSIONS = {
    "early": EarlyFusion,
    "mean": MeanFusion,
    "global_weighted": GlobalWeightedFusion,
    "gated": GatedFusion,
    "attention": AttentionFusion,
    "additive": AdditiveAttentionFusion,
    "residual": ResidualAttentionFusion,
}


class MultimodalRiskNet(nn.Module):
    """Huấn luyện đồng thời hai encoder, lớp fusion và mạng dự báo log-risk."""

    def __init__(self, clinical_dim, mri_dim, *, fusion="attention", embedding_dim=8,
                 hidden=(8,), dropout=0.1, activation="tanh", batch_norm=False):
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f"Unknown fusion method {fusion!r}. Choose from {tuple(FUSIONS)}.")
        self.input_dims = (clinical_dim, mri_dim)
        self.encoders = ModalityEncoders(clinical_dim, mri_dim, embedding_dim)
        self.fusion = FUSIONS[fusion](embedding_dim)
        self.head = _MLP(self.fusion.output_dim, hidden, dropout, activation, batch_norm)

    def forward(self, clinical: Tensor, mri: Tensor | None = None, *, return_weights=False):
        if mri is None:
            # DeepSurv dùng chung chỉ số batch. Tách hai nhánh trước khi mã hóa.
            clinical, mri = torch.split(clinical, self.input_dims, dim=1)
        c, m = self.encoders(clinical, mri)
        fused, weights = self.fusion(c, m, return_weights=True)
        risk = self.head(fused)
        return (risk, weights) if return_weights else risk


def _check_split(split: FusionSplit, name: str):
    n = len(split.rid)
    if split.rid.shape != (n,) or len(np.unique(split.rid)) != n:
        raise ValueError(f"{name}: expected one row per RID.")
    if any(x.ndim != 2 or x.shape[0] != n for x in (split.clinical, split.mri)):
        raise ValueError(f"{name}: both feature matrices must align with RID.")
    if split.time.shape != (n,) or split.event.shape != (n,):
        raise ValueError(f"{name}: time and event must have one value per RID.")
    if not np.isfinite(split.time).all() or (split.time <= 0).any():
        raise ValueError(f"{name}: follow-up times must be positive and finite.")
    if not np.isin(split.event, [0, 1]).all() or not split.event.any():
        raise ValueError(f"{name}: expected binary outcomes and at least one event.")


class MultimodalDeepSurv(DeepSurv):
    """Dùng lại Cox loss, early stopping và ước lượng Breslow của DeepSurv.

    fit nhận FusionSplit. Các hàm predict nhận FusionSplit hoặc cặp mảng
    (clinical, mri) đã qua tiền xử lý, không cần nhãn khi dự báo.
    """

    def __init__(self, fusion="attention", *, embedding_dim=8, hidden=(8,), activation="tanh",
                 max_epochs=200, patience=25, weight_decay=1e-3,
                 clinical_dim=None, mri_dim=None, attention_lambda=0.0, modality_dropout=0.0, **kwargs):
        super().__init__(hidden=hidden, activation=activation, max_epochs=max_epochs,
                         patience=patience, weight_decay=weight_decay, **kwargs)
        if fusion not in FUSIONS:
            raise ValueError(f"Unknown fusion method {fusion!r}. Choose from {tuple(FUSIONS)}.")
        if self.max_epochs < 1 or self.patience < 1:
            raise ValueError("max_epochs and patience must be positive.")
        if self.monitor not in ("loss", "cindex"):
            raise ValueError("monitor must be 'loss' or 'cindex'.")
        validate_regularization(attention_lambda, modality_dropout)
        if attention_lambda and not issubclass(FUSIONS[fusion], AttentionFusion):
            raise ValueError("The KL penalty requires an attention fusion layer.")
        self.attention_lambda = attention_lambda
        self.modality_dropout = modality_dropout
        self.fusion = fusion
        self.embedding_dim = embedding_dim
        self.clinical_dim = clinical_dim
        self.mri_dim = mri_dim

    def _model_config(self):
        return dict(super()._model_config(), fusion=self.fusion, embedding_dim=self.embedding_dim,
                    clinical_dim=self.clinical_dim, mri_dim=self.mri_dim)

    def _build_model(self):
        return MultimodalRiskNet(**self._model_config())

    def _checkpoint_config(self):
        return dict(self._model_config(), attention_lambda=self.attention_lambda,
                    modality_dropout=self.modality_dropout)

    def _training_loss(self, features, time, event):
        if not (self.attention_lambda or self.modality_dropout):
            return super()._training_loss(features, time, event)
        c, m = torch.split(features, self.model_.input_dims, dim=1)
        complete = None
        if self.modality_dropout:
            c, m, complete = drop_modality(c, m, self.modality_dropout, generator=self._mask_rng)
        risk, weights = self.model_(c, m, return_weights=True)
        loss = cox_ph_loss(risk, time, event)
        if self.attention_lambda:
            loss = loss + self.attention_lambda * attention_kl(weights, complete)
        return loss

    def _feature_tensor(self, X):
        c, m = (X.clinical, X.mri) if isinstance(X, FusionSplit) else X
        if c.ndim != 2 or m.ndim != 2 or len(c) != len(m):
            raise ValueError("Expected paired clinical and MRI matrices with equal row counts.")
        if (c.shape[1], m.shape[1]) != (self.clinical_dim, self.mri_dim):
            raise ValueError("Clinical or MRI feature count differs from training.")
        if not np.isfinite(c).all() or not np.isfinite(m).all():
            raise ValueError("Features must be finite after preprocessing.")
        # Chỉ đóng gói hai ma trận để luôn lấy cùng người trong mỗi batch.
        return super()._feature_tensor(np.concatenate((c, m), axis=1))

    def fit(self, train: FusionSplit, validation: FusionSplit | None = None):
        _check_split(train, "train")
        if validation is not None:
            _check_split(validation, "validation")
            if np.intersect1d(train.rid, validation.rid).size:
                raise ValueError("Training and validation RID sets overlap.")
        dims = (train.clinical.shape[1], train.mri.shape[1])
        if any(d is not None and d != width for d, width in zip((self.clinical_dim, self.mri_dim), dims)):
            raise ValueError("Input dimensions do not match training features.")
        self.clinical_dim, self.mri_dim = dims
        if self.modality_dropout:
            # Luồng riêng để không thay đổi khởi tạo mạng hay dropout của MLP.
            self._mask_rng = torch.Generator(device=self.device).manual_seed(self.seed + MASK_SEED_OFFSET)
        if validation is None:
            return super().fit(train, train.time, train.event)
        return super().fit(train, train.time, train.event, validation, validation.time, validation.event)

    @torch.inference_mode()
    def predict_weights(self, X) -> np.ndarray | None:
        """Hai cột [lâm sàng, MRI]. Residual trả softmax trước đường tắt, Early trả None."""
        self.model_.eval()
        _, weights = self.model_(self._feature_tensor(X), return_weights=True)
        return None if weights is None else weights.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Train on one fold and report validation only.")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--fusion", choices=[*FUSIONS, "all"], default="all")
    parser.add_argument("--n-components", type=int, default=5)
    parser.add_argument("--embedding-dim", type=int, default=8)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--attention-lambda", type=float, default=0.)
    parser.add_argument("--modality-dropout", type=float, default=0.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.attention_lambda and args.fusion not in ("attention", "additive", "residual"):
        parser.error("--attention-lambda requires --fusion attention, additive or residual")

    data = load_fold(args.fold, n_components=args.n_components)
    train, val = data.train, data.validation
    print(f"Fold {args.fold} | train={len(train.rid)} validation={len(val.rid)} "
          f"validation events={val.event.sum()} seed={args.seed}")
    for method in (FUSIONS if args.fusion == "all" else [args.fusion]):
        model = MultimodalDeepSurv(
            fusion=method, embedding_dim=args.embedding_dim, seed=args.seed, device=args.device,
            max_epochs=args.max_epochs, patience=args.patience,
            attention_lambda=args.attention_lambda, modality_dropout=args.modality_dropout,
        ).fit(train, val)
        loss = model.history_["val_loss"][model.best_epoch_]
        score = concordance_index(val.time, val.event, model.predict_risk(val))
        print(f"{method:10} best_epoch={model.best_epoch_ + 1:3}  "
              f"val_cox_loss={loss:.4f}  val_cindex={score:.4f}")


if __name__ == "__main__":
    main()
