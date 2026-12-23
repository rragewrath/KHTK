"""Mã hóa hai nhánh trước bước Attention Fusion.

Chạy từ thư mục gốc bằng python -m deepsurv_mlp.fusion.encoders --fold 1

Ví dụ trong vòng huấn luyện

    data = load_fold(1)
    encoders = ModalityEncoders.from_split(data.train)
    z_clinical, z_mri = encoders.encode_split(data.train)
    tokens = torch.stack((z_clinical, z_mri), dim=1)  # (N, 2, 8)
"""
from __future__ import annotations

import argparse

import torch
from torch import Tensor, nn

if __package__:
    from .inputs import FusionSplit, load_fold
else:  # Cho phép chạy trực tiếp encoders.py trong PyCharm.
    from inputs import FusionSplit, load_fold


class ModalityEncoders(nn.Module):
    """Hai phép chiếu độc lập, mỗi nhánh trả về ma trận (N, embedding_dim).

    Nhánh MRI nhận các thành phần PCA của embedding MedicalNet.
    Trọng số của cả hai nhánh sẽ được học cùng mô hình survival.
    """

    def __init__(self, clinical_dim: int = 9, mri_dim: int = 5, embedding_dim: int = 8):
        super().__init__()
        if min(clinical_dim, mri_dim, embedding_dim) < 1:
            raise ValueError("All feature dimensions must be positive.")
        self.clinical_encoder = nn.Linear(clinical_dim, embedding_dim)
        self.mri_encoder = nn.Linear(mri_dim, embedding_dim)

    @classmethod
    def from_split(cls, train: FusionSplit, embedding_dim: int = 8) -> ModalityEncoders:
        """Suy ra số cột từ train để có thể thay đổi số thành phần PCA."""
        return cls(train.clinical.shape[1], train.mri.shape[1], embedding_dim)

    def forward(self, clinical: Tensor, mri: Tensor) -> tuple[Tensor, Tensor]:
        """Hai tensor đầu vào phải có cùng thứ tự người tham gia."""
        for name, x, layer in (("clinical", clinical, self.clinical_encoder),
                               ("mri", mri, self.mri_encoder)):
            if x.ndim != 2 or x.shape[1] != layer.in_features:
                raise ValueError(
                    f"{name} must have shape (N, {layer.in_features}), got {tuple(x.shape)}."
                )
        if clinical.shape[0] != mri.shape[0]:
            raise ValueError("Clinical and MRI batches must have the same number of rows.")

        z_clinical = torch.tanh(self.clinical_encoder(clinical))
        z_mri = torch.tanh(self.mri_encoder(mri))
        return z_clinical, z_mri

    def encode_split(self, split: FusionSplit) -> tuple[Tensor, Tensor]:
        """Chuyển hai mảng NumPy sang cùng thiết bị và kiểu số với mô hình."""
        weight = self.clinical_encoder.weight
        clinical = torch.as_tensor(split.clinical, dtype=weight.dtype, device=weight.device)
        mri = torch.as_tensor(split.mri, dtype=weight.dtype, device=weight.device)
        return self(clinical, mri)


def main():
    parser = argparse.ArgumentParser(description="Check encoder shapes without training.")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--n-components", type=int, default=5)
    parser.add_argument("--embedding-dim", type=int, default=8)
    args = parser.parse_args()

    data = load_fold(args.fold, n_components=args.n_components)
    encoders = ModalityEncoders.from_split(data.train, args.embedding_dim).eval()
    print(f"Fold {args.fold} | {sum(p.numel() for p in encoders.parameters())} parameters")
    with torch.inference_mode():
        for role, split in (("train", data.train), ("validation", data.validation)):
            z_clinical, z_mri = encoders.encode_split(split)
            tokens = torch.stack((z_clinical, z_mri), dim=1)
            if not torch.isfinite(tokens).all():
                raise ValueError(f"Non-finite encoder output on {role}.")
            print(f"{role:10} clinical {split.clinical.shape} -> {tuple(z_clinical.shape)}  "
                  f"MRI {split.mri.shape} -> {tuple(z_mri.shape)}  tokens={tuple(tokens.shape)}")


if __name__ == "__main__":
    main()
