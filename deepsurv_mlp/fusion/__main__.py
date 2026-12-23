"""Chạy python -m deepsurv_mlp.fusion để kiểm tra các cách fusion trên cùng dữ liệu."""

import argparse

import torch

from ..multimodal_deepsurv import FUSIONS
from .encoders import ModalityEncoders
from .inputs import load_fold


def main():
    parser = argparse.ArgumentParser(description="Check fusion shapes without training.")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--n-components", type=int, default=5)
    parser.add_argument("--embedding-dim", type=int, default=8)
    args = parser.parse_args()
    data = load_fold(args.fold, n_components=args.n_components)
    encoders = ModalityEncoders.from_split(data.train, args.embedding_dim).eval()
    layers = [cls(args.embedding_dim).eval() for cls in FUSIONS.values()]

    print(f"Fold {args.fold} | Untrained encoders and fusion layers")
    with torch.inference_mode():
        for role, split in (("train", data.train), ("validation", data.validation)):
            clinical, mri = encoders.encode_split(split)
            for layer in layers:
                fused, weights = layer(clinical, mri, return_weights=True)
                name = type(layer).__name__
                if fused.shape != (len(split.rid), layer.output_dim) or not torch.isfinite(fused).all():
                    raise ValueError(f"Invalid {name} output on {role}.")
                if weights is not None:
                    torch.testing.assert_close(weights.sum(dim=1), torch.ones_like(weights[:, 0]))
                shape = tuple(weights.shape) if weights is not None else "-"
                print(f"{role:10} {name:16} fused={tuple(fused.shape)}  weights={shape}")


if __name__ == "__main__":
    main()
