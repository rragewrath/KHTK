"""Check fusion or run one disposable GRU/Cox update per variant on training data."""
from __future__ import annotations

import argparse

import pandas as pd
import torch

from ..dataset import FoldClinicalPreprocessor, FoldMriPreprocessor, load_embeddings_table
from ..run_phase3_ablation import DEFAULT_EMBEDDINGS, DEFAULT_TIMELINE, _collect_train_mri_vectors
from ..run_synthseg_experiment import DEFAULT_SYNTHSEG_CSV
from ..splits import build_patient_5fold_splits
from ..synthseg_features import load_synthseg_biomarker_table
from . import (
    FusionGRUSurvivalNet,
    FusionSequenceBatch,
    MaskedModalityFusion,
    assemble_fusion_sequences,
    fit_fusion_synthseg,
)


def _check_weights(inputs: dict[str, torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
    available = torch.stack(
        [inputs[k].bool() for k in ("mask_clin", "mask_medicalnet", "mask_synthseg")], dim=-1
    ) & inputs["valid_mask"].unsqueeze(-1)
    if not available.any(dim=(0, 1)).all():
        raise ValueError("The three-source check requires observations of each source in train.")
    torch.testing.assert_close(weights.sum(-1), available.any(-1).float())
    if weights[~available].ne(0).any():
        raise ValueError("Missing sources received nonzero weights.")
    return available


def _check_gradients(model: torch.nn.Module) -> None:
    for name, param in model.named_parameters():
        if param.grad is None or not torch.isfinite(param.grad).all():
            raise ValueError(f"Invalid gradient in {name}.")


def check_batch(batch: FusionSequenceBatch) -> None:
    inputs = batch.model_inputs()
    layer = MaskedModalityFusion(
        clin_dim=inputs["clin"].shape[-1], medicalnet_dim=inputs["medicalnet"].shape[-1],
    )
    fused, weights = layer(**inputs, return_weights=True)
    available = _check_weights(inputs, weights)
    observed = available.any(dim=-1)
    if fused[~observed].ne(0).any() or not torch.isfinite(fused).all():
        raise ValueError("Nonzero empty visits or non-finite fusion output.")
    # A diagnostic scalar only. No risk labels, optimizer or parameter updates.
    fused[observed].square().mean().backward()
    _check_gradients(layer)
    print(f"MedicalNet={inputs['medicalnet'].shape[-1]}D | output={tuple(fused.shape)} "
          f"| clinical/MedicalNet/SynthSeg={available.sum((0, 1)).tolist()} | OK", flush=True)


def check_gru(batch: FusionSequenceBatch) -> None:
    """Exercise the full training path on the same inputs, without scoring test data."""
    inputs = batch.model_inputs()
    valid = inputs["valid_mask"]
    for method in ("mean", "attention"):
        torch.manual_seed(42)
        model = FusionGRUSurvivalNet(
            fusion=method, clin_dim=inputs["clin"].size(-1),
            medicalnet_dim=inputs["medicalnet"].size(-1),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-3)
        # The attention query consumes additional random draws at initialization.
        torch.manual_seed(42)
        model.train()
        risk, weights = model(**inputs, return_weights=True)
        if not torch.isfinite(risk).all() or risk[~valid].ne(0).any():
            raise ValueError(f"{method}: invalid risk or nonzero padding.")
        _check_weights(inputs, weights)
        loss = batch.cox_loss(risk)
        if not torch.isfinite(loss) or loss.item() <= 0:
            raise ValueError(f"{method}: expected a finite, positive Cox loss on train.")
        loss.backward()
        _check_gradients(model)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        if grad.item() == 0:
            raise ValueError(f"{method}: all gradients are zero.")
        optimizer.step()
        model.eval()
        with torch.no_grad():
            if not torch.isfinite(model(**inputs)).all():
                raise ValueError(f"{method}: non-finite risk after optimizer step.")
        print(f"{method} | risk={tuple(risk.shape)} | weights={tuple(weights.shape)} "
              f"| one Cox update on train | OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(5), default=range(5))
    parser.add_argument("--gru", action="store_true",
                        help="Check both GRU survival models with MedicalNet PCA-32 only.")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    timeline = pd.read_csv(DEFAULT_TIMELINE, low_memory=False)
    timeline["RID"] = pd.to_numeric(timeline["RID"]).astype(int)
    split, _ = build_patient_5fold_splits(timeline, n_splits=5, seed=42)
    medicalnet = load_embeddings_table(DEFAULT_EMBEDDINGS)
    biomarkers = load_synthseg_biomarker_table(DEFAULT_SYNTHSEG_CSV)
    for fold in args.folds:
        train_ids = split.loc[split.fold != fold, "RID"]
        train = timeline[timeline.RID.isin(train_ids)]
        clinical = FoldClinicalPreprocessor(include_mri_time_delta=False).fit(train)
        synthseg = fit_fusion_synthseg(train, biomarkers)
        pca = FoldMriPreprocessor(n_components=32).fit(_collect_train_mri_vectors(train, medicalnet))
        print(f"Fold {fold} | training visits={len(train)}", flush=True)
        sources = [(pca.output_dim_, pca.transform_dict(medicalnet))]
        if not args.gru:
            sources.insert(0, (512, medicalnet))
        for dim, lookup in sources:
            batch = assemble_fusion_sequences(
                train, clinical, medicalnet_lookup=lookup, medicalnet_dim=dim,
                synthseg_biomarkers=biomarkers, synthseg_preprocessor=synthseg,
            )
            if args.gru:
                check_gru(batch)
            else:
                check_batch(batch)


if __name__ == "__main__":
    main()
