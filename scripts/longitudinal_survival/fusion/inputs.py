"""Build independent MRI masks while retaining the existing survival timeline."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ..dataset import (
    FoldClinicalPreprocessor,
    PaddedSequenceBatch,
    assemble_padded_sequences,
    canonical_image_id,
)
from ..metrics import counting_process_cox_loss
from ..synthseg_features import (
    SYNTHSEG_ALL_FEATURE_COLS,
    FoldSynthSegPreprocessor,
    attach_causal_synthseg_features,
)


@dataclass
class FusionSequenceBatch:
    """The original batch holds the clinical stream, MedicalNet and targets."""

    timeline: PaddedSequenceBatch
    synthseg: np.ndarray
    mask_synthseg: np.ndarray

    def model_inputs(self, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
        """Only features and masks go to fusion. Survival labels stay on timeline."""
        batch = self.timeline
        inputs = {
            "clin": batch.clin,
            "medicalnet": batch.mri,
            "synthseg": self.synthseg,
            "mask_clin": batch.mask_clin,
            "mask_medicalnet": batch.mask_mri,
            "mask_synthseg": self.mask_synthseg,
            "valid_mask": batch.valid_mask,
        }
        return {key: torch.as_tensor(value, device=device) for key, value in inputs.items()}

    def cox_loss(self, risk: torch.Tensor) -> torch.Tensor:
        """Use all real intervals in a full patient batch, excluding padding."""
        batch = self.timeline
        if risk.shape != batch.valid_mask.shape:
            raise ValueError("risk must match the timeline shape (B, T).")
        valid = torch.as_tensor(batch.valid_mask, dtype=torch.bool, device=risk.device)
        start, stop, event = (
            torch.as_tensor(values, device=risk.device)[valid]
            for values in (batch.t_start, batch.t_stop, batch.event_interval)
        )
        return counting_process_cox_loss(risk[valid], start, stop, event)


def _current_synthseg_mask(
    enriched: pd.DataFrame, biomarkers: dict[str, dict[str, float]],
) -> pd.Series:
    ids = enriched["mri_image_id"].map(canonical_image_id)
    return enriched["mask_mri"].astype(int).eq(1) & ids.ne("") & ids.isin(biomarkers)


def fit_fusion_synthseg(
    train_events: pd.DataFrame, biomarkers: dict[str, dict[str, float]],
) -> FoldSynthSegPreprocessor:
    """Fit normalization on observed scans only, excluding carried-forward rows."""
    enriched = attach_causal_synthseg_features(train_events, biomarkers)
    current = _current_synthseg_mask(enriched, biomarkers)
    return FoldSynthSegPreprocessor().fit(enriched.loc[current])


def assemble_fusion_sequences(
    events_df: pd.DataFrame,
    clinical_preprocessor: FoldClinicalPreprocessor,
    *,
    medicalnet_lookup: dict[str, np.ndarray] | None = None,
    medicalnet_dim: int = 512,
    synthseg_biomarkers: dict[str, dict[str, float]] | None = None,
    synthseg_preprocessor: FoldSynthSegPreprocessor | None = None,
) -> FusionSequenceBatch:
    """Assemble complete patient histories using preprocessors fitted on train.

    MedicalNet accepts raw embeddings or train-projected vectors. SynthSeg
    uses the current scan plus rates computed from earlier scans of that RID.
    A missing scan must not be replaced by a carried-forward observation.
    """
    if (synthseg_biomarkers is None) != (synthseg_preprocessor is None):
        raise ValueError("Provide both SynthSeg biomarkers and a fitted preprocessor, or neither.")
    if events_df.duplicated(["RID", "event_order"]).any():
        raise ValueError("Expected a unique (RID, event_order) for every visit.")

    timeline = assemble_padded_sequences(
        events_df, clinical_preprocessor, embeddings_lookup=medicalnet_lookup,
        mri_dim=medicalnet_dim, use_mri=medicalnet_lookup is not None,
    )
    valid = timeline.valid_mask
    mask = np.zeros_like(valid)
    values = np.zeros((*valid.shape, len(SYNTHSEG_ALL_FEATURE_COLS)), dtype=np.float32)
    if synthseg_biomarkers is not None:
        # Both assemblers sort by RID and event_order. Boolean indexing skips
        # the trailing padding for each patient in exactly that order.
        enriched = attach_causal_synthseg_features(events_df, synthseg_biomarkers)
        current = _current_synthseg_mask(enriched, synthseg_biomarkers)
        mask[valid] = current.to_numpy(dtype=bool)
        scaled = synthseg_preprocessor.transform_dataframe(enriched.loc[current])
        values[mask] = scaled.loc[:, list(SYNTHSEG_ALL_FEATURE_COLS)].to_numpy(dtype=np.float32)

    return FusionSequenceBatch(timeline, values, mask)
