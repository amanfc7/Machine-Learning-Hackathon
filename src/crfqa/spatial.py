"""Voxel-level spatial error maps: Potts edge residuals + mean-field belief shift."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .config import EnergyConfig, SpatialConfig
from .crf_energy import (
    ContrastModel,
    appearance_logit,
    face_views,
    fit_core_mixtures,
    weighted_consensus,
)


def edge_residual_map(mask: np.ndarray, contrast: ContrastModel) -> np.ndarray:
    """e_i = sum_{j in N(i)} psi_p(y_i, y_j | x): Potts penalty of label cuts at i."""
    residual = np.zeros(mask.shape, dtype=np.float32)
    for axis, weight in enumerate(contrast.axis_weights):
        low, high = face_views(mask.ndim, axis)
        cut = (mask[low] != mask[high]).astype(np.float32)
        cut *= contrast.face_affinity[axis]
        cut *= np.float32(weight)
        residual[low] += cut
        residual[high] += cut
    return residual


def mean_field_belief_shift(
    mask: np.ndarray,
    contrast: ContrastModel,
    consensus: np.ndarray,
    unary_appearance: np.ndarray,
    config: SpatialConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """KL(Q_CRF || y*) per voxel after a few separable-Gaussian mean-field updates.

    The unary combines the leave-one-out consensus prior with the appearance
    log-likelihood ratio; the pairwise message is a separable Gaussian filter of
    the current belief, gated by the contrast affinity so smoothing does not leak
    across genuine image edges. Because y* is one-hot, KL(Q||y*) reduces to
    -log Q_i(y*_i). Returns (belief shift, final foreground marginal Q).
    """
    prior = np.clip(consensus, 1e-3, 1.0 - 1e-3)
    unary = np.log(prior) - np.log1p(-prior)
    unary += unary_appearance
    np.clip(unary, -8.0, 8.0, out=unary)
    gate = np.exp(-0.5 * (contrast.gradient / contrast.sigma) ** 2).astype(np.float32)
    sigma = tuple(config.mean_field_sigma_zyx)[-mask.ndim:]
    probability = 1.0 / (1.0 + np.exp(-unary))
    for _ in range(config.mean_field_updates):
        message = ndimage.gaussian_filter(2.0 * probability - 1.0, sigma, mode="nearest")
        logits = unary + np.float32(config.mean_field_strength) * gate * message
        probability = 1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))
    selected = np.where(mask, probability, 1.0 - probability)
    shift = -np.log(np.clip(selected, 1e-6, 1.0)).astype(np.float32)
    return shift, probability.astype(np.float32)


def _robust_unit(values: np.ndarray, percentile: float = 99.5) -> np.ndarray:
    scale = float(np.percentile(values[::2], percentile)) if values.size else 1.0
    return np.clip(values / max(scale, 1e-6), 0.0, 1.0)


def spatial_error_maps(
    image_contrast: ContrastModel,
    predictions: np.ndarray,
    model_weights: np.ndarray,
    selected: int,
    energy: EnergyConfig,
    config: SpatialConfig,
) -> dict[str, np.ndarray]:
    """Edge residual, belief shift and combined heatmap for candidate ``selected``."""
    mask = predictions[selected]
    consensus = weighted_consensus(predictions, model_weights, exclude=selected)
    mixtures = fit_core_mixtures(
        image_contrast.smoothed, consensus, energy.core_agreement, energy.gmm_components
    )
    logit = appearance_logit(image_contrast.smoothed, mixtures)
    edge = edge_residual_map(mask, image_contrast)
    shift, marginal = mean_field_belief_shift(mask, image_contrast, consensus, logit, config)
    del logit
    heatmap = np.float32(config.edge_weight) * _robust_unit(edge)
    heatmap += np.float32(1.0 - config.edge_weight) * _robust_unit(shift)
    full_consensus = weighted_consensus(predictions, model_weights)
    # Baseline map: Bernoulli entropy of the ensemble (pure disagreement).
    p = np.clip(full_consensus, 1e-4, 1 - 1e-4)
    disagreement = -(p * np.log2(p) + (1 - p) * np.log2(1 - p)).astype(np.float32)
    return {
        "heatmap": heatmap.astype(np.float32),
        "edge_residual": edge,
        "belief_shift": shift,
        "marginal": marginal,
        "disagreement": disagreement,
    }


def spatial_label_maps(
    image: np.ndarray,
    labels: np.ndarray,
    selected: int,
    classes: list[int],
    energy: EnergyConfig,
    preprocess,
    config: SpatialConfig,
) -> dict[str, np.ndarray]:
    """Multi-class maps: per-class binary maps combined by voxel-wise maximum."""
    from .crf_energy import prediction_reliability

    contrast = ContrastModel.build(image, preprocess, energy)
    combined: dict[str, np.ndarray] = {}
    for value in classes:
        predictions = labels == value
        weights = prediction_reliability(predictions)
        maps = spatial_error_maps(contrast, predictions, weights, selected, energy, config)
        for name, array in maps.items():
            combined[name] = array if name not in combined else np.maximum(combined[name], array)
        del maps, predictions
    return combined
