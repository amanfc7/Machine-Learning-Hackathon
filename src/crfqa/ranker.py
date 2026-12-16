"""Ground-truth-free ranking with fixed CRF term weights, plus GT-based evaluation.

No weights are learned: the energy E = sum_t w_t z_t uses the fixed weights from
the config (equal by default). Ground truth is used only to *evaluate* rankings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .crf_energy import TERM_NAMES
from .metrics import ranking_metrics


def standardize_within_volume(features: np.ndarray) -> np.ndarray:
    """Centre on the median and scale by the std of the K candidates.

    Only within-tomogram differences matter for ranking (Z(x) cancels), so each
    term is put on a comparable scale per tomogram before weighting.
    """
    centre = np.median(features, axis=0)
    scale = np.std(features, axis=0)
    scale[scale < 1e-12] = 1.0
    return (features - centre) / scale


def energy_scores(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return standardize_within_volume(features) @ np.asarray(weights, dtype=np.float64)


def normalized_weights(weights, mask=None) -> np.ndarray:
    """Restrict fixed weights to the terms in ``mask`` and renormalise to sum 1."""
    weights = np.asarray(weights, dtype=np.float64).copy()
    if mask is not None:
        weights[~np.asarray(mask, dtype=bool)] = 0.0
    total = weights.sum()
    if total <= 0:
        raise ValueError("At least one term needs a positive weight.")
    return weights / total


@dataclass
class Method:
    name: str
    term_mask: tuple[bool, bool, bool, bool]


ABLATION_METHODS = (
    Method("Consensus-only", (True, False, False, False)),
    Method("Appearance-only", (False, True, False, False)),
    Method("Edge-only", (False, False, True, False)),
    Method("Physics-only", (False, False, False, True)),
    Method("Image-only CRF", (False, True, True, True)),
    Method("CRF-QA", (True, True, True, True)),
)


def evaluate_methods(annotated: list[dict], weights) -> dict:
    """Ablation table on GT tomograms. Nothing is fitted, so no cross-validation is needed."""
    results: dict[str, dict] = {}
    for method in ABLATION_METHODS:
        method_weights = normalized_weights(weights, method.term_mask)
        per_volume = []
        for volume in annotated:
            scores = energy_scores(volume["features"], method_weights)
            per_volume.append({
                "volume_id": volume["volume_id"],
                "selected_index": int(np.argmin(scores)),
                **ranking_metrics(scores, volume["dice"]),
            })
        summary = {
            key: float(np.nanmean([item[key] for item in per_volume]))
            for key in ("top1_accuracy", "spearman", "kendall_tau", "selected_dice",
                        "dice_regret", "ndcg")
        }
        results[method.name] = {"weights": method_weights.tolist(), "volumes": per_volume, **summary}
    return results
