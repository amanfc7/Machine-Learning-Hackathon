"""CRF term weighting: fixed (GT-free) and calibrated (GT-fitted), plus evaluation.

The main method, CRF-QA, learns nothing: E = sum_t w_t z_t with the fixed weights
from the config (equal by default). The comparison method "CRF-QA (calibrated)"
fits non-negative weights to ground-truth Dice with a pairwise ranking loss. It is
evaluated leave-one-volume-out, so every GT volume is scored with weights fitted on
the *other* GT volumes. It is computed only in the validation stage and never
changes the GT-free submission.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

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


CALIBRATED = "CRF-QA (calibrated)"
METRIC_KEYS = ("top1_accuracy", "spearman", "kendall_tau", "selected_dice", "dice_regret", "ndcg")


def _ranking_pairs(features: np.ndarray, dice: np.ndarray, tie: float) -> tuple[np.ndarray, np.ndarray]:
    """Differences z_j - z_i for every pair where candidate i has higher Dice than j, and |dDice|."""
    z = standardize_within_volume(features)
    i, j = np.nonzero(dice[:, None] - dice[None, :] > tie)
    return z[j] - z[i], dice[i] - dice[j]


def fit_calibrated_weights(volumes: list[dict], l2: float = 1e-2, tie: float = 1e-4) -> np.ndarray:
    """Non-negative pairwise logistic ranking on GT Dice (RankNet-style).

    For every GT volume and every pair (i better than j by Dice) we want
    E_i < E_j, i.e. w . (z_j - z_i) > 0. Loss per volume: Dice-gap-weighted mean of
    softplus(-w . d); volumes count equally; L2 keeps |w| finite; w >= 0 keeps every
    term a penalty. Weights are returned normalised to sum 1 (ranking is scale-free).
    """
    blocks = [_ranking_pairs(v["features"], np.asarray(v["dice"], dtype=np.float64), tie) for v in volumes]
    blocks = [(d, g / g.sum()) for d, g in blocks if len(g)]
    if not blocks:
        return np.full(len(TERM_NAMES), 1.0 / len(TERM_NAMES))

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad = l2 * w @ w, 2 * l2 * w
        for d, g in blocks:
            margin = d @ w
            value += np.sum(g * np.logaddexp(0.0, -margin)) / len(blocks)
            grad -= (d.T @ (g / (1.0 + np.exp(margin)))) / len(blocks)
        return value, grad

    start = np.full(len(TERM_NAMES), 1.0)
    result = minimize(loss, start, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * len(TERM_NAMES))
    w = np.clip(result.x, 0.0, None)
    return w / w.sum() if w.sum() > 1e-12 else np.full(len(TERM_NAMES), 1.0 / len(TERM_NAMES))


def evaluate_calibrated(annotated: list[dict]) -> dict:
    """Leave-one-volume-out evaluation of the calibrated energy (needs >= 2 GT volumes)."""
    per_volume = []
    if len(annotated) >= 2:
        for k, volume in enumerate(annotated):
            fold = fit_calibrated_weights(annotated[:k] + annotated[k + 1:])
            scores = energy_scores(volume["features"], fold)
            per_volume.append({
                "volume_id": volume["volume_id"],
                "selected_index": int(np.argmin(scores)),
                "fold_weights": fold.tolist(),
                **ranking_metrics(scores, volume["dice"]),
            })
    summary = {key: (float(np.nanmean([item[key] for item in per_volume])) if per_volume else float("nan"))
               for key in METRIC_KEYS}
    return {"weights": fit_calibrated_weights(annotated).tolist(), "volumes": per_volume,
            "protocol": "leave-one-volume-out", **summary}


def evaluate_methods(annotated: list[dict], weights) -> dict:
    """Ablation table on GT volumes: fixed-weight term subsets, plus the calibrated comparison."""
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
        summary = {key: float(np.nanmean([item[key] for item in per_volume])) for key in METRIC_KEYS}
        results[method.name] = {"weights": method_weights.tolist(), "volumes": per_volume, **summary}
    results[CALIBRATED] = evaluate_calibrated(annotated)
    return results
