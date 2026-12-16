"""Validation metrics: ranking fidelity, error localisation and triage efficiency."""

from __future__ import annotations

import numpy as np
from scipy import stats


def dice_scores(predictions: np.ndarray, reference: np.ndarray) -> np.ndarray:
    reference = np.asarray(reference, dtype=bool)
    reference_size = np.count_nonzero(reference)
    scores = np.empty(len(predictions))
    for index, prediction in enumerate(predictions):
        denominator = np.count_nonzero(prediction) + reference_size
        scores[index] = (
            2.0 * np.count_nonzero(prediction & reference) / denominator if denominator else 1.0
        )
    return scores


def ranking_metrics(energies: np.ndarray, dice: np.ndarray) -> dict[str, float]:
    """Compare an energy ranking (lower = better) with ground-truth Dice."""
    energies, dice = np.asarray(energies, float), np.asarray(dice, float)
    order = np.argsort(energies)
    selected = int(order[0])
    if np.ptp(energies) < 1e-12 or np.ptp(dice) < 1e-12:
        spearman = kendall = float("nan")
    else:
        spearman = float(stats.spearmanr(-energies, dice).statistic)
        kendall = float(stats.kendalltau(-energies, dice).statistic)
    # NDCG with Dice gains: 1.0 means the ordering is perfect.
    discounts = 1.0 / np.log2(np.arange(2, len(dice) + 2))
    gains = dice - dice.min()
    ideal = np.sort(gains)[::-1] @ discounts
    ndcg = float(gains[order] @ discounts / ideal) if ideal > 0 else float("nan")
    return {
        "top1_accuracy": float(dice[selected] >= dice.max() - 1e-12),
        "spearman": spearman,
        "kendall_tau": kendall,
        "selected_dice": float(dice[selected]),
        "dice_regret": float(dice.max() - dice[selected]),
        "ndcg": ndcg,
    }


def histogram_counts(
    scores: np.ndarray, labels: np.ndarray, bins: int = 1024
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positive/negative counts per score bin (scores rescaled to [0, 1])."""
    scores = np.asarray(scores, dtype=np.float32).ravel()
    labels = np.asarray(labels, dtype=bool).ravel()
    low, high = float(scores.min()), float(scores.max())
    edges = np.linspace(low, high + 1e-6, bins + 1)
    index = np.clip(np.searchsorted(edges, scores, side="right") - 1, 0, bins - 1)
    positives = np.bincount(index[labels], minlength=bins)
    negatives = np.bincount(index[~labels], minlength=bins)
    return positives, negatives, edges


def roc_from_counts(positives: np.ndarray, negatives: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """ROC curve (FPR, TPR) and AUROC from binned counts (descending thresholds)."""
    tp = np.concatenate([[0], np.cumsum(positives[::-1])])
    fp = np.concatenate([[0], np.cumsum(negatives[::-1])])
    tpr = tp / max(tp[-1], 1)
    fpr = fp / max(fp[-1], 1)
    return fpr, tpr, float(np.trapezoid(tpr, fpr))


def triage_curve(
    scores: np.ndarray, labels: np.ndarray, points: int = 201
) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative fraction of error voxels captured vs fraction of volume inspected."""
    scores = np.asarray(scores, dtype=np.float32).ravel()
    labels = np.asarray(labels, dtype=bool).ravel()
    order = np.argsort(-scores, kind="stable")
    captured = np.cumsum(labels[order], dtype=np.int64)
    fractions = np.linspace(0, 1, points)
    positions = np.clip((fractions * labels.size).astype(np.int64) - 1, -1, labels.size - 1)
    curve = np.where(positions >= 0, captured[np.maximum(positions, 0)], 0)
    return fractions, curve / max(int(labels.sum()), 1)
