"""Two-tier expert-review triage: dataset risk score and Top-K ROI proposals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .crf_energy import TERM_NAMES


def global_energies(features: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Cross-tomogram comparable energy: robust z-score of each term over ALL candidates.

    Within-volume standardisation (used for ranking) erases between-volume
    differences, so risk uses one dataset-wide median/MAD scale per term.
    """
    columns = [f"phi_{name}" for name in TERM_NAMES]
    values = features[columns].to_numpy(dtype=np.float64)
    centre = np.median(values, axis=0)
    scale = 1.4826 * np.median(np.abs(values - centre), axis=0)
    scale[scale < 1e-12] = 1.0
    return pd.Series(((values - centre) / scale) @ weights, index=features.index)


def risk_table(rankings: pd.DataFrame, weights: np.ndarray, risk_lambda: float) -> pd.DataFrame:
    """Risk(x) = Var_k E_w(y_k|x) + lambda * min_k E_w(y_k|x)  (higher = review first)."""
    rankings = rankings.assign(global_energy=global_energies(rankings, weights))
    rows = []
    for volume_id, group in rankings.groupby("volume_id", sort=True):
        energy = group["global_energy"].to_numpy()
        rows.append({
            "volume_id": volume_id,
            "energy_variance": float(np.var(energy)),
            "minimum_energy": float(np.min(energy)),
        })
    table = pd.DataFrame(rows)
    # Put both components on unit scale before mixing so lambda is interpretable.
    variance = table["energy_variance"] / max(table["energy_variance"].std(), 1e-12)
    minimum = table["minimum_energy"] / max(table["minimum_energy"].std(), 1e-12)
    table["risk_score"] = variance + risk_lambda * minimum
    table = table.sort_values("risk_score", ascending=False).reset_index(drop=True)
    table.insert(0, "review_priority", np.arange(1, len(table) + 1))
    return table


def propose_rois(
    heatmap: np.ndarray,
    count: int = 3,
    window: tuple[int, int, int] = (64, 64, 64),
    downsample: int = 4,
) -> list[dict[str, object]]:
    """Top-K non-overlapping windows by mean heatmap, via a 3D integral image."""
    if heatmap.ndim != 3:
        raise ValueError("ROI proposals require a 3D heatmap.")
    stride = max(1, int(downsample))
    padding = tuple((-size) % stride for size in heatmap.shape)
    coarse = np.pad(heatmap, tuple((0, p) for p in padding), mode="edge")
    coarse = coarse.reshape(
        coarse.shape[0] // stride, stride, coarse.shape[1] // stride, stride,
        coarse.shape[2] // stride, stride,
    ).mean(axis=(1, 3, 5), dtype=np.float64)
    window_coarse = tuple(
        min(max(1, int(np.ceil(size / stride))), extent)
        for size, extent in zip(window, coarse.shape)
    )
    integral = np.pad(coarse, ((1, 0), (1, 0), (1, 0)))
    for axis in range(3):
        integral = integral.cumsum(axis=axis)
    wz, wy, wx = window_coarse
    sums = (
        integral[wz:, wy:, wx:] - integral[:-wz, wy:, wx:] - integral[wz:, :-wy, wx:]
        - integral[wz:, wy:, :-wx] + integral[:-wz, :-wy, wx:] + integral[:-wz, wy:, :-wx]
        + integral[wz:, :-wy, :-wx] - integral[:-wz, :-wy, :-wx]
    )
    scores = sums / np.prod(window_coarse)
    proposals = []
    for _ in range(count):
        flat = int(np.argmax(scores))
        if not np.isfinite(scores.flat[flat]):
            break
        corner = np.unravel_index(flat, scores.shape)
        start = [int(c) * stride for c in corner]
        end = [min(s + w, extent) for s, w, extent in zip(start, window, heatmap.shape)]
        proposals.append({
            "start_zyx": start,
            "end_zyx": end,
            "mean_error": float(scores.flat[flat]),
        })
        # Suppress windows overlapping the selection by more than 50% in every axis.
        lo = [max(0, c - w // 2) for c, w in zip(corner, window_coarse)]
        hi = [c + w // 2 + 1 for c, w in zip(corner, window_coarse)]
        scores[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = -np.inf
    return proposals


def roi_capture(rois: list[dict], error: np.ndarray) -> dict[str, float]:
    """Fraction of true error voxels and of the volume covered by the ROIs."""
    covered = np.zeros(error.shape, dtype=bool)
    for roi in rois:
        covered[tuple(slice(s, e) for s, e in zip(roi["start_zyx"], roi["end_zyx"]))] = True
    total = max(int(error.sum()), 1)
    return {
        "roi_volume_fraction": float(covered.mean()),
        "roi_error_capture": float(np.count_nonzero(error & covered) / total),
        "roi_error_density_ratio": float(
            (np.count_nonzero(error & covered) / max(covered.sum(), 1)) / max(error.mean(), 1e-12)
        ),
    }
