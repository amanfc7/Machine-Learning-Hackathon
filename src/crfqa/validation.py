"""Validation against the sample ground truth.

This is the ONLY module that reads ``sample_groundtruth/``. It runs after every
method output (energies, rankings, submission, heatmaps, ROIs, triage queue) has
been written, and nothing it computes feeds back into the method.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import CRFQAConfig
from .crf_energy import ContrastModel, prediction_reliability
from .loaders import VolumeEntry, load_binary_mask, normalize_volume, read_volume
from .metrics import dice_scores, histogram_counts, roc_from_counts, triage_curve
from .spatial import spatial_error_maps
from .triage import roi_capture

MAP_NAMES = ("heatmap", "edge_residual", "belief_shift", "disagreement")


def validate_volume(
    entry: VolumeEntry, selected: int, rois: list[dict], preview_z: int,
    config: CRFQAConfig, output_dir: Path,
) -> dict:
    """Dice of every candidate + localisation quality of the selected candidate's maps."""
    if entry.ground_truth_path is None:
        raise ValueError(f"{entry.volume_id} has no ground truth.")
    cache = output_dir / "cache" / f"{entry.volume_id}_validation.json"
    if cache.is_file():
        record = json.loads(cache.read_text())
        if record.get("selected_index") == selected and record.get("preview_z") == preview_z:
            return record
    started = time.perf_counter()
    image = normalize_volume(read_volume(entry.image_path), config.preprocess.clip_percentiles)
    predictions = np.stack([load_binary_mask(p, image.shape) for _, p in entry.predictions])
    reference = load_binary_mask(entry.ground_truth_path, image.shape)

    # Re-derive the method's maps exactly as the method computed them (GT-free code path).
    contrast = ContrastModel.build(image, config.preprocess, config.energy)
    weights = prediction_reliability(predictions)
    maps = spatial_error_maps(contrast, predictions, weights, selected, config.energy, config.spatial)

    mask = predictions[selected]
    error = mask ^ reference
    localisation = {}
    for name in MAP_NAMES:
        positives, negatives, _ = histogram_counts(maps[name], error)
        fpr, tpr, auroc = roc_from_counts(positives, negatives)
        fractions, capture = triage_curve(maps[name], error)
        keep = np.linspace(0, len(fpr) - 1, 256).astype(int)
        localisation[name] = {
            "auroc": auroc,
            "roc_fpr": fpr[keep].tolist(),
            "roc_tpr": tpr[keep].tolist(),
            "triage_fraction": fractions.tolist(),
            "triage_capture": capture.tolist(),
            "capture_at_5pct": float(np.interp(0.05, fractions, capture)),
        }
    record = {
        "volume_id": entry.volume_id,
        "selected_index": selected,
        "preview_z": preview_z,
        "dice": dice_scores(predictions, reference).tolist(),
        "localization": localisation,
        "error_fraction": float(error.mean()),
        "false_negative_fraction_of_error": float((reference & ~mask).sum() / max(error.sum(), 1)),
        **roi_capture(rois, error),
        "seconds": time.perf_counter() - started,
    }
    np.savez_compressed(output_dir / "previews" / f"{entry.volume_id}_gt.npz",
                        reference=reference[preview_z])
    cache.write_text(json.dumps(record))
    print(f"  validated {entry.volume_id} ({record['seconds']:.0f}s)", flush=True)
    return record
