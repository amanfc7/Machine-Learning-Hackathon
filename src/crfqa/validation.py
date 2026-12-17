"""Validation against ground truth (sample_groundtruth/ volumes or FIB-SEM key.csv).

This is the ONLY module that reads ground truth. It runs after every method
output (energies, rankings, submission, heatmaps, ROIs, triage queue) has been
written, and nothing it computes feeds back into the method. The GT path is
handed in explicitly by the pipeline's validation stage.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import CRFQAConfig
from .loaders import VolumeEntry, load_labels
from .metrics import histogram_counts, roc_from_counts, triage_curve
from .triage import roi_capture

CACHE_VERSION = 2  # bump when the validation record changes
MAP_NAMES = ("heatmap", "edge_residual", "belief_shift", "disagreement")


def _roi_mask_counts(rois: list[dict], error: np.ndarray, z0: int) -> tuple[int, int]:
    """(# error voxels, # voxels) inside the ROIs, for the slab starting at z0."""
    covered = np.zeros(error.shape, dtype=bool)
    for roi in rois:
        (a0, b0, c0), (a1, b1, c1) = roi["start_zyx"], roi["end_zyx"]
        lo, hi = max(a0 - z0, 0), min(a1 - z0, error.shape[0])
        if lo < hi:
            covered[lo:hi, b0:b1, c0:c1] = True
    return int(np.count_nonzero(error & covered)), int(covered.sum())


def validate_volume(
    entry: VolumeEntry, gt_path: Path, selected: int, classes: list[int], rois: list[dict],
    preview_z: int, config: CRFQAConfig, output_dir: Path,
) -> dict:
    """Macro Dice of every candidate + localisation quality of the selected candidate's maps."""
    from .pipeline import VolumeReader, _maps  # method code path, reused verbatim

    cache = output_dir / "cache" / f"{entry.volume_id}_validation.json"
    if cache.is_file():
        record = json.loads(cache.read_text())
        if (record.get("version") == CACHE_VERSION and record.get("selected_index") == selected
                and record.get("preview_z") == preview_z and record.get("rois") == rois):
            return record
    started = time.perf_counter()
    reader = VolumeReader(entry, config)
    stride = max(1, config.spatial.validation_stride)
    candidates = len(entry.predictions)
    stats: dict[int, np.ndarray] = {}  # class -> (K, 3): intersection, |pred|, |gt|
    samples = {name: [] for name in MAP_NAMES}
    error_samples, error_total, voxels = [], 0, 0
    roi_error = roi_voxels = 0
    for z0, z1 in reader.ranges():
        image, labels, maps = _maps(reader, z0, z1, selected, classes)
        reference = load_labels(gt_path, image.shape, (z0, z1))
        present = set(int(v) for v in np.unique(reference) if v != 0) | set(classes)
        for value in present:
            gt_mask = reference == value
            table = stats.setdefault(value, np.zeros((candidates, 3), dtype=np.int64))
            for k in range(candidates):
                pred_mask = labels[k] == value
                table[k] += (np.count_nonzero(pred_mask & gt_mask), np.count_nonzero(pred_mask),
                             np.count_nonzero(gt_mask))
        error = labels[selected] != reference
        error_total += int(error.sum())
        voxels += error.size
        e, v = _roi_mask_counts(rois, error, z0)
        roi_error, roi_voxels = roi_error + e, roi_voxels + v
        view = (slice(None, None, stride),) * error.ndim
        error_samples.append(error[view].ravel())
        for name in MAP_NAMES:
            samples[name].append(maps[name][view].ravel())
        if z0 <= preview_z < z1:
            np.savez_compressed(output_dir / "previews" / f"{entry.volume_id}_gt.npz",
                                reference=reference[preview_z - z0])
        del image, labels, maps, reference, error

    dice = np.zeros(candidates)
    for k in range(candidates):
        per_class = [2.0 * t[k, 0] / (t[k, 1] + t[k, 2]) for t in stats.values() if t[k, 1] + t[k, 2] > 0]
        dice[k] = float(np.mean(per_class)) if per_class else 1.0
    error_sample = np.concatenate(error_samples)
    localisation = {}
    for name in MAP_NAMES if error_total else ():  # selected == reference: nothing to localise
        values = np.concatenate(samples[name])
        positives, negatives, _ = histogram_counts(values, error_sample)
        fpr, tpr, auroc = roc_from_counts(positives, negatives)
        fractions, capture = triage_curve(values, error_sample)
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
        "version": CACHE_VERSION,
        "selected_index": selected,
        "preview_z": preview_z,
        "rois": rois,
        "dice": dice.tolist(),
        "localization": localisation,
        "error_fraction": error_total / max(voxels, 1),
        "roi_volume_fraction": roi_voxels / max(voxels, 1),
        "roi_error_capture": roi_error / error_total if error_total else None,
        "roi_error_density_ratio": ((roi_error / max(roi_voxels, 1)) / (error_total / voxels)
                                    if error_total else None),
        "validation_stride": stride,
        "seconds": time.perf_counter() - started,
    }
    cache.write_text(json.dumps(record))
    print(f"  validated {entry.volume_id} ({record['seconds']:.0f}s)", flush=True)
    return record


__all__ = ["validate_volume", "roi_capture"]
