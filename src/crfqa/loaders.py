"""Volume discovery, MRC/TIFF ingestion, normalization and MAD noise estimation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import mrcfile
import numpy as np
import tifffile

PREDICTION_PATTERN = re.compile(r"^(CryoET\d+)_pred_(\d+)\.tiff?$", re.IGNORECASE)
GROUND_TRUTH_PATTERN = re.compile(r"^(CryoET\d+)_gt\.tiff?$", re.IGNORECASE)


@dataclass(frozen=True)
class VolumeEntry:
    volume_id: str
    image_path: Path
    predictions: tuple[tuple[str, Path], ...]  # (candidate id, path)
    ground_truth_path: Path | None

    @property
    def candidate_ids(self) -> list[str]:
        return [candidate_id for candidate_id, _ in self.predictions]


def discover_cryoet_volumes(root: str | Path) -> list[VolumeEntry]:
    """Pair every tomogram in ``image/`` with its predictions and optional GT."""
    root = Path(root)
    image_dir, prediction_dir, gt_dir = (
        root / "image", root / "segmentations", root / "sample_groundtruth"
    )
    if not image_dir.is_dir() or not prediction_dir.is_dir():
        raise FileNotFoundError(f"Expected image/ and segmentations/ under {root}.")
    ground_truth = {}
    for path in gt_dir.glob("*.tif*"):
        match = GROUND_TRUTH_PATTERN.match(path.name)
        if match:
            ground_truth[match.group(1)] = path
    predictions: dict[str, list[tuple[str, Path]]] = {}
    for path in prediction_dir.glob("*.tif*"):
        match = PREDICTION_PATTERN.match(path.name)
        if match:
            predictions.setdefault(match.group(1), []).append((match.group(2), path))
    volumes = []
    for image_path in sorted(image_dir.glob("*.tif*")):
        volume_id = image_path.stem
        candidates = sorted(predictions.get(volume_id, []))
        if len(candidates) < 2:
            raise ValueError(f"{volume_id} has fewer than two candidate segmentations.")
        volumes.append(VolumeEntry(
            volume_id, image_path, tuple(candidates), ground_truth.get(volume_id)
        ))
    if not volumes:
        raise FileNotFoundError(f"No CryoET volumes found under {image_dir}.")
    return volumes


def read_volume(path: str | Path) -> np.ndarray:
    """Read a TIFF or MRC volume as a NumPy array."""
    path = Path(path)
    if path.suffix.lower() in {".mrc", ".rec", ".map"}:
        with mrcfile.open(path, permissive=True) as handle:
            return np.asarray(handle.data)
    return tifffile.imread(path)


def normalize_volume(
    image: np.ndarray, clip_percentiles: tuple[float, float] = (1.0, 99.0)
) -> np.ndarray:
    """Percentile-clip and z-score a 2D/3D image (returns a new float32 array)."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError(f"Expected a non-empty 2D or 3D image, got shape {image.shape}.")
    if not np.isfinite(image).all():
        raise ValueError("Image contains non-finite values.")
    low, high = np.percentile(image, clip_percentiles)
    normalized = np.clip(image, low, high)
    normalized -= normalized.mean(dtype=np.float64)
    scale = float(normalized.std(dtype=np.float64))
    if scale > 1e-8:
        normalized /= scale
    return normalized


def load_binary_mask(path: str | Path, expected_shape: tuple[int, ...]) -> np.ndarray:
    mask = read_volume(path)
    if mask.shape != expected_shape:
        raise ValueError(f"Shape mismatch for {Path(path).name}: {mask.shape} != {expected_shape}.")
    values = np.unique(mask)
    if not np.isin(values, [0, 1]).all():
        raise ValueError(f"Expected a binary mask in {Path(path).name}, got values {values[:8]}.")
    return mask.astype(bool, copy=False)


def estimate_gradient_noise(image: np.ndarray) -> float:
    """Robust (MAD) scale of nearest-neighbour differences, sampled for speed."""
    samples = []
    step = (2, 4, 4)[-image.ndim:]
    for axis in range(image.ndim):
        low = [slice(None)] * image.ndim
        high = [slice(None)] * image.ndim
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        difference = image[tuple(high)] - image[tuple(low)]
        samples.append(difference[tuple(slice(None, None, s) for s in step)].ravel())
    gradients = np.concatenate(samples)
    sigma = 1.4826 * np.median(np.abs(gradients - np.median(gradients)))
    return max(float(sigma), 0.05)


def write_mrc(path: str | Path, volume: np.ndarray, voxel_size_angstrom: float) -> None:
    """Write a float16 MRC (mode 12) heatmap with the physical voxel size."""
    with mrcfile.new(path, overwrite=True) as handle:
        handle.set_data(np.ascontiguousarray(volume, dtype=np.float16))
        handle.voxel_size = voxel_size_angstrom
