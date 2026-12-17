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


def volume_depth(path: str | Path) -> int:
    """Number of z slices (1 for a 2D image) without reading the pixel data."""
    path = Path(path)
    if path.suffix.lower() in {".mrc", ".rec", ".map"}:
        with mrcfile.mmap(path, permissive=True) as handle:
            return 1 if handle.data.ndim == 2 else int(handle.data.shape[0])
    with tifffile.TiffFile(path) as handle:
        shape = handle.series[0].shape
    return int(shape[0]) if len(shape) == 3 and shape[-1] not in (3, 4) else 1


def read_slab(path: str | Path, z_range: tuple[int, int] | None = None) -> np.ndarray:
    """Read slices [z0, z1) as a (Z, Y, X) array; 2D images become depth-1 volumes."""
    path = Path(path)
    if path.suffix.lower() in {".mrc", ".rec", ".map"} or z_range is None:
        array = read_volume(path)
        array = array[None] if array.ndim == 2 else array
        return array if z_range is None else array[z_range[0]:z_range[1]]
    with tifffile.TiffFile(path) as handle:
        if len(handle.pages) > 1:
            return handle.asarray(key=range(*z_range))
    array = read_volume(path)
    array = array[None] if array.ndim == 2 else array
    return array[z_range[0]:z_range[1]]


def normalization_stats(
    path: str | Path, clip_percentiles: tuple[float, float] = (1.0, 99.0), max_slices: int = 64
) -> tuple[float, float, float, float]:
    """Global (p_low, p_high, mean, std) of the clipped image, from evenly sampled slices.

    Computing these once per volume keeps slab-wise processing identical in
    intensity scale to whole-volume processing.
    """
    depth = volume_depth(path)
    if depth <= max_slices:
        sample = read_slab(path).astype(np.float32)
    else:
        indices = np.linspace(0, depth - 1, max_slices).astype(int)
        sample = np.stack([read_slab(path, (int(z), int(z) + 1))[0] for z in indices]).astype(np.float32)
    if not np.isfinite(sample).all():
        raise ValueError(f"Image {Path(path).name} contains non-finite values.")
    low, high = np.percentile(sample, clip_percentiles)
    clipped = np.clip(sample, low, high)
    return float(low), float(high), float(clipped.mean(dtype=np.float64)), float(clipped.std(dtype=np.float64))


def apply_normalization(image: np.ndarray, stats: tuple[float, float, float, float]) -> np.ndarray:
    low, high, mean, std = stats
    normalized = np.clip(np.asarray(image, dtype=np.float32), low, high)
    normalized -= np.float32(mean)
    if std > 1e-8:
        normalized /= np.float32(std)
    return normalized


def load_labels(path: str | Path, expected_shape: tuple[int, ...],
                z_range: tuple[int, int] | None = None) -> np.ndarray:
    """Integer label map (Z, Y, X); 0 = background. RGB label images become colour codes."""
    labels = read_slab(path, z_range)
    if labels.ndim == 4 and labels.shape[-1] in (3, 4):
        rgb = labels[..., :3].astype(np.uint32)
        labels = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    if labels.shape != tuple(expected_shape):
        raise ValueError(f"Shape mismatch for {Path(path).name}: {labels.shape} != {tuple(expected_shape)}.")
    return labels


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
