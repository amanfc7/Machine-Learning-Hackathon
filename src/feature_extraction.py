
from pathlib import Path
from collections import defaultdict
import re
import json

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F

from scipy import ndimage


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "cryoet": {
        "image_dir": PROJECT_ROOT / "preprocessed_data/cryoet/normalized_images",
        "prediction_dir": PROJECT_ROOT / "preprocessed_data/cryoet/predictions",
        "sample_interval": 1,
    },
    "placenta": {
        "image_dir": PROJECT_ROOT / "preprocessed_data/placenta/normalized_images",
        "prediction_dir": PROJECT_ROOT / "preprocessed_data/placenta/predictions",
        "sample_interval": 8,
    },
}

OUTPUT_DIR = PROJECT_ROOT / "results/feature_extraction"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.cuda.set_device(0)

print("\n" + "=" * 65)
print("FEATURE EXTRACTION COMPUTING DEVICE")
print("=" * 65)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory:", round(
        torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
    ), "GB")
else:
    print("CUDA unavailable. Using CPU.")


def open_tiff(path):
    """
    Open a TIFF as a memory-mapped array when possible.
    Fall back to normal TIFF loading if memory mapping is unavailable.
    """
    try:
        return tifffile.memmap(path)
    except (ValueError, OSError, TypeError):
        return tifffile.imread(path)


def find_image(image_dir, sample_id):
    """
    Find the normalized original image using case-insensitive matching.
    """
    image_dir = Path(image_dir)
    expected_stem = f"{sample_id}_normalized".casefold()

    matches = [
        path
        for path in image_dir.rglob("*")
        if path.is_file()
        and path.suffix.casefold() in {".tif", ".tiff"}
        and path.stem.casefold() == expected_stem
    ]

    if len(matches) == 0:
        raise FileNotFoundError(
            f"Normalized image not found for {sample_id}: {image_dir}"
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple normalized images found for {sample_id}: {matches}"
        )

    return matches[0]


def group_predictions(prediction_dir):
    """
    Group prediction files by their tomogram/sample identifier.
    """
    groups = defaultdict(list)

    pattern = re.compile(
        r"^(?P<sample>.+)_pred_(?P<prediction>[^/]+)$"
    )

    for path in sorted(prediction_dir.rglob("*")):
        if path.suffix.lower() not in {".tif", ".tiff"}:
            continue

        match = pattern.match(path.stem)

        if match is None:
            print("Skipping unrecognized prediction:", path.name)
            continue

        groups[match.group("sample")].append(path)

    return dict(groups)


def validate_binary_mask(mask, path):
    """
    Validate binary labels without changing the prediction.
    """
    labels = np.unique(mask)

    if not set(labels.tolist()).issubset({0, 1}):
        raise ValueError(
            f"Non-binary prediction found in {path.name}: {labels}"
        )


def to_gpu(array, dtype=None):
    """
    Transfer an array to the selected computing device.
    """
    tensor = torch.as_tensor(np.asarray(array), device=DEVICE)

    if dtype is not None:
        tensor = tensor.to(dtype=dtype)

    return tensor


def build_consensus_counts(prediction_paths, expected_shape):
    """
    Count foreground predictions at every voxel using CUDA when available.

    Only one prediction is transferred at a time.
    The returned array contains counts, not a modified segmentation.
    """
    counts = torch.zeros(
        expected_shape,
        dtype=torch.uint8,
        device=DEVICE,
    )

    for path in prediction_paths:
        mask = open_tiff(path)

        if mask.shape != expected_shape:
            raise ValueError(
                f"Shape mismatch in {path.name}: "
                f"{mask.shape} versus {expected_shape}"
            )

        validate_binary_mask(mask, path)

        mask_gpu = to_gpu(mask, dtype=torch.uint8)

        counts.add_(mask_gpu)

        del mask_gpu
        del mask

    return counts


def calculate_slice_components(mask_slice):
    """
    Calculate 2D connected-component statistics on the CPU.

    SciPy connected-component labeling is retained because this
    operation is not part of the CUDA implementation.
    """
    labels, component_count = ndimage.label(
        mask_slice,
        structure=np.ones((3, 3), dtype=np.uint8)
    )

    if component_count == 0:
        return 0, 0.0, 0.0

    sizes = np.bincount(labels.ravel())[1:]

    return (
        int(component_count),
        float(np.median(sizes)),
        float(np.max(sizes)),
    )


def calculate_boundary_gradient_gpu(image_slice, mask_slice):
    """
    Calculate boundary gradient strength using CUDA when available.

    Uses Sobel gradients and a 3x3 binary erosion equivalent
    with zero-valued mask borders.
    """
    if not torch.any(mask_slice):
        return np.nan, np.nan

    mask_float = mask_slice.float()

    # Find the predicted segmentation boundary.
    inverse_mask = (~mask_slice).float()

    padded_inverse = F.pad(
        inverse_mask[None, None],
        (1, 1, 1, 1),
        mode="constant",
        value=1.0,
    )

    expanded_inverse = F.max_pool2d(
        padded_inverse,
        kernel_size=3,
        stride=1,
    )[0, 0]

    eroded_mask = expanded_inverse == 0

    boundary = mask_slice ^ eroded_mask

    image_float = image_slice.float()[None, None]

    # Reflect padding approximates scipy.ndimage.sobel's default
    # reflect boundary handling.
    padded_image = F.pad(
        image_float,
        (1, 1, 1, 1),
        mode="reflect",
    )

    sobel_x = torch.tensor(
        [[-1, 0, 1],
         [-2, 0, 2],
         [-1, 0, 1]],
        dtype=torch.float32,
        device=DEVICE,
    ).reshape(1, 1, 3, 3)

    sobel_y = torch.tensor(
        [[-1, -2, -1],
         [0, 0, 0],
         [1, 2, 1]],
        dtype=torch.float32,
        device=DEVICE,
    ).reshape(1, 1, 3, 3)

    gradient_x = F.conv2d(padded_image, sobel_x)[0, 0]
    gradient_y = F.conv2d(padded_image, sobel_y)[0, 0]

    gradient_magnitude = torch.sqrt(
        gradient_x.square() + gradient_y.square()
    )

    boundary_values = gradient_magnitude[boundary]

    if boundary_values.numel() == 0:
        return np.nan, np.nan

    boundary_mean = boundary_values.mean()
    image_mean = gradient_magnitude.mean()

    ratio = boundary_mean / (image_mean + 1e-8)

    return boundary_mean.item(), ratio.item()


def calculate_image_intensity_features_gpu(image_slice, mask_slice):
    """
    Compare image intensity statistics inside and outside the prediction.
    Convert uint16 image data to float32 before CUDA Boolean indexing.
    """
    image_float = image_slice.to(dtype=torch.float32)

    foreground = image_float[mask_slice]
    background = image_float[~mask_slice]

    if foreground.numel() == 0 or background.numel() == 0:
        return np.nan, np.nan, np.nan

    foreground_mean = foreground.mean()
    foreground_std = foreground.std(unbiased=False)
    background_mean = background.mean()

    contrast = foreground_mean - background_mean

    return (
        foreground_mean.item(),
        foreground_std.item(),
        contrast.item(),
    )


def calculate_region_occupancy(mask_slice, grid_size=4):
    """
    Measure foreground distribution across a 4x4 grid.
    """
    height, width = mask_slice.shape

    region_fractions = []

    for row in range(grid_size):
        y0 = row * height // grid_size
        y1 = (row + 1) * height // grid_size

        for col in range(grid_size):
            x0 = col * width // grid_size
            x1 = (col + 1) * width // grid_size

            region = mask_slice[y0:y1, x0:x1]

            region_fractions.append(
                float(region.float().mean().item())
            )

    return region_fractions


def extract_prediction_features(
    image,
    mask,
    consensus_counts,
    number_of_predictions,
    prediction_path,
    sample_id,
    dataset_name,
    sample_interval,
):
    """
    Extract features from one prediction.

    Voxel-wise numerical calculations use the GPU.
    Connected-component calculations remain on the CPU.
    """
    depth = mask.shape[0]

    slice_fractions = []
    component_counts = []
    median_component_sizes = []
    largest_component_sizes = []

    boundary_gradient_values = []
    boundary_gradient_ratios = []

    foreground_intensities = []
    foreground_intensity_stds = []
    foreground_background_contrasts = []

    region_values = []
    adjacent_slice_ious = []

    disagreement_voxels = 0
    total_voxels = 0
    foreground_voxels = 0

    previous_slice = None

    for z in range(depth):

        mask_slice = mask[z]

        # Foreground fraction on GPU.
        foreground_count = torch.count_nonzero(mask_slice).item()
        total_slice_voxels = mask_slice.numel()

        foreground_voxels += foreground_count
        total_voxels += total_slice_voxels

        slice_fractions.append(
            foreground_count / total_slice_voxels
        )

        # Compare this prediction with the leave-one-out prediction consensus.
        consensus_slice = consensus_counts[z]

        majority_slice = (
            consensus_slice > (number_of_predictions / 2)
        )

        disagreement = torch.count_nonzero(
            mask_slice != majority_slice
        ).item()

        disagreement_voxels += disagreement

        # Adjacent-slice consistency on GPU.
        if previous_slice is not None:

            intersection = torch.count_nonzero(
                mask_slice & previous_slice
            ).item()

            union = torch.count_nonzero(
                mask_slice | previous_slice
            ).item()

            if union > 0:
                adjacent_slice_ious.append(
                    intersection / union
                )

        previous_slice = mask_slice.clone()

        # Expensive 2D features are calculated on deterministic sampled slices.
        if z % sample_interval != 0:
            continue

        # Connected components are calculated on CPU.
        mask_slice_cpu = mask_slice.cpu().numpy()

        component_count, median_size, largest_size = (
            calculate_slice_components(mask_slice_cpu)
        )

        component_counts.append(component_count)
        median_component_sizes.append(median_size)
        largest_component_sizes.append(largest_size)

        image_slice = image[z]

        # Image-gradient alignment on GPU.
        boundary_mean, boundary_ratio = (
            calculate_boundary_gradient_gpu(
                image_slice,
                mask_slice,
            )
        )

        boundary_gradient_values.append(boundary_mean)
        boundary_gradient_ratios.append(boundary_ratio)

        # Image intensity features on GPU.
        intensity_mean, intensity_std, contrast = (
            calculate_image_intensity_features_gpu(
                image_slice,
                mask_slice,
            )
        )

        foreground_intensities.append(intensity_mean)
        foreground_intensity_stds.append(intensity_std)
        foreground_background_contrasts.append(contrast)

        region_values.append(
            calculate_region_occupancy(mask_slice)
        )

    slice_fractions = np.asarray(
        slice_fractions,
        dtype=np.float64,
    )

    region_values = np.asarray(
        region_values,
        dtype=np.float64,
    )

    foreground_fraction = foreground_voxels / total_voxels

    mean_slice_fraction = float(np.mean(slice_fractions))
    std_slice_fraction = float(np.std(slice_fractions))

    slice_fraction_cv = (
        std_slice_fraction / (mean_slice_fraction + 1e-8)
    )

    if region_values.size:
        mean_region_occupancy = np.mean(region_values, axis=0)

        regional_occupancy_std = float(
            np.std(mean_region_occupancy)
        )
    else:
        regional_occupancy_std = np.nan

    disagreement_fraction = (
        disagreement_voxels / total_voxels
    )

    features = {
        "dataset": dataset_name,
        "sample_id": sample_id,
        "prediction_file": prediction_path.name,

        "foreground_fraction": float(foreground_fraction),

        "mean_slice_foreground_fraction": mean_slice_fraction,
        "std_slice_foreground_fraction": std_slice_fraction,
        "slice_foreground_fraction_cv": float(slice_fraction_cv),

        "adjacent_slice_iou_mean": (
            float(np.mean(adjacent_slice_ious))
            if adjacent_slice_ious else np.nan
        ),

        "sampled_slice_component_count_mean": (
            float(np.mean(component_counts))
            if component_counts else np.nan
        ),

        "sampled_slice_component_count_std": (
            float(np.std(component_counts))
            if component_counts else np.nan
        ),

        "median_component_size_mean": (
            float(np.mean(median_component_sizes))
            if median_component_sizes else np.nan
        ),

        "largest_component_size_mean": (
            float(np.mean(largest_component_sizes))
            if largest_component_sizes else np.nan
        ),

        "boundary_gradient_mean": (
            float(np.nanmean(boundary_gradient_values))
            if np.any(np.isfinite(boundary_gradient_values))
            else np.nan
        ),

        "boundary_gradient_ratio_mean": (
            float(np.nanmean(boundary_gradient_ratios))
            if np.any(np.isfinite(boundary_gradient_ratios))
            else np.nan
        ),

        "foreground_intensity_mean": (
            float(np.nanmean(foreground_intensities))
            if np.any(np.isfinite(foreground_intensities))
            else np.nan
        ),

        "foreground_intensity_std_mean": (
            float(np.nanmean(foreground_intensity_stds))
            if np.any(np.isfinite(foreground_intensity_stds))
            else np.nan
        ),

        "foreground_background_contrast_mean": (
            float(np.nanmean(foreground_background_contrasts))
            if np.any(np.isfinite(foreground_background_contrasts))
            else np.nan
        ),

        "regional_occupancy_std": regional_occupancy_std,

        "inter_prediction_disagreement": float(
            disagreement_fraction
        ),

        "sampled_slices": len(component_counts),
        "total_slices": depth,
    }

    return features


def process_sample(dataset_name, config, sample_id, prediction_paths):
    """
    Process all predictions belonging to one tomogram.
    """
    print(f"\nProcessing {dataset_name}: {sample_id}")
    print(f"Number of predictions: {len(prediction_paths)}")

    image_path = find_image(config["image_dir"], sample_id)

    image_cpu = open_tiff(image_path)

    if image_cpu.ndim != 3:
        raise ValueError(
            f"Expected a 3D image for {sample_id}, got {image_cpu.shape}"
        )

    # Keep one original image on the GPU while processing its predictions.
    image = to_gpu(image_cpu)

    # Build voxel-wise prediction counts on the GPU.
    consensus_counts = build_consensus_counts(
        prediction_paths,
        image.shape,
    )

    results = []

    for index, prediction_path in enumerate(prediction_paths, start=1):

        print(
            f"  Prediction {index}/{len(prediction_paths)}: "
            f"{prediction_path.name}"
        )

        mask_cpu = open_tiff(prediction_path)

        if mask_cpu.shape != image.shape:
            raise ValueError(
                f"Image-mask shape mismatch for {prediction_path.name}"
            )

        validate_binary_mask(mask_cpu, prediction_path)

        # Transfer one prediction to the GPU.
        mask = to_gpu(mask_cpu, dtype=torch.bool)

        other_prediction_count = len(prediction_paths) - 1

        if other_prediction_count < 1:
            raise ValueError(
                f"At least two predictions are required for "
                f"leave-one-out consensus: {sample_id}"
            )

        mask_uint8 = mask.to(dtype=torch.uint8)

        # Temporarily remove the current prediction from the consensus.
        consensus_counts.sub_(mask_uint8)

        try:
            features = extract_prediction_features(
                image=image,
                mask=mask,
                consensus_counts=consensus_counts,
                number_of_predictions=other_prediction_count,
                prediction_path=prediction_path,
                sample_id=sample_id,
                dataset_name=dataset_name,
                sample_interval=config["sample_interval"],
            )
        finally:
            # Restore the original consensus counts for the next prediction.
            consensus_counts.add_(mask_uint8)

        results.append(features)

        del mask_uint8
        del mask
        del mask_cpu

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

    del consensus_counts
    del image
    del image_cpu

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return results


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for dataset_name, config in DATASETS.items():

        print("\n" + "=" * 65)
        print(f"FEATURE EXTRACTION: {dataset_name.upper()}")
        print("=" * 65)

        groups = group_predictions(config["prediction_dir"])

        print("Tomograms found:", len(groups))

        print(
            "Predictions found:",
            sum(len(paths) for paths in groups.values()),
        )

        for sample_id in sorted(groups):

            sample_results = process_sample(
                dataset_name=dataset_name,
                config=config,
                sample_id=sample_id,
                prediction_paths=groups[sample_id],
            )

            all_results.extend(sample_results)

    if not all_results:
        raise RuntimeError(
            "No prediction features were extracted."
        )

    dataframe = pd.DataFrame(all_results)

    csv_path = OUTPUT_DIR / "prediction_features.csv"
    json_path = OUTPUT_DIR / "feature_extraction_summary.json"

    dataframe.to_csv(csv_path, index=False)

    summary = {
        "total_predictions": int(len(dataframe)),
        "datasets": {
            name: {
                "tomograms": int(
                    dataframe.loc[
                        dataframe["dataset"] == name,
                        "sample_id",
                    ].nunique()
                ),
                "predictions": int(
                    (dataframe["dataset"] == name).sum()
                ),
            }
            for name in DATASETS
        },
        "ground_truth_used": False,
        "key_csv_accessed": False,
        "prediction_masks_modified": False,
        "features_are_raw_indicators_not_final_quality_scores": True,
        "computing_device": str(DEVICE),
        "gpu_used": DEVICE.type == "cuda",
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("FEATURE EXTRACTION COMPLETED")
    print("=" * 65)

    print("Total prediction records:", len(dataframe))
    print("Feature columns:", len(dataframe.columns))

    print("CSV output:", csv_path)
    print("Summary output:", json_path)

    print("\nRecords by dataset:")
    print(dataframe.groupby("dataset").size())

    print("\nComputing device:", DEVICE)
    print("Ground truth used: No")
    print("FIB-SEM key.csv accessed: No")
    print("Prediction masks modified: No")

    if DEVICE.type == "cuda":
        print(
            "Peak GPU memory allocated:",
            round(
                torch.cuda.max_memory_allocated() / 1024**3,
                2,
            ),
            "GB",
        )


if __name__ == "__main__":
    main()
