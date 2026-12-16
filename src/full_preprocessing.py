
"""
Complete ground-truth-independent preprocessing pipeline.

CryoET:

    47 original images + 376 binary predictions

Placenta:

    20 original images + 200 binary predictions

FIB-SEM:

    169 original images only.
    Does not download or read key.csv.
    Does not load any FIB-SEM mask slots.

Original images are normalized independently.
Original intensity statistics are saved separately.
Predictions are inspected but never modified.
Ground-truth arrays are never loaded.

All TIFF files are read from complete ZIP archives
downloaded directly into JupyterHub.

Original TIFF files remain inside their ZIP archives.
"""

import gc
import json
import traceback
from pathlib import Path

import numpy as np
import torch
import pandas as pd
import tifffile

from src import data_loader
from src.device import DEVICE, print_device_info
from src.data_cleaning import inspect_array


# Configuration

OUTPUT_DIR = Path("preprocessed_data")

IMAGE_DIRS = {
    "cryoet": OUTPUT_DIR / "cryoet" / "normalized_images",
    "placenta": OUTPUT_DIR / "placenta" / "normalized_images",
    "fibsem": OUTPUT_DIR / "fibsem" / "normalized_images",
}

# Separate directories for prediction masks.
PREDICTION_DIRS = {
    "cryoet": OUTPUT_DIR / "cryoet" / "predictions",
    "placenta": OUTPUT_DIR / "placenta" / "predictions",
}

REPORT_DIR = OUTPUT_DIR / "reports"

LOWER_PERCENTILE = 1
UPPER_PERCENTILE = 99

SAMPLE_LIMIT = 1_000_000
CHUNK_SIZE = 5_000_000

BINARY_LABELS = {0, 1}


# Directory setup

for directory in IMAGE_DIRS.values():
    directory.mkdir(parents=True, exist_ok=True)

# Create prediction directories.
for directory in PREDICTION_DIRS.values():
    directory.mkdir(parents=True, exist_ok=True)

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# Array inspection

def inspect_image(image):
    """Calculate original image statistics using chunks and deterministic sampling."""

    image = np.asarray(image)

    # Perform shared structural validation.
    validation = inspect_array(image, "original_image")

    if validation["status"] == "FAILED":
        raise ValueError("; ".join(validation["issues"]))

    flat = image.reshape(-1)

    # Select evenly spaced positions across the complete image.
    # This avoids relying on a regularly strided sample that could
    # coincide with repeating spatial patterns.
    sample_count = min(flat.size, SAMPLE_LIMIT)

    if flat.size <= SAMPLE_LIMIT:
        sample = flat.astype(np.float32, copy=False)
        sampling_method = "all_voxels"
    else:
        sample_indices = np.linspace(
            0,
            flat.size - 1,
            num=sample_count,
            dtype=np.int64,
        )

        sample = flat[sample_indices].astype(
            np.float32,
            copy=False,
        )

        sampling_method = "deterministic_evenly_spaced_sampling"

    minimum = float("inf")
    maximum = float("-inf")

    # Check every voxel for finite values and calculate exact extrema.
    for start in range(0, flat.size, CHUNK_SIZE):
        chunk = flat[start:start + CHUNK_SIZE]

        if not np.isfinite(chunk).all():
            raise ValueError("Image contains NaN or infinite values.")

        minimum = min(minimum, float(chunk.min()))
        maximum = max(maximum, float(chunk.max()))

    if minimum == maximum:
        raise ValueError("Image is constant; normalization is not possible.")

    percentile_values = np.percentile(
        sample,
        [1, 5, 25, 50, 75, 95, 99],
    )

    sample_percentiles = {
        str(p): float(v)
        for p, v in zip(
            [1, 5, 25, 50, 75, 95, 99],
            percentile_values,
        )
    }

    lower = float(np.percentile(sample, LOWER_PERCENTILE))
    upper = float(np.percentile(sample, UPPER_PERCENTILE))

    normalization_fallback = False

    # Use the full image range if the robust percentile range collapses.
    # This prevents division by zero for highly concentrated images.
    if upper <= lower:
        lower = minimum
        upper = maximum
        normalization_fallback = True

    if upper <= lower:
        raise ValueError("Invalid normalization limits.")

    return {
        "shape": list(image.shape),
        "dimensions": int(image.ndim),
        "dtype": str(image.dtype),
        "minimum": minimum,
        "maximum": maximum,
        "sample_mean": float(np.mean(sample)),
        "sample_std": float(np.std(sample)),
        "sample_count": int(sample_count),
        "total_voxels": int(flat.size),
        "sampling_method": sampling_method,
        "sample_percentiles": sample_percentiles,
        "normalization_lower": lower,
        "normalization_upper": upper,
        "normalization_lower_percentile": LOWER_PERCENTILE,
        "normalization_upper_percentile": UPPER_PERCENTILE,
        "normalization_method": "per-image percentile clipping and linear scaling",
        "normalization_fallback_used": normalization_fallback,
    }


# Image normalization

def normalize_and_save(image, output_path, image_statistics):
    """
    Normalize an image using the configured PyTorch device.

    CUDA is used when available; otherwise this automatically
    falls back to CPU.

    Processing is chunked to limit GPU memory consumption.
    """

    image = np.asarray(image)

    lower = image_statistics["normalization_lower"]
    upper = image_statistics["normalization_upper"]

    normalized = np.empty(image.shape, dtype=np.uint16)

    source = image.reshape(-1)
    destination = normalized.reshape(-1)

    print("    Normalization device:", DEVICE)

    for start in range(0, source.size, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, source.size)

        gpu_chunk = torch.as_tensor(
            source[start:end],
            dtype=torch.float32,
            device=DEVICE
        )

        scaled = (gpu_chunk - lower) / (upper - lower)
        scaled = torch.clamp(scaled, 0.0, 1.0)

        normalized_chunk = torch.round(
            scaled * 65535
        ).to(torch.int32)

        destination[start:end] = (
            normalized_chunk
            .cpu()
            .numpy()
            .astype(np.uint16)
        )

        del gpu_chunk, scaled, normalized_chunk

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    tifffile.imwrite(
        output_path,
        normalized,
        photometric="minisblack",
    )

    return {
        "normalized_file": str(output_path),
        "normalized_dtype": "uint16",
        "normalized_minimum": int(normalized.min()),
        "normalized_maximum": int(normalized.max()),
        "quantization_levels": 65536,
        "processing_device": str(DEVICE),
    }


# Prediction saving

def save_prediction(mask, output_path):
    """
    Save a prediction mask without changing its values or dtype.

    Writes to a temporary TIFF first, then renames it to the
    final path so incomplete files are not mistaken for outputs.
    """

    mask = np.asarray(mask)
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_name(
        output_path.stem + ".tmp" + output_path.suffix
    )

    tifffile.imwrite(
        temporary_path,
        mask,
        photometric="minisblack",
    )

    temporary_path.replace(output_path)

    return {
        "prediction_file": str(output_path),
        "saved_dtype": str(mask.dtype),
        "saved_shape": str(mask.shape),
    }


# Prediction validation

def inspect_prediction(mask, expected_shape, dataset):
    """
    Validate a prediction without modifying it.

    CryoET and placenta are expected to contain binary labels.
    """

    mask = np.asarray(mask)

    # Perform shared structural and shape validation.
    validation = inspect_array(
        mask,
        "predicted_mask",
        expected_shape=expected_shape,
    )

    if validation["status"] == "FAILED":
        raise ValueError("; ".join(validation["issues"]))

    flat = mask.reshape(-1)

    total_foreground = 0
    observed_values = set()

    for start in range(0, flat.size, CHUNK_SIZE):
        chunk = flat[start:start + CHUNK_SIZE]

        if not np.isfinite(chunk).all():
            raise ValueError("Prediction contains NaN or infinity.")

        values, counts = np.unique(chunk, return_counts=True)

        for value, count in zip(values, counts):

            if dataset in {"cryoet", "placenta"}:
                if value not in BINARY_LABELS:
                    raise ValueError(
                        f"Unexpected binary mask label: {value}"
                    )

            observed_values.add(int(value))

        total_foreground += int(np.count_nonzero(chunk))

    total_voxels = int(mask.size)

    if total_voxels == 0:
        raise ValueError("Prediction contains no voxels.")

    foreground_fraction = total_foreground / total_voxels

    # Record suspicious predictions without modifying or discarding them.
    quality_warnings = []

    if foreground_fraction == 0:
        quality_warnings.append("All-background prediction")

    elif foreground_fraction == 1:
        quality_warnings.append("All-foreground prediction")

    return {
        "shape": list(mask.shape),
        "dtype": str(mask.dtype),
        "unique_labels": sorted(observed_values),
        "foreground_voxels": total_foreground,
        "foreground_fraction": foreground_fraction,
        "quality_warnings": quality_warnings,
        "total_voxels": total_voxels,
        "validation": "PASSED",
        "modified": False,
    }


# Local archive access

def load_local_tiff(archive_path, member_path, dataset):
    """
    Load an allowed TIFF from the locally downloaded ZIP archive.

    The loader rejects ground-truth/proofread paths and key.csv.
    TIFF caching avoids repeatedly extracting the same archive member.
    """

    return data_loader.load_cached_tiff_from_zip(
        archive_path,
        member_path,
        dataset,
    )


# Sample processing: CryoET and placenta

def process_binary_dataset(dataset, all_records):
    """Process all original images and predictions in one dataset."""

    print("\n" + "=" * 75)
    print("Processing dataset:", dataset.upper())
    print("=" * 75)

    dataset_information = data_loader.ARCHIVE_INDEX[dataset]

    samples = dataset_information["samples"]
    archive_path = dataset_information["archive_path"]

    sample_ids = sorted(samples)

    print("Local archive:", archive_path)
    print("Samples to process:", len(sample_ids))

    for sample_number, sample_id in enumerate(sample_ids, start=1):

        print(
            f"\n[{sample_number}/{len(sample_ids)}] "
            f"Processing {sample_id}"
        )

        sample_information = samples[sample_id]

        try:
            # Load only the original image from the local ZIP.
            image = load_local_tiff(
                archive_path,
                sample_information["image"],
                dataset,
            )

            image_stats = inspect_image(image)

            output_path = (
                IMAGE_DIRS[dataset] / f"{sample_id}_normalized.tif"
            )

            saved_stats = normalize_and_save(
                image,
                output_path,
                image_stats,
            )

            image_shape = image.shape

            print("  Original image:", image_shape)
            print("  Normalized image saved:", output_path)

            all_records.append({
                "dataset": dataset,
                "sample_id": sample_id,
                "file_type": "original_image",
                "file_name": sample_information["image"],
                "status": "PASSED",
                "shape": str(image_shape),
                "dtype": image_stats["dtype"],
                "minimum": image_stats["minimum"],
                "maximum": image_stats["maximum"],
                "mean": image_stats["sample_mean"],
                "std": image_stats["sample_std"],
                "sample_count": image_stats["sample_count"],
                "sampling_method": image_stats["sampling_method"],
                "sample_percentiles": image_stats["sample_percentiles"],
                "normalization_lower": image_stats["normalization_lower"],
                "normalization_upper": image_stats["normalization_upper"],
                "normalization_method": image_stats["normalization_method"],
                "normalization_fallback_used": image_stats[
                    "normalization_fallback_used"
                ],
                "intensity_statistics": image_stats,
                "output_file": saved_stats["normalized_file"],
            })

            del image
            gc.collect()

            # Load and inspect one prediction at a time.
            prediction_paths = sorted(
                sample_information["predictions"]
            )

            print("  Predictions:", len(prediction_paths))

            for prediction_number, prediction_path in enumerate(
                prediction_paths,
                start=1,
            ):

                prediction_name = Path(prediction_path).stem

                print(
                    f"    Prediction {prediction_number}/"
                    f"{len(prediction_paths)}: {prediction_name}"
                )

                mask = load_local_tiff(
                    archive_path,
                    prediction_path,
                    dataset,
                )

                mask_stats = inspect_prediction(
                    mask,
                    image_shape,
                    dataset,
                )

                # Preserve the archive member's relative path
                # inside the dataset's predictions directory.
                prediction_output_path = (
                    PREDICTION_DIRS[dataset]
                    / Path(prediction_path)
                )

                # Save the original prediction unchanged.
                saved_prediction = save_prediction(
                    mask,
                    prediction_output_path,
                )

                print(
                    "      Saved:",
                    saved_prediction["prediction_file"],
                )

                all_records.append({
                    "dataset": dataset,
                    "sample_id": sample_id,
                    "file_type": "prediction",
                    "file_name": prediction_path,
                    "output_file": saved_prediction["prediction_file"],
                    "status": "PASSED",
                    "shape": str(mask_stats["shape"]),
                    "dtype": mask_stats["dtype"],
                    "saved_dtype": saved_prediction["saved_dtype"],
                    "foreground_voxels": mask_stats["foreground_voxels"],
                    "foreground_fraction": mask_stats["foreground_fraction"],
                    "quality_warnings": json.dumps(
                        mask_stats["quality_warnings"]
                    ),
                    "unique_labels": json.dumps(
                        mask_stats["unique_labels"]
                    ),
                    "modified": False,
                })

                del mask
                gc.collect()

            print("  Sample completed")
            save_reports(all_records)

        except Exception as error:

            print("  ERROR:", str(error))

            all_records.append({
                "dataset": dataset,
                "sample_id": sample_id,
                "file_type": "sample",
                "status": "FAILED",
                "error": str(error),
                "traceback": traceback.format_exc(),
            })

            gc.collect()
            save_reports(all_records)

    return all_records


# FIB-SEM: original images only

def process_fibsem_images(all_records):
    """
    Process all FIB-SEM original images.

    Important:

    - Uses the FIB-SEM index created by data_loader.
    - Does not download key.csv.
    - Does not read key.csv.
    - Does not access label_A, label_B, label_C, or label_D.
    - Does not load any FIB-SEM mask slots.
    """

    print("\n" + "=" * 75)
    print("Processing FIB-SEM original images only")
    print("=" * 75)

    dataset_information = data_loader.ARCHIVE_INDEX["fibsem"]

    archive_path = dataset_information["archive_path"]
    samples = dataset_information["samples"]

    sample_ids = sorted(samples)

    print("Local archive:", archive_path)
    print("FIB-SEM original images:", len(sample_ids))

    for number, sample_id in enumerate(sample_ids, start=1):

        sample_information = samples[sample_id]

        image_path = sample_information["image"]

        print(
            f"\n[{number}/{len(sample_ids)}] "
            f"Processing FIB-SEM {sample_id}"
        )

        try:
            # Only the original image path is accessed.
            image = load_local_tiff(
                archive_path,
                image_path,
                "fibsem",
            )

            image_stats = inspect_image(image)

            output_path = (
                IMAGE_DIRS["fibsem"] /
                f"{sample_id}_normalized.tif"
            )

            saved_stats = normalize_and_save(
                image,
                output_path,
                image_stats,
            )

            all_records.append({
                "dataset": "fibsem",
                "sample_id": sample_id,
                "file_type": "original_image",
                "file_name": image_path,
                "status": "PASSED",
                "shape": str(image.shape),
                "dtype": image_stats["dtype"],
                "minimum": image_stats["minimum"],
                "maximum": image_stats["maximum"],
                "mean": image_stats["sample_mean"],
                "std": image_stats["sample_std"],
                "sample_count": image_stats["sample_count"],
                "sampling_method": image_stats["sampling_method"],
                "sample_percentiles": image_stats["sample_percentiles"],
                "normalization_lower": image_stats["normalization_lower"],
                "normalization_upper": image_stats["normalization_upper"],
                "normalization_method": image_stats["normalization_method"],
                "normalization_fallback_used": image_stats[
                    "normalization_fallback_used"
                ],
                "intensity_statistics": image_stats,
                "output_file": saved_stats["normalized_file"],
            })

            print("  Normalized image saved:", output_path)

            del image

            gc.collect()
            save_reports(all_records)

        except Exception as error:

            print("  ERROR:", str(error))

            all_records.append({
                "dataset": "fibsem",
                "sample_id": sample_id,
                "file_type": "original_image",
                "status": "FAILED",
                "error": str(error),
                "traceback": traceback.format_exc(),
            })

            gc.collect()
            save_reports(all_records)

    return all_records


# Reports

def save_reports(records):
    """Save detailed CSV, JSON, and original image statistics reports."""

    csv_path = REPORT_DIR / "preprocessing_report.csv"
    json_path = REPORT_DIR / "preprocessing_report.json"
    statistics_path = REPORT_DIR / "image_statistics.json"

    dataframe = pd.DataFrame(records)

    dataframe.to_csv(csv_path, index=False)

    # Save the original image statistics separately.
    # Original TIFF files remain inside the ZIP archives.
    image_statistics = []

    for record in records:

        if record.get("file_type") != "original_image":
            continue

        statistics = record.get("intensity_statistics")

        if statistics is None:
            continue

        image_statistics.append({
            "dataset": record["dataset"],
            "sample_id": record["sample_id"],
            "original_archive_member": record["file_name"],
            "normalized_file": record.get("output_file"),
            "intensity_statistics": statistics,
        })

    statistics_summary = {
        "description": (
            "Statistics measured from original images before normalization. "
            "Original TIFF files remain inside their ZIP archives."
        ),
        "ground_truth_used": False,
        "fibsem_key_csv_accessed": False,
        "fibsem_mask_slots_accessed": False,
        "normalization_method": (
            "Per-image percentile clipping and linear scaling"
        ),
        "lower_percentile": LOWER_PERCENTILE,
        "upper_percentile": UPPER_PERCENTILE,
        "sampling_limit": SAMPLE_LIMIT,
        "image_count": len(image_statistics),
        "images": image_statistics,
    }

    with open(statistics_path, "w") as file:
        json.dump(statistics_summary, file, indent=4)

    summary = {
        "method": "ground-truth-independent preprocessing",
        "archive_source": "complete ZIP archives downloaded locally",
        "original_images_saved_separately": False,
        "original_image_statistics_saved": True,
        "image_statistics_file": str(statistics_path),
        "normalization": {
            "method": "per-image robust percentile scaling",
            "lower_percentile": LOWER_PERCENTILE,
            "upper_percentile": UPPER_PERCENTILE,
            "saved_dtype": "uint16",
            "sampling_limit": SAMPLE_LIMIT,
            "sampling_method": "deterministic evenly spaced sampling",
            "fallback": "full image minimum and maximum if percentile range collapses",
        },
        "ground_truth_loaded": False,
        "fibsem_key_csv_accessed": False,
        "fibsem_mask_slots_accessed": False,
        "predictions_modified": False,
        "datasets": {},
        "total_records": len(records),
    }

    for dataset in ["cryoet", "placenta", "fibsem"]:

        dataset_records = [
            record for record in records
            if record.get("dataset") == dataset
        ]

        summary["datasets"][dataset] = {
            "total_records": len(dataset_records),
            "passed": sum(
                record.get("status") == "PASSED"
                for record in dataset_records
            ),
            "failed": sum(
                record.get("status") == "FAILED"
                for record in dataset_records
            ),
            "original_images": sum(
                record.get("file_type") == "original_image"
                and record.get("status") == "PASSED"
                for record in dataset_records
            ),
            "predictions": sum(
                record.get("file_type") == "prediction"
                and record.get("status") == "PASSED"
                for record in dataset_records
            ),
        }

    with open(json_path, "w") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 75)
    print("Preprocessing summary")
    print("=" * 75)

    print(json.dumps(summary, indent=4))

    print("\nDetailed CSV report:", csv_path)
    print("Summary JSON report:", json_path)
    print("Original image statistics:", statistics_path)


# Main

def main():

    print("=" * 75)
    print("Full ground-truth-independent preprocessing")
    print("=" * 75)

    print("Ground truth: excluded")
    print("FIB-SEM key.csv: excluded")
    print("FIB-SEM mask slots: excluded")
    print("Prediction modification: disabled")
    print("Original images: retained inside ZIP archives")
    print("Original image statistics: saved separately")

    print_device_info()

    # Build all three safe indexes using the local archives.
    # FIB-SEM indexing must use data.csv image paths only.
    # The loader must not read key.csv or mask-slot mappings.
    explorer_reports = data_loader.run_data_explorer()

    # Stop if a dataset index was not built successfully.
    failed_reports = [
        report for report in explorer_reports
        if report.get("error")
    ]

    if failed_reports:
        raise RuntimeError(
            "Dataset exploration failed. Resolve the indexing errors "
            "before starting preprocessing."
        )

    required_datasets = {"cryoet", "placenta", "fibsem"}

    if not required_datasets.issubset(data_loader.ARCHIVE_INDEX):
        raise RuntimeError(
            "One or more required dataset indexes are missing."
        )

    all_records = []

    process_binary_dataset("cryoet", all_records)

    process_binary_dataset("placenta", all_records)

    process_fibsem_images(all_records)

    save_reports(all_records)

    print("\n" + "=" * 75)
    print("Complete preprocessing run finished")
    print("=" * 75)


if __name__ == "__main__":
    main()
