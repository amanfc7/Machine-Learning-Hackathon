import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_ROOT = (
    PROJECT_ROOT
    / "preprocessed_data"
    / "fibsem"
    / "normalized_images"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "fibsem"
    / "preprocessing"
)

EXPECTED_IMAGE_COUNT = 169
EXPECTED_DIMENSIONS = 2
EXPECTED_DTYPE = np.uint16


def discover_images():
    """Find normalized FIB-SEM images without accessing segmentation masks."""

    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(
            f"Normalized image directory not found: {IMAGE_ROOT}"
        )

    image_paths = sorted(
        list(IMAGE_ROOT.glob("*.tif"))
        + list(IMAGE_ROOT.glob("*.tiff"))
    )

    if not image_paths:
        raise FileNotFoundError(
            f"No TIFF images found in {IMAGE_ROOT}"
        )

    if len(image_paths) != EXPECTED_IMAGE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_IMAGE_COUNT} images, "
            f"but found {len(image_paths)}."
        )

    return image_paths


def inspect_image(image_path):
    """Load and validate one normalized 2D SEM image."""

    image = tifffile.imread(image_path)

    if image.ndim != EXPECTED_DIMENSIONS:
        raise ValueError(
            f"{image_path.name}: expected a 2D image, "
            f"received shape {image.shape}."
        )

    if image.dtype != EXPECTED_DTYPE:
        raise ValueError(
            f"{image_path.name}: expected uint16, "
            f"received {image.dtype}."
        )

    if not np.all(np.isfinite(image)):
        raise ValueError(
            f"{image_path.name}: non-finite pixel values detected."
        )

    if image.size == 0:
        raise ValueError(
            f"{image_path.name}: empty image."
        )

    minimum = int(image.min())
    maximum = int(image.max())

    if minimum == maximum:
        raise ValueError(
            f"{image_path.name}: constant image detected."
        )

    statistics = {
        "image_id": image_path.stem,
        "filename": image_path.name,
        "height": int(image.shape[0]),
        "width": int(image.shape[1]),
        "dtype": str(image.dtype),
        "pixel_count": int(image.size),
        "minimum_intensity": minimum,
        "maximum_intensity": maximum,
        "mean_intensity": float(np.mean(image, dtype=np.float64)),
        "std_intensity": float(np.std(image, dtype=np.float64)),
        "p01_intensity": float(np.percentile(image, 1)),
        "p25_intensity": float(np.percentile(image, 25)),
        "median_intensity": float(np.percentile(image, 50)),
        "p75_intensity": float(np.percentile(image, 75)),
        "p99_intensity": float(np.percentile(image, 99)),
        "validation_status": "passed",
    }

    del image

    return statistics


def save_reports(records):
    """Save image validation and intensity statistics."""

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    dataframe = pd.DataFrame(records)

    csv_path = OUTPUT_ROOT / "fibsem_image_manifest.csv"
    json_path = OUTPUT_ROOT / "fibsem_preprocessing_summary.json"

    dataframe.to_csv(csv_path, index=False)

    summary = {
        "dataset": "FIB-SEM",
        "expected_images": EXPECTED_IMAGE_COUNT,
        "processed_images": len(records),
        "failed_images": 0,
        "image_dimensions": "2D",
        "expected_dtype": "uint16",
        "input_directory": str(IMAGE_ROOT.relative_to(PROJECT_ROOT)),
        "ground_truth_used": False,
        "key_csv_accessed": False,
        "segmentation_masks_loaded": False,
        "original_images_modified": False,
        "preprocessing_note": (
            "Existing percentile-normalized images were validated. "
            "No additional normalization or image modification was applied."
        ),
        "csv_report": str(csv_path.relative_to(PROJECT_ROOT)),
    }

    with open(json_path, "w") as file:
        json.dump(summary, file, indent=4)

    print(f"\nCSV report: {csv_path}")
    print(f"JSON summary: {json_path}")

    return dataframe


def main():
    print("=" * 70)
    print("FIB-SEM IMAGE LOADING AND PREPROCESSING VALIDATION")
    print("=" * 70)

    print(f"Input directory: {IMAGE_ROOT}")
    print(f"Compute device: CPU (TIFF validation and statistics)")

    image_paths = discover_images()

    print(f"\nDiscovered images: {len(image_paths)}")
    print("\nValidating images...")

    records = []
    failures = []

    for image_path in tqdm(image_paths, desc="FIB-SEM images"):
        try:
            records.append(inspect_image(image_path))
        except Exception as error:
            failures.append({
                "filename": image_path.name,
                "error": str(error),
            })

    if failures:
        print("\nImage validation failures:")
        for failure in failures:
            print(f"{failure['filename']}: {failure['error']}")

        raise RuntimeError(
            f"{len(failures)} images failed validation. "
            "Reports were not marked as successful."
        )

    dataframe = save_reports(records)

    print("\n" + "=" * 70)
    print("FIB-SEM PREPROCESSING SUMMARY")
    print("=" * 70)

    print(f"Total images validated: {len(dataframe)}")
    print(f"Image dimensions: {EXPECTED_DIMENSIONS}D")
    print(f"Image dtype: {EXPECTED_DTYPE}")
    print("Validation failures: 0")
    print("Ground-truth annotations used: No")
    print("Segmentation masks loaded: No")
    print("key.csv accessed: No")
    print("Original images modified: No")

    print("\nFIB-SEM IMAGE VALIDATION COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
