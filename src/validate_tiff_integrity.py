"""
Full TIFF integrity checker for the three microscopy challenge datasets.

Uses the central data_loader.py archive indexes.
Loads one TIFF at a time to keep memory usage low.
"""

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import data_loader


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def validate_tiff(archive_url, member_path, role):
    """Decode and validate one TIFF file."""

    result = {
        "file": member_path,
        "role": role,
        "status": "OK",
        "shape": None,
        "dtype": None,
        "error": None,
    }

    try:
        array = data_loader.load_tiff_from_zip(
            archive_url,
            member_path
        )

        if array.size == 0:
            raise ValueError("TIFF contains an empty array")

        if array.ndim < 2:
            raise ValueError(
                f"Unexpected array dimensions: {array.ndim}"
            )

        if role == "image" and not np.isfinite(array).all():
            raise ValueError("Image contains NaN or infinite values")

        result["shape"] = str(array.shape)
        result["dtype"] = str(array.dtype)

        del array

    except Exception as error:
        result["status"] = "FAILED"
        result["error"] = str(error)

    return result


def validate_dataset(dataset_key):
    """Validate all challenge-relevant TIFFs in one dataset."""

    print("\n" + "=" * 75)
    print("VALIDATING:", dataset_key.upper())
    print("=" * 75)

    dataset_info = data_loader.ARCHIVE_INDEX[dataset_key]
    archive_url = dataset_info["archive_url"]
    samples = dataset_info["samples"]

    results = []

    total_files = sum(
        1 + (
            len(sample["predictions"]) + bool(sample["ground_truth"])
            if dataset_key in {"cryoet", "placenta"}
            else len(sample["slot_paths"])
        )
        for sample in samples.values()
    )

    checked = 0

    for sample_id, sample in sorted(samples.items()):

        sample_results = []

        # Original image
        image_result = validate_tiff(
            archive_url,
            sample["image"],
            "image"
        )

        image_result["sample_id"] = sample_id
        results.append(image_result)
        sample_results.append(image_result)
        checked += 1

        # Predictions and ground truth
        if dataset_key in {"cryoet", "placenta"}:

            for path in sample["predictions"]:

                result = validate_tiff(
                    archive_url,
                    path,
                    "prediction"
                )

                result["sample_id"] = sample_id
                results.append(result)
                sample_results.append(result)
                checked += 1

            if sample["ground_truth"]:

                result = validate_tiff(
                    archive_url,
                    sample["ground_truth"],
                    "ground_truth"
                )

                result["sample_id"] = sample_id
                results.append(result)
                sample_results.append(result)
                checked += 1

        elif dataset_key == "fibsem":

            proofread_slot = sample["proofread_slot"]

            for slot, path in sample["slot_paths"].items():

                role = (
                    "ground_truth"
                    if slot == proofread_slot
                    else "prediction"
                )

                result = validate_tiff(
                    archive_url,
                    path,
                    role
                )

                result["sample_id"] = sample_id
                result["slot"] = slot

                results.append(result)
                sample_results.append(result)
                checked += 1

        # Compare dimensions after all files have been decoded.
        image_shape = image_result["shape"]

        if image_result["status"] == "OK":

            for result in sample_results:

                if (
                    result["role"] != "image"
                    and result["status"] == "OK"
                    and result["shape"] != image_shape
                ):
                    result["status"] = "FAILED"
                    result["error"] = (
                        f"Shape mismatch: image={image_shape}, "
                        f"mask={result['shape']}"
                    )

        # Progress
        if checked % 25 == 0 or checked == total_files:
            print(
                f"Progress: {checked}/{total_files} files checked"
            )

        gc.collect()

    successful = sum(
        item["status"] == "OK" for item in results
    )

    failed = sum(
        item["status"] == "FAILED" for item in results
    )

    print("\nDATASET SUMMARY")
    print("Samples:", len(samples))
    print("Files checked:", len(results))
    print("Successful:", successful)
    print("Failed:", failed)

    return results


def main():

    print("=" * 75)
    print("FULL MICROSCOPY TIFF INTEGRITY CHECK")
    print("=" * 75)

    print("\nBuilding dataset indexes...")
    data_loader.run_data_explorer()

    all_results = []

    for dataset_key in ["cryoet", "placenta", "fibsem"]:

        dataset_results = validate_dataset(dataset_key)

        for result in dataset_results:
            result["dataset"] = dataset_key

        all_results.extend(dataset_results)

    # Save detailed CSV report.
    report = pd.DataFrame(all_results)

    csv_path = RESULTS_DIR / "tiff_integrity_report.csv"
    report.to_csv(csv_path, index=False)

    # Save summary JSON.
    summary = {}

    for dataset_key in ["cryoet", "placenta", "fibsem"]:

        dataset_report = report[
            report["dataset"] == dataset_key
        ]

        summary[dataset_key] = {
            "files_checked": int(len(dataset_report)),
            "successful": int(
                (dataset_report["status"] == "OK").sum()
            ),
            "failed": int(
                (dataset_report["status"] == "FAILED").sum()
            ),
        }

    summary["overall"] = {
        "files_checked": int(len(report)),
        "successful": int(
            (report["status"] == "OK").sum()
        ),
        "failed": int(
            (report["status"] == "FAILED").sum()
        ),
    }

    json_path = RESULTS_DIR / "tiff_integrity_summary.json"

    with open(json_path, "w") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 75)
    print("FINAL TIFF INTEGRITY SUMMARY")
    print("=" * 75)

    for dataset, values in summary.items():

        print("\n", dataset.upper())

        for key, value in values.items():
            print(f"{key}: {value}")

    print("\nReports saved:")
    print(csv_path)
    print(json_path)

    if summary["overall"]["failed"] == 0:
        print("\nALL CHECKED TIFF FILES PASSED!")
    else:
        print("\nWARNING: SOME TIFF FILES NEED ATTENTION.")
        print("Review the CSV report for details.")


if __name__ == "__main__":
    main()
