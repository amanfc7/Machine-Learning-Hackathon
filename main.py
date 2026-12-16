
"""
Main entry point for the ground-truth-independent microscopy pipeline.

Workflow:
1. Explore and index the datasets.
2. Verify that every expected dataset index is complete.
3. Preprocess original images and save predictions unchanged.
4. Save preprocessing reports.
5. Verify that all 812 expected records passed.

Ground-truth annotations are excluded from development.
FIB-SEM key.csv and mask-slot mappings are not accessed.
"""

import gc

from src import data_loader
from src.device import print_device_info

from src.full_preprocessing import (
    process_binary_dataset,
    process_fibsem_images,
    save_reports,
)


# 1. Expected dataset counts

EXPECTED_COUNTS = {
    "cryoet": {
        "images": 47,
        "predictions": 376,
        "records": 423,
    },
    "placenta": {
        "images": 20,
        "predictions": 200,
        "records": 220,
    },
    "fibsem": {
        "images": 169,
        "predictions": 0,
        "records": 169,
    },
}

EXPECTED_TOTAL_RECORDS = sum(
    dataset["records"]
    for dataset in EXPECTED_COUNTS.values()
)


# 2. Check dataset exploration reports

def check_explorer_reports(reports):
    """
    Stop if any dataset failed to download, index, or validate.
    """

    print("\nCHECKING DATASET EXPLORATION REPORTS")
    print("=" * 70)

    report_by_name = {
        report.get("record_id"): report
        for report in reports
    }

    for dataset_name, configuration in data_loader.DATASETS.items():

        record_id = configuration["record_id"]

        if record_id not in report_by_name:
            raise RuntimeError(
                f"Missing exploration report for {dataset_name}."
            )

        report = report_by_name[record_id]

        if "error" in report:
            raise RuntimeError(
                f"{dataset_name} exploration failed: "
                f"{report['error']}"
            )

        validation = report.get("validation", {})

        missing_images = validation.get("missing_images", [])
        missing_predictions = validation.get(
            "missing_predictions", []
        )

        if missing_images:
            raise RuntimeError(
                f"{dataset_name} has missing original images: "
                f"{missing_images}"
            )

        if missing_predictions:
            raise RuntimeError(
                f"{dataset_name} has samples without predictions: "
                f"{missing_predictions}"
            )

    print("All three dataset exploration reports passed.")


# 3. Check dataset index counts

def check_dataset_indexes():
    """
    Verify the number of indexed images and predictions.
    """

    print("\nCHECKING DATASET INDEXES")
    print("=" * 70)

    indexes = data_loader.ARCHIVE_INDEX

    for dataset_name, expected in EXPECTED_COUNTS.items():

        if dataset_name not in indexes:
            raise RuntimeError(
                f"Dataset index missing: {dataset_name}"
            )

        samples = indexes[dataset_name].get("samples", {})

        image_count = sum(
            bool(sample.get("image"))
            for sample in samples.values()
        )

        prediction_count = sum(
            len(sample.get("predictions", []))
            for sample in samples.values()
        )

        print(f"\n{dataset_name.upper()}")
        print("Original images:", image_count)
        print("Predictions:", prediction_count)

        if len(samples) != expected["images"]:
            raise RuntimeError(
                f"{dataset_name}: expected "
                f"{expected['images']} samples, found {len(samples)}."
            )

        if image_count != expected["images"]:
            raise RuntimeError(
                f"{dataset_name}: expected "
                f"{expected['images']} original images, "
                f"found {image_count}."
            )

        if prediction_count != expected["predictions"]:
            raise RuntimeError(
                f"{dataset_name}: expected "
                f"{expected['predictions']} predictions, "
                f"found {prediction_count}."
            )

    print("\nAll dataset indexes passed their count checks.")


# 4. Verify preprocessing results

def check_preprocessing_results(records):
    """
    Verify that all expected preprocessing records passed.
    """

    print("\nVERIFYING PREPROCESSING RESULTS")
    print("=" * 70)

    if len(records) != EXPECTED_TOTAL_RECORDS:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL_RECORDS} preprocessing records, "
            f"but received {len(records)}."
        )

    for dataset_name, expected in EXPECTED_COUNTS.items():

        dataset_records = [
            record for record in records
            if record.get("dataset") == dataset_name
        ]

        passed = sum(
            record.get("status") == "PASSED"
            for record in dataset_records
        )

        failed = sum(
            record.get("status") == "FAILED"
            for record in dataset_records
        )

        images = sum(
            record.get("file_type") == "original_image"
            for record in dataset_records
        )

        predictions = sum(
            record.get("file_type") == "prediction"
            for record in dataset_records
        )

        print(f"\n{dataset_name.upper()}")
        print("Total records:", len(dataset_records))
        print("Passed:", passed)
        print("Failed:", failed)
        print("Original images:", images)
        print("Predictions:", predictions)

        if len(dataset_records) != expected["records"]:
            raise RuntimeError(
                f"{dataset_name}: expected "
                f"{expected['records']} records, "
                f"found {len(dataset_records)}."
            )

        if passed != expected["records"] or failed != 0:
            raise RuntimeError(
                f"{dataset_name} preprocessing did not fully pass."
            )

        if images != expected["images"]:
            raise RuntimeError(
                f"{dataset_name}: incorrect number of processed images."
            )

        if predictions != expected["predictions"]:
            raise RuntimeError(
                f"{dataset_name}: incorrect number of processed predictions."
            )

    print("\nALL PREPROCESSING RECORDS PASSED.")


# 5. Main pipeline

def main():

    print("\n" + "=" * 75)
    print("MICROSCOPY QUALITY ASSESSMENT PROJECT")
    print("GROUND-TRUTH-INDEPENDENT DATA PIPELINE")
    print("=" * 75)

    print("\nDEVELOPMENT RESTRICTIONS")
    print("- Ground-truth annotations: EXCLUDED")
    print("- FIB-SEM key.csv: EXCLUDED")
    print("- FIB-SEM mask-slot mappings: EXCLUDED")
    print("- Prediction modification: DISABLED")
    print("- Training and validation split: NOT CREATED")

    # Step 0: Display the compute device.

    print("\nSTEP 0: COMPUTING DEVICE")

    print_device_info()

    # Step 1: Explore and index datasets.

    print("\nSTEP 1: DATASET EXPLORATION AND INDEXING")

    explorer_reports = data_loader.run_data_explorer()

    # Step 2: Verify exploration and indexes.

    print("\nSTEP 2: VERIFY DATASET INDEXES")

    check_explorer_reports(explorer_reports)

    check_dataset_indexes()

    # Step 3: Preprocess CryoET.

    all_records = []

    print("\nSTEP 3: PREPROCESS CRYO-ET")

    process_binary_dataset("cryoet", all_records)

    gc.collect()

    # Step 4: Preprocess placenta.

    print("\nSTEP 4: PREPROCESS PLACENTA")

    process_binary_dataset("placenta", all_records)

    gc.collect()

    # Step 5: Preprocess FIB-SEM original images only.

    print("\nSTEP 5: PREPROCESS FIB-SEM")

    process_fibsem_images(all_records)

    gc.collect()

    # Step 6: Save reports, including any failures.

    print("\nSTEP 6: SAVE PREPROCESSING REPORTS")

    save_reports(all_records)

    # Step 7: Verify all expected results.

    print("\nSTEP 7: FINAL PIPELINE VALIDATION")

    check_preprocessing_results(all_records)

    # Step 8: Display the final success message.

    print("\n" + "=" * 75)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("CryoET: 47 original images and 376 predictions.")
    print("Placenta: 20 original images and 200 predictions.")
    print("FIB-SEM: 169 original images.")
    print("Total preprocessing records:", EXPECTED_TOTAL_RECORDS)

    print("\nAll preprocessing records passed.")
    print("Ground-truth annotations were not used.")
    print("FIB-SEM key.csv was not accessed.")
    print("Predicted segmentation masks were saved unchanged.")
    print("No training or validation split was created.")


# 6. Execution

if __name__ == "__main__":
    main()
