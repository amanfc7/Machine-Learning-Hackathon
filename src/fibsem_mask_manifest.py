
import json
from pathlib import Path

import pandas as pd

from src.data_loader import download_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "fibsem"
    / "preprocessing"
)

EXPECTED_IMAGES = 169
EXPECTED_SLOTS = {"A", "B", "C", "D"}
EXPECTED_ROWS = EXPECTED_IMAGES * len(EXPECTED_SLOTS)


def load_label_metadata():
    """Download permitted FIB-SEM path metadata only."""

    print("Downloading labels.csv metadata...")

    dataframe = download_csv("labels.csv")

    required_columns = {
        "image_id",
        "slot",
        "image",
        "label",
    }

    missing = required_columns.difference(dataframe.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    return dataframe[list(required_columns)]



def validate_manifest(dataframe):
    """Validate image and mask path relationships without loading TIFFs."""

    if len(dataframe) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows, found {len(dataframe)}."
        )

    if dataframe.isnull().any().any():
        raise ValueError("Missing metadata values detected.")

    if dataframe["image_id"].nunique() != EXPECTED_IMAGES:
        raise ValueError("Unexpected number of unique image IDs.")

    if dataframe.duplicated(["image_id", "slot"]).any():
        raise ValueError("Duplicate image_id and slot combinations.")

    for _, row in dataframe.iterrows():

        image_id = str(row["image_id"])
        slot = str(row["slot"]).upper()

        image_path = Path(str(row["image"]))
        label_path = Path(str(row["label"]))

        if slot not in EXPECTED_SLOTS:
            raise ValueError(
                f"{image_id}: unexpected slot {slot}."
            )

        if image_path.suffix.lower() not in {".tif", ".tiff"}:
            raise ValueError(
                f"{image_id}, slot {slot}: invalid image path."
            )

        if label_path.suffix.lower() not in {".tif", ".tiff"}:
            raise ValueError(
                f"{image_id}, slot {slot}: invalid mask path."
            )

        if image_path.stem != image_id:
            raise ValueError(
                f"{image_id}, slot {slot}: image filename mismatch."
            )

        if label_path.stem != image_id:
            raise ValueError(
                f"{image_id}, slot {slot}: mask filename mismatch."
            )

        if image_path.parent.name.lower() != f"sem-{slot}".lower():
            raise ValueError(
                f"{image_id}, slot {slot}: unexpected image folder."
            )

        if label_path.parent.name.lower() != f"sem-{slot}_labels".lower():
            raise ValueError(
                f"{image_id}, slot {slot}: unexpected label folder."
            )

    print("Metadata validation passed.")
    print("Unique image IDs:", dataframe["image_id"].nunique())
    print("Image-mask path records:", len(dataframe))
    print("Slots per image:", len(EXPECTED_SLOTS))



def save_manifest(dataframe):
    """Save metadata inventory without accessing mask contents."""

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    dataframe = dataframe.sort_values(
        ["image_id", "slot"]
    ).reset_index(drop=True)

    csv_path = OUTPUT_ROOT / "fibsem_mask_path_inventory.csv"
    json_path = OUTPUT_ROOT / "fibsem_mask_inventory_summary.json"

    dataframe.to_csv(csv_path, index=False)

    summary = {
        "dataset": "FIB-SEM",
        "images": EXPECTED_IMAGES,
        "mask_paths": len(dataframe),
        "slots": sorted(EXPECTED_SLOTS),
        "ground_truth_loaded": False,
        "key_csv_accessed": False,
        "segmentation_tiffs_loaded": False,
        "prediction_slots_identified": False,
        "purpose": (
            "Path inventory only. The CSV does not identify "
            "which slot is proofread or which slots are predictions."
        ),
        "csv_report": str(csv_path.relative_to(PROJECT_ROOT)),
    }

    with open(json_path, "w") as file:
        json.dump(summary, file, indent=4)

    print("\nSaved inventory:", csv_path)
    print("Saved summary:", json_path)


def main():
    print("=" * 70)
    print("FIB-SEM MASK PATH INVENTORY")
    print("=" * 70)

    dataframe = load_label_metadata()

    validate_manifest(dataframe)

    save_manifest(dataframe)

    print("\nNo segmentation TIFFs were loaded.")
    print("No proofread-mask identities were used.")
    print("key.csv was not accessed.")
    print("\nFIB-SEM PATH INVENTORY COMPLETED.")


if __name__ == "__main__":
    main()
