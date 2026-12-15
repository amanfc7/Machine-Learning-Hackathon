
"""
Dataset Split
-------------

Creates a batch-based training and validation split
for the FIB-SEM development dataset.

Training:
    Batches 01–05 (125 images)

Validation:
    Batches 06–07 (44 images)

The proofread slot is identified dynamically using key.csv.
"""

from pathlib import Path
from io import BytesIO

import pandas as pd
import requests


RECORD_ID = "24786597"

BASE_URL = (
    f"https://zenodo.org/api/records/{RECORD_ID}/files"
)


def load_csv(filename):
    """Download and load a CSV file from Zenodo."""

    url = f"{BASE_URL}/{filename}/content"

    response = requests.get(url, timeout=60)
    response.raise_for_status()

    return pd.read_csv(BytesIO(response.content))


def create_dataset_split():

    print("\n" + "=" * 60)
    print("CREATING FIB-SEM DATASET SPLIT")
    print("=" * 60)

    # Load dataset metadata
    data_df = load_csv("data.csv")
    key_df = load_csv("key.csv")

    # Combine image information and model/proofread mapping
    df = data_df.merge(
        key_df,
        on="image_id",
        validate="one_to_one"
    )

    # Extract batch name from image path
    df["batch"] = df["image"].str.extract(
        r"(batch_\d+)"
    )

    # Define our internal development split
    train_batches = [
        "batch_01",
        "batch_02",
        "batch_03",
        "batch_04",
        "batch_05"
    ]

    validation_batches = [
        "batch_06",
        "batch_07"
    ]

    df["split"] = df["batch"].map(
        lambda batch: (
            "train" if batch in train_batches
            else "validation" if batch in validation_batches
            else "unknown"
        )
    )

    # Identify the proofread mask for each image
    slots = ["A", "B", "C", "D"]

    def find_proofread_slot(row):

        proofread_slots = [
            slot for slot in slots
            if row[slot] == "proofread"
        ]

        if len(proofread_slots) != 1:
            raise ValueError(
                f"Expected exactly one proofread slot "
                f"for image {row['image_id']}"
            )

        return proofread_slots[0]

    df["proofread_slot"] = df.apply(
        find_proofread_slot,
        axis=1
    )

    # Validate split assignments
    if (df["split"] == "unknown").any():
        raise ValueError(
            "Some images have no assigned split."
        )

    if df["image_id"].duplicated().any():
        raise ValueError(
            "Duplicate image IDs found."
        )

    if len(df) != 169:
        raise ValueError(
            f"Expected 169 images, found {len(df)}."
        )

    # Save split information
    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "dataset_split.csv"

    df.to_csv(output_file, index=False)

    # Print summary
    print("\nImages per split:")
    print(df.groupby("split").size())

    print("\nImages per batch:")
    print(
        df.groupby(["batch", "split"])
        .size()
    )

    print("\nProofread slot distribution:")
    print(df["proofread_slot"].value_counts())

    print("\nDataset split saved to:")
    print(output_file)

    print("\nDataset split completed successfully!")

    return df
