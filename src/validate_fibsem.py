
import pandas as pd

from src.fibsem_loader import download_csv


def validate_fibsem():

    print("\nVALIDATING FIB-SEM DATASET")
    print("=" * 60)

    data = download_csv("data.csv")
    key = download_csv("key.csv")

    # Check that both files contain the same images.
    assert set(data["image_id"]) == set(key["image_id"]), \
        "Image IDs do not match!"

    print("Image count:", len(data))

    # Check the proofread mapping.
    proofread_counts = (
        key[["A", "B", "C", "D"]]
        .eq("proofread")
        .sum(axis=1)
    )

    print("Images with exactly one proofread reference:",
          (proofread_counts == 1).sum())

    print("Images with incorrect proofread mapping:",
          (proofread_counts != 1).sum())

    # Check model counts.
    model_counts = (
        key[["A", "B", "C", "D"]]
        .apply(lambda row: row.str.startswith("model_").sum(), axis=1)
    )

    print("Images with exactly three model predictions:",
          (model_counts == 3).sum())

    # Check that all image and mask paths are present.
    path_columns = [
        "image",
        "label_A",
        "label_B",
        "label_C",
        "label_D"
    ]

    missing = data[path_columns].isna().sum()

    print("\nMissing file paths:")
    print(missing)

    print("\nValidation completed.")


if __name__ == "__main__":
    validate_fibsem()
