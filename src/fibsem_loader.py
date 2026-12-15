
"""
FIB-SEM Dataset Loader
----------------------

Loads one microscopy image and its segmentation masks
directly from the remote Zenodo ZIP archive.

The complete ZIP is not downloaded.
"""

from io import BytesIO
from pathlib import Path

import requests
import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt

from remotezip import RemoteZip


RECORD_ID = "24786597"

BASE_URL = (
    f"https://zenodo.org/api/records/{RECORD_ID}/files"
)

ZIP_URL = f"{BASE_URL}/data.zip/content"

RESULTS_DIR = Path("results")


def download_csv(filename):
    """Read a small CSV file directly from Zenodo."""

    url = f"{BASE_URL}/{filename}/content"

    response = requests.get(url, timeout=60)
    response.raise_for_status()

    return pd.read_csv(BytesIO(response.content))


def load_tiff_from_zip(zip_file, filename):
    """Read a TIFF file from the remote ZIP archive."""

    image_bytes = zip_file.read(filename)

    return tifffile.imread(BytesIO(image_bytes))


def inspect_fibsem_sample(image_id="img_0001"):
    """
    Load one image, three model predictions,
    and its proofread reference mask.
    """

    print("\n" + "=" * 70)
    print("FIB-SEM SAMPLE LOADING")
    print("=" * 70)

    # ------------------------------------------------
    # 1. Load dataset metadata
    # ------------------------------------------------

    print("\nLoading CSV metadata...")

    data_df = download_csv("data.csv")
    key_df = download_csv("key.csv")

    # Find the selected image.

    data_matches = data_df[data_df["image_id"] == image_id]
    key_matches = key_df[key_df["image_id"] == image_id]

    if data_matches.empty or key_matches.empty:
        raise ValueError(f"Image {image_id} was not found.")

    data_row = data_matches.iloc[0]
    key_row = key_matches.iloc[0]

    # ------------------------------------------------
    # 2. Identify model and proofread slots
    # ------------------------------------------------

    slot_mapping = {
        slot: key_row[slot]
        for slot in ["A", "B", "C", "D"]
    }

    print("\nSegmentation mapping:")

    for slot, model_name in slot_mapping.items():
        print(f"Slot {slot}: {model_name}")

    proofread_slots = [
        slot for slot, name in slot_mapping.items()
        if name == "proofread"
    ]

    if len(proofread_slots) != 1:
        raise ValueError(
            f"Expected one proofread mask, found {len(proofread_slots)}"
        )

    proofread_slot = proofread_slots[0]

    # ------------------------------------------------
    # 3. Open remote ZIP
    # ------------------------------------------------

    print("\nConnecting to remote ZIP archive...")
    print("The complete ZIP will NOT be downloaded.")

    with RemoteZip(ZIP_URL) as zip_file:

        # Load original microscopy image.

        image_path = data_row["image"]

        print("\nLoading original image:")
        print(image_path)

        original_image = load_tiff_from_zip(
            zip_file,
            image_path
        )

        # Load all four segmentation masks.

        masks = {}

        for slot in ["A", "B", "C", "D"]:

            mask_path = data_row[f"label_{slot}"]

            print(f"Loading mask {slot}: {mask_path}")

            masks[slot] = load_tiff_from_zip(
                zip_file,
                mask_path
            )

    # ------------------------------------------------
    # 4. Print image information
    # ------------------------------------------------

    print("\n" + "-" * 50)
    print("IMAGE INFORMATION")
    print("-" * 50)

    print("Image ID:", image_id)
    print("Image shape:", original_image.shape)
    print("Image dtype:", original_image.dtype)

    print("\nMASK INFORMATION")

    for slot, mask in masks.items():

        print(f"\nSlot {slot} ({slot_mapping[slot]})")

        print("Shape:", mask.shape)
        print("Data type:", mask.dtype)
        print("Unique values:", np.unique(mask))
        print("Foreground pixels:", np.count_nonzero(mask))

    # ------------------------------------------------
    # 5. Display image and segmentations
    # ------------------------------------------------

    model_slots = [
        slot for slot, name in slot_mapping.items()
        if name != "proofread"
    ]

    display_slots = model_slots + [proofread_slot]

    fig, axes = plt.subplots(
        1, 5,
        figsize=(22, 6)
    )

    axes[0].imshow(original_image, cmap="gray")
    axes[0].set_title("Original image")

    for index, slot in enumerate(display_slots, start=1):

        axes[index].imshow(masks[slot], cmap="viridis")

        axes[index].set_title(
            f"{slot_mapping[slot]}\nSlot {slot}"
        )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"FIB-SEM segmentation comparison: {image_id}"
    )

    plt.tight_layout()

    # ------------------------------------------------
    # 6. Save result
    # ------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = RESULTS_DIR / f"{image_id}_comparison.png"

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print("\nComparison saved to:", output_path.resolve())

    print("\nFIB-SEM sample loading completed!")

    return {
        "image_id": image_id,
        "image": original_image,
        "masks": masks,
        "slot_mapping": slot_mapping,
        "proofread_slot": proofread_slot
    }
