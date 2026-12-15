
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tifffile

from remotezip import RemoteZip
from io import BytesIO

# ------------------------------------------------
# 1. DATASET URL
# ------------------------------------------------

ZIP_URL = (
    "https://zenodo.org/api/records/24786597/"
    "files/data.zip/content"
)

BASE_URL = "https://zenodo.org/api/records/24786597/files/"

# ------------------------------------------------
# 2. LOAD CSV METADATA DIRECTLY FROM ZENODO
# ------------------------------------------------

def load_remote_csv(filename):

    url = BASE_URL + filename + "/content"

    response = requests.get(url, timeout=60)

    response.raise_for_status()

    return pd.read_csv(BytesIO(response.content))


data_df = load_remote_csv("data.csv")
key_df = load_remote_csv("key.csv")
labels_df = load_remote_csv("labels.csv")

print("DATASET METADATA LOADED")

print("\nData shape:", data_df.shape)
print("Key shape:", key_df.shape)
print("Labels shape:", labels_df.shape)

# ------------------------------------------------
# 3. OPEN REMOTE ZIP WITHOUT DOWNLOADING IT ALL
# ------------------------------------------------

print("\nConnecting to remote ZIP archive...")

remote_zip = RemoteZip(ZIP_URL)

all_files = remote_zip.namelist()

print("Total files inside ZIP:", len(all_files))

print("\nFirst 20 files:")

for filename in all_files[:20]:
    print(filename)

# ------------------------------------------------
# 4. FIND FILES USING THEIR INTERNAL ZIP PATHS
# ------------------------------------------------

def find_archive_file(path):

    if path in all_files:
        return path

    # Try matching by normalized path
    normalized = path.replace("\\", "/").lstrip("./")

    for archive_path in all_files:

        candidate = archive_path.replace("\\", "/")

        if candidate == normalized:
            return archive_path

    raise FileNotFoundError(
        f"File not found inside ZIP: {path}"
    )


# ------------------------------------------------
# 5. READ AN INDIVIDUAL TIFF FROM REMOTE ZIP
# ------------------------------------------------

def load_remote_tiff(path):

    archive_path = find_archive_file(path)

    with remote_zip.open(archive_path) as file:

        image_bytes = file.read()

    image = tifffile.imread(
        BytesIO(image_bytes)
    )

    return image


# ------------------------------------------------
# 6. SELECT ONE IMAGE
# ------------------------------------------------

sample_id = "img_0001"

sample = data_df[
    data_df["image_id"] == sample_id
]

if sample.empty:
    raise ValueError(f"Image not found: {sample_id}")

sample = sample.iloc[0]

print("\nSELECTED IMAGE:", sample_id)

# Original microscopy image
original_path = sample["image"]

# Four candidate segmentation masks
mask_paths = {
    "A": sample["label_A"],
    "B": sample["label_B"],
    "C": sample["label_C"],
    "D": sample["label_D"]
}

print("\nOriginal image path:")
print(original_path)

print("\nSegmentation paths:")

for slot, path in mask_paths.items():
    print(slot, ":", path)

# ------------------------------------------------
# 7. LOAD ORIGINAL IMAGE AND MASKS
# ------------------------------------------------

print("\nLoading selected files from remote ZIP...")

original_image = load_remote_tiff(original_path)

masks = {}

for slot, path in mask_paths.items():

    masks[slot] = load_remote_tiff(path)

print("\nFILES LOADED SUCCESSFULLY")

print("Original image shape:", original_image.shape)

for slot, mask in masks.items():

    print(
        f"Mask {slot}:",
        mask.shape,
        mask.dtype,
        "Unique values:",
        np.unique(mask)[:10]
    )

# ------------------------------------------------
# 8. IDENTIFY THE PROOFREAD SEGMENTATION
# ------------------------------------------------

key_row = key_df[
    key_df["image_id"] == sample_id
].iloc[0]

print("\nPROOFREAD REFERENCE")

proofread_slot = None

for slot in ["A", "B", "C", "D"]:

    model_name = key_row[slot]

    print(f"Slot {slot}: {model_name}")

    if str(model_name).lower() == "proofread":
        proofread_slot = slot

print("\nProofread slot:", proofread_slot)

# ------------------------------------------------
# 9. VISUALISE ORIGINAL IMAGE AND FOUR MASKS
# ------------------------------------------------

fig, axes = plt.subplots(
    1, 5,
    figsize=(22, 6)
)

axes[0].imshow(
    original_image,
    cmap="gray"
)

axes[0].set_title("Original microscopy image")

axes[0].axis("off")

for index, slot in enumerate(["A", "B", "C", "D"]):

    axes[index + 1].imshow(
        masks[slot],
        cmap="viridis"
    )

    label = key_row[slot]

    title = f"Slot {slot}: {label}"

    if slot == proofread_slot:
        title += "\n(PROOFREAD)"

    axes[index + 1].set_title(title)

    axes[index + 1].axis("off")

plt.tight_layout()

plt.show()

# ------------------------------------------------
# 10. BASIC MASK STATISTICS
# ------------------------------------------------

print("\nSEGMENTATION MASK STATISTICS")

for slot, mask in masks.items():

    print(f"\nSlot {slot}")

    print("Shape:", mask.shape)

    print("Data type:", mask.dtype)

    print("Minimum:", np.min(mask))

    print("Maximum:", np.max(mask))

    print("Mean:", np.mean(mask))

    print("Unique values:", len(np.unique(mask)))

    print("Foreground pixels:", np.count_nonzero(mask))

print("\nREMOTE IMAGE INSPECTION COMPLETE")
