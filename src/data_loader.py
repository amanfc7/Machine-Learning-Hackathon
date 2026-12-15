
"""
Microscopy Dataset Explorer
---------------------------

Inspects and visualises three microscopy segmentation datasets
hosted on Zenodo WITHOUT downloading all dataset files.

Datasets:
1. Synaptic Vesicles Cryo-ET
2. Human Placenta Synchrotron CT
3. FIB-SEM Lamella Milling

Features:
- Connects directly to Zenodo API
- Retrieves online file URLs
- Displays dataset metadata
- Displays file inventory and sizes
- Reads supported CSV files directly online
- Loads selected images from online URLs into memory
- Image dimensions and data type inspection
- Image intensity statistics
- Possible image/mask identification
- Image visualisation
- Dataset size and format statistics
- Saves an inspection report locally

Requirements:
    pip install requests pandas numpy matplotlib pillow tifffile tqdm

Run:
    python microscopy_dataset_explorer.py

For Google Colab:
    Run the code in a notebook cell.

IMPORTANT:
    Dataset files are not automatically downloaded to disk.
    Selected files are read into memory when supported.
"""

import os
import re
import json
import io
import requests
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tifffile

from PIL import Image
from pathlib import Path
from collections import Counter
from urllib.parse import quote

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path("Microscopy_Dataset_Inspection")

DATASETS = {
    "Synaptic_Vesicles_CryoET": "24830753",
    "Human_Placenta_Synchrotron_CT": "24831145",
    "FIBSEM_Lamella_Milling": "24786597"
}

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".tif", ".tiff",
    ".bmp"
}

CSV_EXTENSIONS = {".csv"}

MAX_PREVIEW_IMAGES = 5

# Maximum size of an individual file to read into memory.
# Files larger than this will be skipped.
MAX_REMOTE_FILE_SIZE_MB = 100

HEADERS = {
    "User-Agent": "Microscopy-Dataset-Explorer/1.0"
}

REQUEST_TIMEOUT = 60


# ============================================================
# 2. CONNECT TO ZENODO
# ============================================================

def get_zenodo_record(record_id):

    url = f"https://zenodo.org/api/records/{record_id}"

    response = requests.get(
        url,
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# 3. GET DATASET FILE INFORMATION
# ============================================================

def get_dataset_files(record):

    files = record.get("files", [])

    file_information = []

    for file_info in files:

        filename = file_info.get("key", "Unknown")

        file_size = file_info.get("size", 0)

        file_url = file_info.get("links", {}).get("self")

        if not file_url:

            file_url = (
                "https://zenodo.org/records/"
                + str(record.get("id"))
                + "/files/"
                + quote(filename)
            )

        file_information.append({

            "filename": filename,

            "size_bytes": file_size,

            "size_MB": round(
                file_size / (1024 ** 2), 2
            ),

            "url": file_url

        })

    return file_information


# ============================================================
# 4. DISPLAY DATASET METADATA
# ============================================================

def inspect_dataset_metadata(dataset_name, record_id):

    print("\n" + "=" * 75)

    print("DATASET:", dataset_name)

    print("=" * 75)

    record = get_zenodo_record(record_id)

    metadata = record.get("metadata", {})

    print("\nTITLE:")

    print(metadata.get("title", "Unknown"))

    print("\nDESCRIPTION:")

    description = metadata.get(
        "description",
        "Not available"
    )

    print(description[:1500])

    print("\nCREATORS:")

    creators = metadata.get("creators", [])

    for creator in creators:

        print("-", creator.get("name", "Unknown"))

    print("\nPUBLICATION DATE:")

    print(metadata.get("publication_date", "Unknown"))

    print("\nDOI:")

    print(metadata.get("doi", "Not available"))

    print("\nZENODO LINK:")

    print(
        f"https://zenodo.org/records/{record_id}"
    )

    return record


# ============================================================
# 5. ONLINE FILE INVENTORY
# ============================================================

def inspect_file_inventory(file_information):

    print("\nONLINE FILE INVENTORY")

    print("-" * 60)

    print("Total files:", len(file_information))

    total_bytes = sum(
        item["size_bytes"]
        for item in file_information
    )

    print(
        "Total dataset size:",
        round(total_bytes / (1024 ** 3), 3),
        "GB"
    )

    extension_counts = Counter()

    for item in file_information:

        filename = item["filename"]

        extension = Path(filename).suffix.lower()

        extension_counts[extension] += 1

        print("\nFilename:", filename)

        print("Size:", item["size_MB"], "MB")

        print("URL:", item["url"])

    print("\nFILE FORMAT SUMMARY")

    for extension, count in extension_counts.most_common():

        print(
            extension or "[no extension]",
            ":",
            count
        )

    return extension_counts


# ============================================================
# 6. READ ONLINE FILE INTO MEMORY
# ============================================================

def read_remote_file(file_url, filename, file_size):

    size_mb = file_size / (1024 ** 2)

    if size_mb > MAX_REMOTE_FILE_SIZE_MB:

        print(
            "Skipped large remote file:",
            filename,
            f"({size_mb:.2f} MB)"
        )

        return None

    try:

        response = requests.get(
            file_url,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        return response.content

    except Exception as error:

        print(
            "Could not access remote file:",
            filename,
            error
        )

        return None


# ============================================================
# 7. LOAD IMAGE FROM ONLINE URL
# ============================================================

def load_remote_image(file_url, filename, file_size):

    extension = Path(filename).suffix.lower()

    supported_formats = IMAGE_EXTENSIONS

    if extension not in supported_formats:

        return None

    file_bytes = read_remote_file(
        file_url,
        filename,
        file_size
    )

    if file_bytes is None:

        return None

    try:

        if extension in [".tif", ".tiff"]:

            image = tifffile.imread(
                io.BytesIO(file_bytes)
            )

        else:

            image = np.array(
                Image.open(
                    io.BytesIO(file_bytes)
                )
            )

        return image

    except Exception as error:

        print(
            "Image loading error:",
            filename,
            error
        )

        return None


# ============================================================
# 8. IMAGE STATISTICS
# ============================================================

def inspect_image(image, filename):

    if image is None:

        return None

    if image.size == 0:

        return None

    if not np.issubdtype(image.dtype, np.number):

        print("Non-numeric image skipped:", filename)

        return None

    finite_values = image[np.isfinite(image)]

    if finite_values.size == 0:

        print("No finite pixel values:", filename)

        return None

    stats = {

        "filename": filename,

        "shape": str(image.shape),

        "dtype": str(image.dtype),

        "minimum": float(np.min(finite_values)),

        "maximum": float(np.max(finite_values)),

        "mean": float(np.mean(finite_values)),

        "std": float(np.std(finite_values))

    }

    print("\nIMAGE:", filename)

    print("Shape:", image.shape)

    print("Data type:", image.dtype)

    print("Minimum:", stats["minimum"])

    print("Maximum:", stats["maximum"])

    print("Mean:", round(stats["mean"], 4))

    print(
        "Standard deviation:",
        round(stats["std"], 4)
    )

    return stats


# ============================================================
# 9. INSPECT CSV FILES DIRECTLY ONLINE
# ============================================================

def inspect_remote_csv(file_information):

    csv_reports = []

    print("\nCSV METADATA INSPECTION")

    print("-" * 60)

    for item in file_information:

        filename = item["filename"]

        extension = Path(filename).suffix.lower()

        if extension not in CSV_EXTENSIONS:

            continue

        print("\nCSV FILE:", filename)

        file_bytes = read_remote_file(
            item["url"],
            filename,
            item["size_bytes"]
        )

        if file_bytes is None:

            continue

        try:

            df = pd.read_csv(
                io.BytesIO(file_bytes)
            )

            print("Rows:", len(df))

            print("Columns:", list(df.columns))

            print("\nFirst five rows:")

            print(df.head().to_string())

            print("\nMissing values:")

            print(df.isnull().sum().to_string())

            csv_reports.append({

                "filename": filename,

                "rows": len(df),

                "columns": list(df.columns),

                "missing_values": (
                    df.isnull().sum().to_dict()
                )

            })

            # Special attention to proofread labels
            if "key" in filename.lower():

                print("\nPOSSIBLE LABEL/KEY FILE DETECTED")

                print("Unique values per column:")

                for column in df.columns:

                    print(
                        column,
                        ":",
                        df[column].nunique()
                    )

        except Exception as error:

            print("Could not read CSV:", error)

    if not csv_reports:

        print("No readable CSV files found.")

    return csv_reports


# ============================================================
# 10. IDENTIFY POSSIBLE IMAGE AND MASK FILES
# ============================================================

def classify_image_files(image_files):

    results = []

    for item in image_files:

        filename = item["filename"]

        name = filename.lower()

        if re.search(
            r"mask|label|seg|prediction|pred|ground.?truth|gt",
            name
        ):

            category = "Possible segmentation mask"

        else:

            category = "Possible microscopy image"

        results.append({

            "filename": filename,

            "category": category,

            "url": item["url"]

        })

    return results


# ============================================================
# 11. VISUALISE REMOTE IMAGES
# ============================================================

def show_remote_images(image_files, dataset_name):

    if not image_files:

        print("No supported image files found.")

        return

    sample_files = image_files[:MAX_PREVIEW_IMAGES]

    loaded_images = []

    print("\nLOADING ONLINE IMAGE PREVIEWS")

    for item in sample_files:

        image = load_remote_image(

            item["url"],

            item["filename"],

            item["size_bytes"]

        )

        if image is not None:

            loaded_images.append({

                "filename": item["filename"],

                "image": image

            })

    if not loaded_images:

        print("No images could be loaded.")

        return

    fig, axes = plt.subplots(

        len(loaded_images),

        1,

        figsize=(9, 4 * len(loaded_images))

    )

    if len(loaded_images) == 1:

        axes = [axes]

    for ax, item in zip(axes, loaded_images):

        image = item["image"]

        if image.ndim == 3 and image.shape[-1] in (3, 4):

            ax.imshow(image)

        elif image.ndim == 2:

            ax.imshow(
                image,
                cmap="gray"
            )

        else:

            # For 3D volumes, show a central slice
            if image.ndim == 3:

                middle_slice = image.shape[0] // 2

                ax.imshow(
                    image[middle_slice],
                    cmap="gray"
                )

            else:

                ax.text(
                    0.5,
                    0.5,
                    f"Unsupported shape: {image.shape}",
                    ha="center",
                    va="center"
                )

        ax.set_title(

            f"{item['filename']}\n"
            f"Shape: {image.shape}"

        )

        ax.axis("off")

    fig.suptitle(

        dataset_name,

        fontsize=14

    )

    plt.tight_layout()

    output_dir = BASE_DIR / "inspection_results"

    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    output_path = output_dir / (

        dataset_name + "_preview.png"

    )

    plt.savefig(

        output_path,

        dpi=150,

        bbox_inches="tight"

    )

    plt.show()

    plt.close()

    print("Preview saved:", output_path)


# ============================================================
# 12. INSPECT ONE DATASET
# ============================================================

def inspect_dataset(dataset_name, record_id):

    record = inspect_dataset_metadata(

        dataset_name,

        record_id

    )

    file_information = get_dataset_files(record)

    extension_counts = inspect_file_inventory(

        file_information

    )

    image_files = [

        item for item in file_information

        if Path(item["filename"]).suffix.lower()
        in IMAGE_EXTENSIONS

    ]

    print("\nIMAGE-LIKE FILES FOUND:", len(image_files))

    image_stats = []

    print("\nIMAGE INSPECTION")

    print("-" * 60)

    # Inspect image metadata and load only selected previews.
    # This avoids reading every large image into memory.

    for item in image_files[:MAX_PREVIEW_IMAGES]:

        image = load_remote_image(

            item["url"],

            item["filename"],

            item["size_bytes"]

        )

        if image is not None:

            stats = inspect_image(

                image,

                item["filename"]

            )

            if stats is not None:

                image_stats.append(stats)

    # Read CSV files directly from Zenodo
    csv_reports = inspect_remote_csv(

        file_information

    )

    classification = classify_image_files(

        image_files

    )

    print("\nPOSSIBLE IMAGE/MASK CLASSIFICATION")

    print("-" * 60)

    for item in classification:

        print(

            item["filename"],

            "->",

            item["category"]

        )

    show_remote_images(

        image_files,

        dataset_name

    )

    return {

        "dataset_name": dataset_name,

        "record_id": record_id,

        "number_of_files": len(file_information),

        "number_of_images": len(image_files),

        "total_size_MB": sum(

            item["size_MB"]

            for item in file_information

        ),

        "file_inventory": file_information,

        "file_format_counts": dict(extension_counts),

        "image_statistics": image_stats,

        "csv_reports": csv_reports,

        "classification": classification

    }


# ============================================================
# 13. SAVE REPORTS
# ============================================================

def save_reports(reports):

    output_dir = BASE_DIR / "inspection_results"

    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    report_path = output_dir / "dataset_report.json"

    with open(

        report_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            reports,

            file,

            indent=4,

            default=str

        )

    print("\nJSON REPORT SAVED:", report_path)

    for report in reports:

        name = report["dataset_name"]

        stats_path = output_dir / (

            name + "_image_statistics.csv"

        )

        pd.DataFrame(

            report["image_statistics"]

        ).to_csv(

            stats_path,

            index=False

        )

        print("CSV REPORT SAVED:", stats_path)


# ============================================================
# 14. MAIN PROGRAM
# ============================================================

def main():

    print("=" * 75)

    print("MICROSCOPY DATASET EXPLORER")

    print("REMOTE ZENODO INSPECTION")

    print("=" * 75)

    BASE_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    reports = []

    for dataset_name, record_id in DATASETS.items():

        try:

            report = inspect_dataset(

                dataset_name,

                record_id

            )

            reports.append(report)

        except Exception as error:

            print("\nERROR PROCESSING:", dataset_name)

            print(error)

    save_reports(reports)

    print("\n" + "=" * 75)

    print("DATASET INSPECTION FINISHED")

    print("=" * 75)

    print("\nNo complete datasets were downloaded.")

    print("Selected online files were read into memory.")

    print("\nInspection results stored in:")

    print(BASE_DIR.resolve())


if __name__ == "__main__":

    main()
