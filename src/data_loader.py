
"""
MICROSCOPY DATASET EXPLORER AND LOCAL ARCHIVE LOADER
====================================================

Downloads complete Zenodo ZIP archives to JupyterHub storage.
Reads permitted TIFF files from local ZIP archives.

Development restrictions:
- CryoET: original images and model predictions only.
- Placenta: original images and model predictions only.
- FIB-SEM: original images only.
- Never open ground-truth TIFF files.
- Never read FIB-SEM key.csv.
- Never load FIB-SEM label masks during development.

Requirements:
    pip install requests pandas numpy matplotlib pillow tifffile remotezip

Run:
    python -m src.data_loader
"""

import io
import re
import json
import html
import time
import random
import zipfile
import warnings

from pathlib import Path
from collections import Counter, defaultdict
from urllib.parse import quote

import requests
import numpy as np
import pandas as pd
import tifffile

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path("Microscopy_Dataset_Inspection")
OUTPUT_DIR = BASE_DIR / "inspection_results"

# Complete ZIP archives are stored here.
ARCHIVE_DIR = Path("data/archives/complete")

# Cache of permitted TIFF arrays stored as TIFF files.
TIFF_CACHE_DIR = Path("data/archives/member_cache")

DATASETS = {
    "cryoet": {
        "name": "Synaptic Vesicles CryoET",
        "record_id": "24830753",
    },
    "placenta": {
        "name": "Human Placenta Synchrotron CT",
        "record_id": "24831145",
    },
    "fibsem": {
        "name": "FIB-SEM Lamella Milling",
        "record_id": "24786597",
    },
}

ZIP_EXTENSIONS = {".zip"}

HEADERS = {
    "User-Agent": "Microscopy-Dataset-Loader/2.0"
}

REQUEST_TIMEOUT = (30, 300)
CHUNK_SIZE = 8 * 1024 * 1024

MAX_DOWNLOAD_ATTEMPTS = 7
INITIAL_RETRY_DELAY = 5

MAX_PRINTED_ARCHIVE_PATHS = 30

RECORD_CACHE = {}
FILE_CACHE = {}
ARCHIVE_INDEX = {}
FIBSEM_TABLES = {}


# ============================================================
# 2. ZENODO CONNECTION
# ============================================================

def get_zenodo_record(record_id):
    """Retrieve Zenodo record metadata."""

    record_id = str(record_id)

    if record_id in RECORD_CACHE:
        return RECORD_CACHE[record_id]

    url = f"https://zenodo.org/api/records/{record_id}"

    response = requests.get(
        url,
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    record = response.json()
    RECORD_CACHE[record_id] = record

    return record


def clean_description(description):
    """Remove basic HTML markup from descriptions."""

    if not description:
        return "Description not available."

    description = re.sub(r"<[^>]+>", " ", description)
    description = html.unescape(description)

    return re.sub(r"\s+", " ", description).strip()


def inspect_dataset_metadata(dataset_name, record_id):
    """Print dataset metadata."""

    record = get_zenodo_record(record_id)
    metadata = record.get("metadata", {})

    print("\n" + "=" * 80)
    print("DATASET:", dataset_name)
    print("=" * 80)

    print("\nTITLE:")
    print(metadata.get("title", "Unknown"))

    print("\nDESCRIPTION:")
    print(clean_description(metadata.get("description")))

    print("\nCREATORS:")

    for creator in metadata.get("creators", []):
        print("-", creator.get("name", "Unknown"))

    print("\nPUBLICATION DATE:")
    print(metadata.get("publication_date", "Unknown"))

    print("\nDOI:")
    print(metadata.get("doi", "Not available"))

    print("\nZENODO LINK:")
    print(f"https://zenodo.org/records/{record_id}")

    return record


# ============================================================
# 3. ZENODO FILE INVENTORY
# ============================================================

def get_dataset_files(record):
    """Return file names, sizes and direct download URLs."""

    record_id = str(record.get("id"))
    file_information = []

    for file_info in record.get("files", []):

        filename = file_info.get("key", "Unknown")
        size_bytes = file_info.get("size", 0)
        links = file_info.get("links", {})

        file_url = (
            links.get("download")
            or links.get("self")
        )

        if not file_url:
            file_url = (
                f"https://zenodo.org/records/{record_id}"
                f"/files/{quote(filename)}?download=1"
            )

        file_information.append({
            "filename": filename,
            "size_bytes": size_bytes,
            "size_MB": round(size_bytes / (1024 ** 2), 2),
            "url": file_url,
        })

    FILE_CACHE[record_id] = file_information

    return file_information


def inspect_file_inventory(file_information):

    print("\nONLINE FILE INVENTORY")
    print("-" * 70)

    print("Number of files:", len(file_information))

    total_bytes = sum(
        item["size_bytes"]
        for item in file_information
    )

    print(
        "Total size:",
        round(total_bytes / (1024 ** 3), 3),
        "GB"
    )

    extension_counts = Counter()

    for item in file_information:

        extension = Path(item["filename"]).suffix.lower()
        extension_counts[extension] += 1

        print(
            f"{item['filename']} | "
            f"{item['size_MB']} MB"
        )

    print("\nFILE FORMAT SUMMARY")

    for extension, count in extension_counts.most_common():
        print(extension or "[no extension]", ":", count)

    return extension_counts


def get_file_url(record, filename):
    """Find a direct download URL for a named Zenodo file."""

    record_id = str(record.get("id"))

    if record_id not in FILE_CACHE:
        get_dataset_files(record)

    for item in FILE_CACHE[record_id]:

        if Path(item["filename"]).name == Path(filename).name:
            return item["url"]

    raise FileNotFoundError(
        f"{filename} not found in Zenodo record {record_id}"
    )


# ============================================================
# 4. DOWNLOAD COMPLETE ZIP ARCHIVES
# ============================================================

def download_archive(archive_information, dataset_key):
    """
    Download a complete ZIP archive to local JupyterHub storage.

    A temporary file is used until the download finishes.
    The ZIP is tested before it is accepted as complete.
    Existing valid archives are reused.
    """

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    filename = Path(
        archive_information["filename"]
    ).name

    archive_path = ARCHIVE_DIR / f"{dataset_key}_{filename}"

    temporary_path = archive_path.with_suffix(
        archive_path.suffix + ".part"
    )

    expected_size = archive_information["size_bytes"]

    # Reuse an existing complete and valid archive.
    if archive_path.is_file():

        valid_size = (
            expected_size == 0
            or archive_path.stat().st_size == expected_size
        )

        if valid_size and zipfile.is_zipfile(archive_path):

            try:
                with zipfile.ZipFile(archive_path) as archive:
                    archive.infolist()

                print("\nUsing existing local archive:", archive_path)
                return archive_path

            except (zipfile.BadZipFile, OSError):
                print("Existing archive has an invalid ZIP structure.")

        print("Existing archive is incomplete or invalid. Re-downloading.")
        archive_path.unlink(missing_ok=True)

    last_error = None

    for attempt in range(1, MAX_DOWNLOAD_ATTEMPTS + 1):

        try:

            print("\n" + "=" * 70)
            print("DOWNLOADING COMPLETE DATASET")
            print("Dataset:", dataset_key)
            print("Archive:", filename)
            print(
                "Expected size:",
                round(expected_size / (1024 ** 3), 3),
                "GB"
            )
            print("Destination:", archive_path)
            print("Attempt:", attempt)
            print("=" * 70)

            downloaded_bytes = 0

            with requests.get(
                archive_information["url"],
                headers=HEADERS,
                stream=True,
                timeout=REQUEST_TIMEOUT,
            ) as response:

                response.raise_for_status()

                with open(temporary_path, "wb") as file:

                    for chunk in response.iter_content(
                        chunk_size=CHUNK_SIZE
                    ):

                        if not chunk:
                            continue

                        file.write(chunk)
                        downloaded_bytes += len(chunk)

                        if downloaded_bytes % (
                            256 * 1024 * 1024
                        ) < CHUNK_SIZE:

                            downloaded_gb = (
                                downloaded_bytes / (1024 ** 3)
                            )

                            print(
                                f"Downloaded: {downloaded_gb:.2f} GB",
                                end="\r",
                                flush=True,
                            )

            print()

            if (
                expected_size > 0
                and downloaded_bytes != expected_size
            ):
                raise IOError(
                    f"Size mismatch: downloaded {downloaded_bytes}, "
                    f"expected {expected_size}"
                )

            if not zipfile.is_zipfile(temporary_path):
                raise zipfile.BadZipFile(
                    "Downloaded file is not a valid ZIP archive."
                )

            print("Verifying ZIP archive structure without reading members...")

            try:
                with zipfile.ZipFile(temporary_path) as archive:
                    archive.infolist()

            except (zipfile.BadZipFile, OSError) as error:
                raise zipfile.BadZipFile(
                    f"Invalid ZIP archive structure: {error}"
                ) from error

            temporary_path.replace(archive_path)

            print("\nDOWNLOAD AND VERIFICATION COMPLETE")
            print("Saved:", archive_path)
            print(
                "Size:",
                round(archive_path.stat().st_size / (1024 ** 3), 3),
                "GB"
            )

            return archive_path

        except Exception as error:

            last_error = error
            temporary_path.unlink(missing_ok=True)

            print("\nDownload failed:", error)

            if attempt < MAX_DOWNLOAD_ATTEMPTS:

                delay = INITIAL_RETRY_DELAY * (
                    2 ** (attempt - 1)
                )

                delay += random.uniform(0, 2)

                print(f"Retrying in {delay:.1f} seconds...")
                time.sleep(delay)

    raise RuntimeError(
        f"Could not download {filename} after "
        f"{MAX_DOWNLOAD_ATTEMPTS} attempts."
    ) from last_error


def get_archive_file(record):
    """Find a ZIP archive in a Zenodo record."""

    files = get_dataset_files(record)

    archives = [
        item for item in files
        if Path(item["filename"]).suffix.lower() in ZIP_EXTENSIONS
    ]

    if not archives:
        raise FileNotFoundError(
            f"No ZIP archive found in record {record.get('id')}"
        )

    if len(archives) > 1:
        print(
            "Multiple ZIP archives found. Using:",
            archives[0]["filename"]
        )

    return archives[0]


# ============================================================
# 5. LOCAL ZIP ACCESS
# ============================================================

def get_archive_members(archive_path):
    """Read the directory listing from a local ZIP."""

    with zipfile.ZipFile(archive_path, "r") as archive:
        return archive.namelist()


def read_local_zip_member(archive_path, member_name):
    """Read one explicitly selected member from a local ZIP."""

    with zipfile.ZipFile(archive_path, "r") as archive:
        return archive.read(member_name)


def read_remote_file(file_url):
    """Read an individual Zenodo file into memory."""

    response = requests.get(
        file_url,
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    return response.content


def download_csv(filename, record_id="24786597"):
    """
    Read an individual CSV from Zenodo.

    During FIB-SEM development, only data.csv is permitted.
    """

    if Path(filename).name.lower() == "key.csv":
        raise PermissionError(
            "FIB-SEM key.csv is prohibited during development."
        )

    record = get_zenodo_record(record_id)
    url = get_file_url(record, filename)

    content = read_remote_file(url)

    return pd.read_csv(io.BytesIO(content))


def load_tiff_from_zip(archive_path, member_name):
    """Load one explicitly selected TIFF from a local ZIP."""

    file_bytes = read_local_zip_member(
        archive_path,
        member_name,
    )

    image = tifffile.imread(io.BytesIO(file_bytes))

    return np.asarray(image)


def load_cached_tiff_from_zip(
    archive_path,
    member_name,
    dataset_key,
):
    """
    Load and cache an allowed original image or model prediction.

    Ground-truth and proofread files are prohibited.
    """

    dataset_key = dataset_key.lower()

    if dataset_key not in DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset_key}")

    normalized_path = str(member_name).replace("\\", "/").lower()

    relative_path = Path(normalized_path)

    forbidden_terms = (
        "groundtruth",
        "ground_truth",
        "proofread",
        "key.csv",
    )

    if (
        relative_path.is_absolute()
        or ".." in relative_path.parts
        or any(term in normalized_path for term in forbidden_terms)
        or relative_path.suffix not in {".tif", ".tiff"}
    ):
        raise ValueError(
            f"Disallowed or unsafe TIFF path: {member_name}"
        )

    cache_path = TIFF_CACHE_DIR / dataset_key / relative_path

    if cache_path.is_file():

        try:
            image = tifffile.imread(cache_path)
            print("  Using cached TIFF:", cache_path)
            return np.asarray(image)

        except Exception:
            print("  Invalid cache file. Recreating:", cache_path)
            cache_path.unlink(missing_ok=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    print("  Reading local ZIP member:", member_name)

    file_bytes = read_local_zip_member(
        archive_path,
        member_name,
    )

    image = np.asarray(
        tifffile.imread(io.BytesIO(file_bytes))
    )

    temporary_path = cache_path.with_suffix(
        cache_path.suffix + ".part"
    )

    try:

        with open(temporary_path, "wb") as file:
            file.write(file_bytes)

        temporary_path.replace(cache_path)

    finally:
        temporary_path.unlink(missing_ok=True)

    return image


# ============================================================
# 6. INSPECT ZIP ARCHIVE CONTENTS
# ============================================================

def inspect_archive_contents(dataset_key, archive_path):

    print("\nLOCAL ZIP ARCHIVE INSPECTION")
    print("-" * 70)

    members = get_archive_members(archive_path)

    files = [
        name for name in members
        if not name.endswith("/")
    ]

    directories = [
        name for name in members
        if name.endswith("/")
    ]

    extension_counts = Counter(
        Path(name).suffix.lower()
        for name in files
    )

    print("Total ZIP entries:", len(members))
    print("Files:", len(files))
    print("Directories:", len(directories))

    print("\nFILE FORMAT SUMMARY")

    for extension, count in extension_counts.most_common():
        print(extension or "[no extension]", ":", count)

    print("\nFIRST ARCHIVE PATHS")

    for name in members[:MAX_PRINTED_ARCHIVE_PATHS]:
        print(name)

    if len(members) > MAX_PRINTED_ARCHIVE_PATHS:
        print(
            f"... {len(members) - MAX_PRINTED_ARCHIVE_PATHS} "
            "additional entries"
        )

    tiff_files = [
        name for name in files
        if Path(name).suffix.lower() in {".tif", ".tiff"}
    ]

    print("\nTIFF FILE COUNT:", len(tiff_files))

    return {
        "members": members,
        "files": files,
        "directories": directories,
        "extension_counts": dict(extension_counts),
        "tiff_files": tiff_files,
    }


# ============================================================
# 7. BUILD CRYO-ET SAMPLE INDEX
# ============================================================

def build_cryoet_index(files):

    index = defaultdict(
        lambda: {
            "image": None,
            "predictions": [],
            "ground_truth": None,
        }
    )

    for filename in files:

        lower = filename.lower()

        image_match = re.search(
            r"(CryoET\d+)\.tiff?$",
            filename,
            re.IGNORECASE,
        )

        if "/image/" in lower and image_match:

            sample_id = image_match.group(1).upper()
            index[sample_id]["image"] = filename
            continue

        prediction_match = re.search(
            r"(CryoET\d+)_pred_.*\.tiff?$",
            filename,
            re.IGNORECASE,
        )

        if "/segmentations/" in lower and prediction_match:

            sample_id = prediction_match.group(1).upper()
            index[sample_id]["predictions"].append(filename)
            continue

        # Store only the reference path as metadata.
        # Never open or extract this file during development.
        ground_truth_match = re.search(
            r"(CryoET\d+)_gt\.tiff?$",
            filename,
            re.IGNORECASE,
        )

        if "/sample_groundtruth/" in lower and ground_truth_match:

            sample_id = ground_truth_match.group(1).upper()
            index[sample_id]["ground_truth"] = filename

    return dict(index)


# ============================================================
# 8. BUILD PLACENTA SAMPLE INDEX
# ============================================================

def build_placenta_index(files):

    index = defaultdict(
        lambda: {
            "image": None,
            "predictions": [],
            "ground_truth": None,
        }
    )

    for filename in files:

        lower = filename.lower()

        image_match = re.search(
            r"(WL\d+)\.tiff?$",
            filename,
            re.IGNORECASE,
        )

        if "/image/" in lower and image_match:

            sample_id = image_match.group(1).upper()
            index[sample_id]["image"] = filename
            continue

        prediction_match = re.search(
            r"(WL\d+)_pred_.*\.tiff?$",
            filename,
            re.IGNORECASE,
        )

        if "/segmentations/" in lower and prediction_match:

            sample_id = prediction_match.group(1).upper()
            index[sample_id]["predictions"].append(filename)
            continue

        ground_truth_match = re.search(
            r"(WL\d+)_gt\.tiff?$",
            filename,
            re.IGNORECASE,
        )

        if "/sample_groundtruth/" in lower and ground_truth_match:

            sample_id = ground_truth_match.group(1).upper()
            index[sample_id]["ground_truth"] = filename

    return dict(index)


# ============================================================
# 9. BUILD SAFE FIB-SEM SAMPLE INDEX
# ============================================================


def build_fibsem_index(archive_path, record=None):
    """
    Build a FIB-SEM development index using only image metadata.

    Reads only image_id and image from the separate data.csv.
    Never reads key.csv, labels.csv, or label-slot columns.
    Never loads FIB-SEM segmentation masks.
    """

    print("\nBUILDING SAFE FIB-SEM IMAGE INDEX")

    # Reuse the record already retrieved by run_data_explorer.
    if record is None:
        record = get_zenodo_record("24786597")

    # data.csv is a separate Zenodo file, not inside data.zip.
    csv_url = get_file_url(record, "data.csv")
    csv_bytes = read_remote_file(csv_url)

    # Read ONLY the two permitted columns.
    data = pd.read_csv(
        io.BytesIO(csv_bytes),
        usecols=["image_id", "image"],
    )

    index = {}

    for _, row in data.iterrows():

        sample_id = str(row["image_id"])

        image_path = str(row["image"])

        if not image_path.lower().endswith((".tif", ".tiff")):
            raise ValueError(
                f"Unexpected FIB-SEM image path: {image_path}"
            )

        index[sample_id] = {
            "image": image_path,
            "predictions": [],
        }

    # Store only the permitted metadata columns.
    FIBSEM_TABLES["data"] = data[["image_id", "image"]].copy()

    print("FIB-SEM original images indexed:", len(index))
    print("FIB-SEM key.csv was not accessed.")
    print("FIB-SEM labels.csv was not accessed.")
    print("FIB-SEM mask slots were not indexed.")

    return index


# ============================================================
# 10. BUILD DATASET INDEX
# ============================================================

def build_dataset_index(
    dataset_key,
    record,
    archive_path,
):

    archive_information = inspect_archive_contents(
        dataset_key,
        archive_path,
    )

    files = archive_information["files"]

    if dataset_key == "cryoet":

        index = build_cryoet_index(files)

    elif dataset_key == "placenta":

        index = build_placenta_index(files)

    elif dataset_key == "fibsem":

        index = build_fibsem_index(archive_path, record)

    else:
        raise ValueError(f"Unknown dataset: {dataset_key}")

    ARCHIVE_INDEX[dataset_key] = {
        "archive_path": archive_path,
        "archive_information": archive_information,
        "samples": index,
    }

    return index


# ============================================================
# 11. PRINT SAMPLE INDEX SUMMARY
# ============================================================

def print_sample_summary(dataset_key, index):

    print("\nSAMPLE INDEX SUMMARY")
    print("-" * 70)

    print("Samples found:", len(index))

    samples_with_images = sum(
        bool(sample.get("image"))
        for sample in index.values()
    )

    print("Samples with original images:", samples_with_images)

    if dataset_key in {"cryoet", "placenta"}:

        prediction_counts = [
            len(sample["predictions"])
            for sample in index.values()
        ]

        ground_truth_count = sum(
            sample["ground_truth"] is not None
            for sample in index.values()
        )

        print("Total predictions:", sum(prediction_counts))
        print("Reference paths listed:", ground_truth_count)

        print("\nPredictions per sample:")
        print(dict(sorted(Counter(prediction_counts).items())))

    elif dataset_key == "fibsem":

        print("FIB-SEM original images:", len(index))
        print("Prediction masks: not accessed")
        print("key.csv: not accessed")

    print("\nFIRST TEN SAMPLE IDS:")

    for sample_id in sorted(index)[:10]:
        print(sample_id)


# ============================================================
# 12. LOAD A COMPLETE SAMPLE
# ============================================================

def load_sample(dataset, sample_id, include_ground_truth=False):
    """
    Load one original image and permitted predictions.

    Ground truth is deliberately disabled in this development loader.
    """

    dataset = dataset.lower()

    if include_ground_truth:
        raise PermissionError(
            "Ground truth loading is disabled in the development loader. "
            "Use a separate final-evaluation procedure after development."
        )

    if dataset not in ARCHIVE_INDEX:
        raise RuntimeError(
            "Dataset index not built. Run run_data_explorer() first."
        )

    dataset_information = ARCHIVE_INDEX[dataset]
    index = dataset_information["samples"]

    if sample_id not in index:

        normalized_id = sample_id.upper()

        matching_ids = [
            item for item in index
            if item.upper() == normalized_id
        ]

        if not matching_ids:
            raise KeyError(
                f"Sample {sample_id} not found in {dataset}"
            )

        sample_id = matching_ids[0]

    sample = index[sample_id]
    archive_path = dataset_information["archive_path"]

    print("\nLOADING SAMPLE:", sample_id)
    print("-" * 60)

    image = load_cached_tiff_from_zip(
        archive_path,
        sample["image"],
        dataset,
    )

    predictions = {}

    if dataset in {"cryoet", "placenta"}:

        for prediction_path in sorted(sample["predictions"]):

            prediction_name = Path(prediction_path).stem

            predictions[prediction_name] = (
                load_cached_tiff_from_zip(
                    archive_path,
                    prediction_path,
                    dataset,
                )
            )

    elif dataset == "fibsem":

        # Original image only. No FIB-SEM masks are loaded.
        predictions = {}

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    metadata = {
        "image_path": sample["image"],
        "prediction_paths": sample.get("predictions", []),
    }

    if dataset in {"cryoet", "placenta"}:
        metadata["ground_truth_path"] = sample.get("ground_truth")

    print("Image shape:", image.shape)
    print("Image dtype:", image.dtype)

    print("\nPREDICTIONS:")

    if predictions:

        for name, prediction in predictions.items():

            print(
                name,
                "| shape:", prediction.shape,
                "| dtype:", prediction.dtype,
            )

    else:
        print("No prediction masks loaded for this dataset.")

    print("\nGround truth: Not loaded")

    return {
        "dataset": dataset,
        "sample_id": sample_id,
        "image": image,
        "predictions": predictions,
        "ground_truth": None,
        "metadata": metadata,
    }


# ============================================================
# 13. ITERATE OVER ALL SAMPLES
# ============================================================

def iter_samples(dataset):

    dataset = dataset.lower()

    if dataset not in ARCHIVE_INDEX:
        raise RuntimeError(
            "Dataset index not built. Run run_data_explorer() first."
        )

    sample_ids = sorted(
        ARCHIVE_INDEX[dataset]["samples"]
    )

    for sample_id in sample_ids:
        yield load_sample(dataset, sample_id)


# ============================================================
# 14. VALIDATE SAMPLE INDEX
# ============================================================

def validate_sample_index(dataset_key, index):

    print("\nDATASET INDEX VALIDATION")
    print("-" * 70)

    missing_images = []
    missing_predictions = []

    for sample_id, sample in index.items():

        if not sample.get("image"):
            missing_images.append(sample_id)

        if (
            dataset_key in {"cryoet", "placenta"}
            and not sample["predictions"]
        ):
            missing_predictions.append(sample_id)

    print("Samples:", len(index))
    print("Missing original images:", len(missing_images))
    print("Samples without predictions:", len(missing_predictions))

    if dataset_key in {"cryoet", "placenta"}:

        print(
            "Reference paths listed:",
            sum(
                sample["ground_truth"] is not None
                for sample in index.values()
            )
        )

    if missing_images:
        print("Missing image IDs:", missing_images)

    if missing_predictions:
        print("Missing prediction IDs:", missing_predictions)

    return {
        "sample_count": len(index),
        "missing_images": missing_images,
        "missing_predictions": missing_predictions,
    }


# ============================================================
# 15. SAVE DATASET MANIFEST
# ============================================================

def save_dataset_manifest(dataset_key, index):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{dataset_key}_manifest.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(index, file, indent=4, default=str)

    print("\nDataset manifest saved:", output_path)


# ============================================================
# 16. INSPECT ARRAY
# ============================================================

def inspect_array(array, name):

    if array is None:
        print(name, ": unavailable")
        return

    array = np.asarray(array)

    print("\n", name)
    print("Shape:", array.shape)
    print("Dimensions:", array.ndim)
    print("Data type:", array.dtype)

    if array.size == 0:
        print("Empty array")
        return

    print("Minimum:", np.min(array))
    print("Maximum:", np.max(array))
    print("Mean:", float(np.mean(array)))
    print("Standard deviation:", float(np.std(array)))

    unique_values = np.unique(array)

    if len(unique_values) <= 20:
        print("Unique values:", unique_values)
    else:
        print("Number of unique values:", len(unique_values))


# ============================================================
# 17. INSPECT LOADED SAMPLE
# ============================================================

def inspect_loaded_sample(sample):

    print("\n" + "=" * 70)
    print("DETAILED SAMPLE INSPECTION")
    print("=" * 70)

    print("Dataset:", sample["dataset"])
    print("Sample ID:", sample["sample_id"])

    inspect_array(sample["image"], "ORIGINAL IMAGE")

    for name, prediction in sample["predictions"].items():
        inspect_array(prediction, f"PREDICTION: {name}")

    print("\nGround truth: Not loaded")

    image_shape = sample["image"].shape

    print("\nDIMENSION COMPATIBILITY")

    for name, prediction in sample["predictions"].items():

        print(
            name,
            ":",
            "MATCH" if prediction.shape == image_shape else "MISMATCH",
        )


# ============================================================
# 18. OPTIONAL VISUALIZATION
# ============================================================

def visualize_sample(sample):

    import matplotlib.pyplot as plt

    image = sample["image"]

    if image.ndim == 3:
        image_to_show = image[image.shape[0] // 2]

    elif image.ndim == 2:
        image_to_show = image

    else:
        print("Visualization not supported for this shape.")
        return

    prediction_items = list(sample["predictions"].items())

    number_of_panels = 1 + len(prediction_items)

    fig, axes = plt.subplots(
        1,
        number_of_panels,
        figsize=(5 * number_of_panels, 5),
    )

    axes = np.atleast_1d(axes)

    axes[0].imshow(image_to_show, cmap="gray")
    axes[0].set_title("Original image")

    for panel, (name, prediction) in enumerate(
        prediction_items,
        start=1,
    ):

        if prediction.ndim == 3:
            prediction_to_show = prediction[
                prediction.shape[0] // 2
            ]
        else:
            prediction_to_show = prediction

        axes[panel].imshow(
            prediction_to_show,
            cmap="viridis",
        )

        axes[panel].set_title(name)

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()
    plt.close()


# ============================================================
# 19. RUN COMPLETE DATASET EXPLORATION
# ============================================================

def run_data_explorer():

    print("\n" + "=" * 80)
    print("MICROSCOPY DATASET EXPLORER AND LOCAL ARCHIVE LOADER")
    print("=" * 80)

    BASE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    reports = []

    for dataset_key, configuration in DATASETS.items():

        dataset_name = configuration["name"]
        record_id = configuration["record_id"]

        print("\n\n" + "#" * 80)
        print("PROCESSING:", dataset_name)
        print("#" * 80)

        try:

            # 1. Retrieve Zenodo metadata.
            record = inspect_dataset_metadata(
                dataset_name,
                record_id,
            )

            # 2. Inspect Zenodo file inventory.
            file_information = get_dataset_files(record)

            extension_counts = inspect_file_inventory(
                file_information
            )

            # 3. Identify the ZIP archive.
            archive = get_archive_file(record)

            print("\nSELECTED ZIP ARCHIVE:")
            print(archive["filename"])

            # 4. Download the complete archive to JupyterHub.
            archive_path = download_archive(
                archive,
                dataset_key,
            )

            # 5. Inspect local ZIP and build the permitted index.
            index = build_dataset_index(
                dataset_key,
                record,
                archive_path,
            )

            # 6. Print summary and validate.
            print_sample_summary(dataset_key, index)

            validation = validate_sample_index(
                dataset_key,
                index,
            )

            # 7. Save manifest.
            save_dataset_manifest(
                dataset_key,
                index,
            )

            reports.append({
                "dataset": dataset_name,
                "record_id": record_id,
                "archive": archive["filename"],
                "local_archive": str(archive_path),
                "archive_size_GB": round(
                    archive["size_bytes"] / (1024 ** 3),
                    3,
                ),
                "number_of_samples": len(index),
                "number_of_archive_files": len(
                    ARCHIVE_INDEX[dataset_key][
                        "archive_information"
                    ]["files"]
                ),
                "file_format_counts": dict(extension_counts),
                "validation": validation,
            })

        except Exception as error:

            print("\nERROR PROCESSING:", dataset_name)
            print(type(error).__name__, ":", error)

            reports.append({
                "dataset": dataset_name,
                "record_id": record_id,
                "error": str(error),
            })

    # Save overall report.
    report_path = OUTPUT_DIR / "dataset_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            reports,
            file,
            indent=4,
            default=str,
        )

    print("\n" + "=" * 80)
    print("DATASET EXPLORATION FINISHED")
    print("=" * 80)

    print("\nSUMMARY")

    for report in reports:

        print("\nDataset:", report["dataset"])

        if "error" in report:
            print("ERROR:", report["error"])
        else:
            print("Samples:", report["number_of_samples"])
            print("Local archive:", report["local_archive"])

    print("\nOverall report saved:", report_path)

    print("\nComplete ZIP archives are stored locally.")
    print("TIFF files are read from local ZIP archives.")
    print("Ground-truth TIFF files were not opened.")
    print("FIB-SEM key.csv was not accessed.")
    print("FIB-SEM prediction masks were not loaded.")

    print("\nAvailable dataset indexes:")

    for dataset_key in ARCHIVE_INDEX:
        print("-", dataset_key)

    print("\nExample loading commands:")
    print('sample = load_sample("cryoet", "CryoET008")')
    print('sample = load_sample("placenta", "WL011")')
    print('sample = load_sample("fibsem", "img_0001")')

    return reports


# ============================================================
# 20. MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_data_explorer()
