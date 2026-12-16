# Repository Reference

This document describes the repository's modules, public functions, constants, data flow, and generated outputs.

## Quick start

Run the complete exploration pipeline from the repository root:

```bash
uv run python main.py
```

Network access is required because the pipeline reads metadata, CSV files, images, and remote ZIP entries from Zenodo. It does not download the two large Cryo-ET and synchrotron archives in full.

The pipeline expects these Python packages:

- `requests`
- `pandas`
- `numpy`
- `matplotlib`
- `Pillow`
- `tifffile`
- `remotezip`

## Execution flow

`main.py` is the entry point:

1. `run_data_explorer()` inspects the three configured Zenodo records.
2. `inspect_fibsem_sample("img_0001")` loads and compares one FIB-SEM image and its four labels.
3. `create_dataset_split()` downloads FIB-SEM metadata and creates the train/validation split.
4. Reports and plots are written under `Microscopy_Dataset_Inspection/` and `results/`.

## `main.py`

### `main()`

Entry-point orchestration function for the repository.

**Behavior:**

- Prints pipeline headings.
- Runs remote dataset exploration through `run_data_explorer()`.
- Loads FIB-SEM sample `img_0001` through `inspect_fibsem_sample()`.
- Creates the FIB-SEM split through `create_dataset_split()`.
- Prints a completion message.

**Parameters:** None.

**Returns:** `None`.

The file invokes `main()` only when executed directly:

```python
if __name__ == "__main__":
    main()
```

## `src/data_loader.py`

Remote Zenodo dataset inspection module. It records metadata and previews in memory while keeping complete archives on the server.

### Constants

| Name | Value/type | Purpose |
|---|---|---|
| `BASE_DIR` | `Path("Microscopy_Dataset_Inspection")` | Root directory for inspection reports and preview images. |
| `DATASETS` | `dict[str, str]` | Dataset names mapped to Zenodo record IDs. |
| `IMAGE_EXTENSIONS` | `set[str]` | Supported preview image extensions: PNG, JPG/JPEG, TIFF, and BMP. |
| `CSV_EXTENSIONS` | `set[str]` | Supported remote tabular format, currently `.csv`. |
| `MAX_PREVIEW_IMAGES` | `5` | Maximum number of preview images loaded per dataset. |
| `MAX_REMOTE_FILE_SIZE_MB` | `100` | Maximum in-memory size for a remote file. |
| `HEADERS` | `dict[str, str]` | HTTP user-agent header used by Zenodo requests. |
| `REQUEST_TIMEOUT` | `60` | HTTP request timeout in seconds. |

### `get_zenodo_record(record_id)`

Fetches and parses a Zenodo record.

- **`record_id`** (`str`/`int`): Zenodo record identifier.
- **Returns:** Parsed JSON as a `dict`.
- **Raises:** HTTP/request errors propagated by `response.raise_for_status()`.

### `get_dataset_files(record)`

Converts a Zenodo record's `files` array into a normalized file inventory.

- **`record`** (`dict`): A Zenodo record JSON object.
- **Returns:** `list[dict]`, with `filename`, `size_bytes`, `size_MB`, and `url` for each file.
- **Behavior:** Uses the record file's `links.self` URL when available; otherwise constructs a Zenodo records URL and percent-encodes the filename.

### `inspect_dataset_metadata(dataset_name, record_id)`

Prints metadata for one dataset and fetches its full record.

- **`dataset_name`** (`str`): Display name.
- **`record_id`** (`str`/`int`): Zenodo record ID.
- **Returns:** The Zenodo record `dict`.
- **Printed fields:** Title, description, creators, publication date, DOI, and Zenodo link.

### `inspect_file_inventory(file_information)`

Displays file names, sizes, URLs, total size, and format counts.

- **`file_information`** (`list[dict]`): Output of `get_dataset_files()`.
- **Returns:** `collections.Counter` of file extensions.

### `read_remote_file(file_url, filename, file_size)`

Downloads a remote file into memory when it is within the configured size limit.

- **`file_url`** (`str`): Download URL.
- **`filename`** (`str`): Filename used for logging.
- **`file_size`** (`int`): Size in bytes.
- **Returns:** Raw `bytes`, or `None` for oversized, inaccessible, or failed files.
- **Behavior:** Files larger than `MAX_REMOTE_FILE_SIZE_MB` are skipped.

### `load_remote_image(file_url, filename, file_size)`

Loads one supported online image into a NumPy array.

- **`file_url`** (`str`): Download URL.
- **`filename`** (`str`): Filename; determines the image decoder.
- **`file_size`** (`int`): Size in bytes.
- **Returns:** A NumPy array, or `None` for unsupported/oversized/failed files.
- **Behavior:** TIFF/TIF files use `tifffile`; PNG/JPEG/BMP files use Pillow.

### `inspect_image(image, filename)`

Checks and summarizes a numeric 2D or 3D image.

- **`image`** (`numpy.ndarray | None`): Image array.
- **`filename`** (`str`): Filename used in output.
- **Returns:** A stats `dict` or `None`.
- **Dictionary fields:** `filename`, `shape`, `dtype`, `minimum`, `maximum`, `mean`, and `std`.
- **Filtering:** Skips empty arrays, non-numeric arrays, and arrays without finite values.

### `inspect_remote_csv(file_information)`

Reads small remote CSV files into memory and produces metadata reports.

- **`file_information`** (`list[dict]`): Normalized Zenodo file inventory.
- **Returns:** `list[dict]` containing filename, row count, columns, and missing-value counts.
- **Behavior:** Prints previews, missing values, and unique counts for key/label-like CSV names.

### `classify_image_files(image_files)`

Heuristically classifies files as microscopy images or possible segmentation masks.

- **`image_files`** (`list[dict]`): Inventory entries having supported image extensions.
- **Returns:** `list[dict]` with `filename`, `category`, and `url`.
- **Mask indicators:** Filename terms such as `mask`, `label`, `seg`, `prediction`, `pred`, `ground truth`, or `gt`.

### `show_remote_images(image_files, dataset_name)`

Loads previews, renders them, and saves a dataset preview PNG.

- **`image_files`** (`list[dict]`): Candidate image inventory entries.
- **`dataset_name`** (`str`): Title and output filename prefix.
- **Returns:** `None`.
- **Output:** `Microscopy_Dataset_Inspection/inspection_results/<dataset_name>_preview.png`.
- **Rendering:** RGB/RGBA arrays are shown directly, 2D arrays use grayscale, and 3D volumes show the center slice.

### `inspect_dataset(dataset_name, record_id)`

Runs all inspection stages for one Zenodo dataset.

- **`dataset_name`** (`str`): Dataset display name.
- **`record_id`** (`str`/`int`): Zenodo record ID.
- **Returns:** A report `dict` with dataset identity, file counts, size, inventory, format counts, image statistics, CSV reports, and image/mask classification.
- **Behavior:** Fetches metadata, inventories files, inspects up to five image previews, inspects CSV metadata, classifies image-like files, and saves the preview.

### `save_reports(reports)`

Writes aggregate JSON and per-dataset image-statistics CSV reports.

- **`reports`** (`list[dict]`): Reports returned by `inspect_dataset()`.
- **Returns:** `None`.
- **Outputs:**
  - `Microscopy_Dataset_Inspection/inspection_results/dataset_report.json`
  - `Microscopy_Dataset_Inspection/inspection_results/<dataset_name>_image_statistics.csv`

### `run_data_explorer()`

Runs the remote explorer for every entry in `DATASETS` and saves aggregate reports.

- **Parameters:** None.
- **Returns:** `None`.
- **Behavior:** Continues independently if a dataset raises an exception. Creates `BASE_DIR` before processing. Does not perform a complete download of ZIP archives.

## `src/fibsem_loader.py`

Loads one FIB-SEM sample by reading small CSV metadata and only selected TIFF entries from a remote ZIP.

### Constants

| Name | Purpose |
|---|---|
| `RECORD_ID` | Zenodo record `24786597` for the FIB-SEM Lamella Milling dataset. |
| `BASE_URL` | Zenodo API file endpoint for that record. |
| `ZIP_URL` | Remote URL for `data.zip/content`. |
| `RESULTS_DIR` | `Path("results")`, for generated comparison plots. |

### `download_csv(filename)`

Downloads a CSV from the FIB-SEM record and reads it directly from memory.

- **`filename`** (`str`): CSV filename, such as `data.csv` or `key.csv`.
- **Returns:** A pandas `DataFrame`.
- **Behavior:** Uses a 60-second HTTP timeout and `BytesIO` so no CSV is explicitly saved to disk.

### `load_tiff_from_zip(zip_file, filename)`

Reads and decodes one TIFF member from an open remote ZIP object.

- **`zip_file`**: An open `remotezip.RemoteZip` instance.
- **`filename`** (`str`): ZIP member path.
- **Returns:** A NumPy array decoded by `tifffile.imread()`.

### `inspect_fibsem_sample(image_id="img_0001")`

Loads and compares an original FIB-SEM image with model predictions and the proofread mask.

- **`image_id`** (`str`): Row ID in `data.csv` and `key.csv`; default is `img_0001`.
- **Returns:** A `dict` containing:
  - `image_id`: Selected image ID.
  - `image`: Original microscopy NumPy array.
  - `masks`: Dictionary of four arrays keyed by slots `A`–`D`.
  - `slot_mapping`: Slot-to-model-name mapping from `key.csv`.
  - `proofread_slot`: Slot containing the proofread reference.
- **Raises:** `ValueError` if the image is absent or the key does not contain exactly one proofread slot.
- **Output:** `results/<image_id>_comparison.png`, plus console shape, dtype, unique-value, and foreground-pixel information.

**Internal process:**

1. Download `data.csv` and `key.csv`.
2. Match the requested `image_id` in both tables.
3. Identify the slot mapped to `proofread`.
4. Open `data.zip` remotely through `RemoteZip`.
5. Read the original image and labels `A`–`D`.
6. Render original, model predictions, and proofread reference side-by-side.

## `src/split_data.py`

Creates the development split for the FIB-SEM image metadata.

### Constants

| Name | Purpose |
|---|---|
| `RECORD_ID` | Zenodo record `24786597`. |
| `BASE_URL` | Zenodo API file endpoint for that record. |

### `load_csv(filename)`

Downloads a FIB-SEM CSV and parses it as a pandas `DataFrame`.

- **`filename`** (`str`): Remote filename.
- **Returns:** A pandas `DataFrame`.
- **Raises:** HTTP/request errors propagated by `response.raise_for_status()`.

### `create_dataset_split()`

Creates and validates the fixed FIB-SEM development split.

- **Parameters:** None.
- **Returns:** The merged pandas `DataFrame` containing `batch`, `split`, and `proofread_slot` columns.
- **Training batches:** `batch_01` through `batch_05`.
- **Validation batches:** `batch_06` and `batch_07`.
- **Output:** `results/dataset_split.csv`.
- **Validation checks:**
  - Exactly one proofread slot per image.
  - No unknown split assignments.
  - No duplicate image IDs.
  - Exactly 169 merged rows.

**Added columns:**

- `batch`: Extracted from the image path using `batch_\d+`.
- `split`: `train`, `validation`, or `unknown`.
- `proofread_slot`: One of `A`, `B`, `C`, or `D`.

The function also prints split counts, batch counts, and proofread-slot distribution.

## Placeholder modules

- `src/model.py`: Currently empty. Reserved for model definitions or training code.
- `src/evaluation.py`: Currently empty. Reserved for evaluation metrics and report generation.
- `src/quality_features.py`: Currently empty. Reserved for image-quality feature extraction.
- `src/__init__.py`: Package marker for the `src` namespace; currently empty.

## Directory map

| Path | Purpose |
|---|---|
| `main.py` | Pipeline entry point. |
| `src/data_loader.py` | Remote Zenodo inventory and dataset inspection. |
| `src/fibsem_loader.py` | FIB-SEM image and mask loading. |
| `src/split_data.py` | FIB-SEM train/validation split creation. |
| `src/model.py` | Reserved model implementation. |
| `src/evaluation.py` | Reserved evaluation implementation. |
| `src/quality_features.py` | Reserved feature implementation. |
| `Microscopy_Dataset_Inspection/inspection_results/` | JSON, CSV, and PNG inspection outputs. |
| `results/` | FIB-SEM comparison and dataset-split outputs. |
| `data/README.md` | Dataset-data placeholder/documentation location. |

## Generated artifacts

The repository already contains inspection artifacts in `Microscopy_Dataset_Inspection/inspection_results/`:

- `dataset_report.json`: Aggregate normalized report for all configured datasets.
- `<dataset_name>_image_statistics.csv`: Numeric image summary for datasets with readable previews.
- `<dataset_name>_preview.png`: Dataset preview image created when remote previews load successfully.

Runtime FIB-SEM artifacts are written to `results/`:

- `<image_id>_comparison.png`: Side-by-side segmentation comparison.
- `dataset_split.csv`: Image IDs, batch assignments, split assignments, and proofread slots.
