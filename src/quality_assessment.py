
import gc
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F

from scipy import ndimage as ndi
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_ROOT = PROJECT_ROOT / "results" / "unsupervised_model"
PREPROCESSED_ROOT = PROJECT_ROOT / "preprocessed_data"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "quality_assessment"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GPU_CHUNK_DEPTH = 16
EPSILON = 1e-8

GLOBAL_WEIGHT = 0.50
SPATIAL_WEIGHT = 0.50

DATASETS = {
    "cryoet": {
        "image_dir": PREPROCESSED_ROOT / "cryoet" / "normalized_images",
        "prediction_dir": PREPROCESSED_ROOT / "cryoet" / "predictions",
        "assessment_csv": RESULTS_ROOT / "cryoet" / "unsupervised_assessment.csv",
        "configuration_json": RESULTS_ROOT / "cryoet" / "selected_configuration.json",
        "hyperparameter_csv": RESULTS_ROOT / "cryoet" / "hyperparameter_experiments.csv",
        "model_file": RESULTS_ROOT / "cryoet" / "isolation_forest.joblib",
        "grid_shape": (4, 8, 8),
    },
    "placenta": {
        "image_dir": PREPROCESSED_ROOT / "placenta" / "normalized_images",
        "prediction_dir": PREPROCESSED_ROOT / "placenta" / "predictions",
        "assessment_csv": RESULTS_ROOT / "placenta" / "unsupervised_assessment.csv",
        "configuration_json": RESULTS_ROOT / "placenta" / "selected_configuration.json",
        "hyperparameter_csv": RESULTS_ROOT / "placenta" / "hyperparameter_experiments.csv",
        "model_file": RESULTS_ROOT / "placenta" / "isolation_forest.joblib",
        "grid_shape": (8, 8, 8),
    },
}

SPATIAL_WEIGHTS = {
    "prediction_disagreement": 0.20,
    "boundary_gradient": 0.20,
    "foreground_occupancy_anomaly": 0.20,
    "component_density_anomaly": 0.20,
    "boundary_irregularity_anomaly": 0.20,
}

RANKING_METRIC_COLUMNS = {
    "Spearman correlation": "mean_pairwise_spearman",
    "Kendall's Tau": "mean_pairwise_kendall_tau",
    "Top-3 Jaccard": "mean_pairwise_top3_jaccard",
    "NDCG@3": "mean_pairwise_ndcg_at_3",
    "Normalized rank displacement": (
        "mean_pairwise_normalized_rank_displacement"
    ),
}

SPATIAL_METRIC_COLUMNS = {
    "Prediction disagreement": "prediction_disagreement",
    "Boundary-gradient support": "boundary_gradient_support",
    "Foreground occupancy": "foreground_occupancy",
    "Component density": "component_density",
    "Boundary irregularity": "boundary_irregularity",
}


def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def print_device_info():
    print_section("COMPUTE DEVICE")

    print(f"PyTorch version: {torch.__version__}")
    print(f"Selected device: {DEVICE}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"GPU memory: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )
    else:
        print("CUDA is unavailable. CPU fallback will be used.")


def load_model_configuration(dataset, config):
    """
    Load the selected configuration and trained Isolation Forest.

    Important: selected_config is read explicitly from the JSON.
    baseline_config is not used for model verification.
    """
    json_path = config["configuration_json"]
    model_path = config["model_file"]

    if not json_path.exists():
        raise FileNotFoundError(
            f"Selected configuration not found: {json_path}"
        )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved Isolation Forest model not found: {model_path}"
        )

    with open(json_path, "r") as file:
        selection_report = json.load(file)

    selected_config = selection_report.get("selected_config")

    if not isinstance(selected_config, dict):
        raise ValueError(
            f"The JSON file does not contain a valid selected_config: "
            f"{json_path}"
        )

    if selection_report.get("ground_truth_used") is True:
        raise ValueError(
            f"The configuration report for {dataset} indicates "
            "ground-truth information was used."
        )

    if selection_report.get("reference_masks_loaded") is True:
        raise ValueError(
            f"The configuration report for {dataset} indicates "
            "reference masks were loaded."
        )

    if selection_report.get("quality_labels_used") is True:
        raise ValueError(
            f"The configuration report for {dataset} indicates "
            "quality labels were used."
        )

    artifact = joblib.load(model_path)

    if isinstance(artifact, dict):
        model = artifact.get("model")
        saved_model_config = artifact.get("model_config", {})
        score_weights = artifact.get("score_weights", {})
        feature_columns = artifact.get("feature_columns", [])
        ground_truth_used = artifact.get("ground_truth_used", None)
        saved_dataset = artifact.get("dataset", None)
    else:
        model = artifact
        saved_model_config = {}
        score_weights = {}
        feature_columns = []
        ground_truth_used = None
        saved_dataset = None

    if model is None or not hasattr(model, "get_params"):
        raise TypeError(
            f"Saved artifact for {dataset} does not contain a valid "
            "Isolation Forest under the 'model' key."
        )

    if ground_truth_used is True:
        raise ValueError(
            f"The saved model artifact for {dataset} indicates that "
            "ground-truth information was used."
        )

    if saved_dataset is not None:
        if str(saved_dataset).lower() != dataset.lower():
            raise ValueError(
                f"Dataset mismatch in saved model artifact: "
                f"expected {dataset}, found {saved_dataset}"
            )

    trained_parameters = model.get_params(deep=False)

    parameter_names = [
        "n_estimators",
        "max_samples",
        "max_features",
        "bootstrap",
        "random_state",
        "contamination",
        "n_jobs",
        "verbose",
        "warm_start",
    ]

    verification = {}

    for name in parameter_names:
        if name not in selected_config:
            continue

        selected_value = selected_config[name]
        trained_value = trained_parameters.get(name)

        matches = selected_value == trained_value

        verification[name] = {
            "selected_configuration": selected_value,
            "saved_model": trained_value,
            "matches": bool(matches),
        }

        if not matches:
            raise ValueError(
                f"Model configuration mismatch for {dataset}: "
                f"{name}: JSON={selected_value}, "
                f"saved model={trained_value}"
            )

    if isinstance(saved_model_config, dict) and saved_model_config:
        for name in parameter_names:
            if name not in saved_model_config:
                continue

            saved_value = saved_model_config[name]
            trained_value = trained_parameters.get(name)

            if saved_value != trained_value:
                raise ValueError(
                    f"Saved model_config mismatch for {dataset}: "
                    f"{name}: artifact={saved_value}, "
                    f"estimator={trained_value}"
                )

    print(f"\n{dataset.upper()} selected model configuration:")

    for name, result in verification.items():
        print(f"  {name}: {result['saved_model']}")

    print("Saved model and selected configuration match.")
    print(f"Saved model ground_truth_used flag: {ground_truth_used}")
    print(f"Saved feature columns: {len(feature_columns)}")
    print(f"Saved score weights: {score_weights}")

    return {
        "selected_configuration": selected_config,
        "verification": verification,
        "model": model,
        "score_weights": score_weights,
        "feature_columns": feature_columns,
        "ground_truth_used": ground_truth_used,
    }


def load_selected_ranking_metrics(dataset, config):
    """
    Load the five stability metrics for the selected configuration.

    These values are taken from the completed hyperparameter experiment.
    They are not recalculated using TIFF images or segmentation masks.
    """
    configuration_path = config["configuration_json"]
    hyperparameter_path = config["hyperparameter_csv"]

    if not configuration_path.exists():
        raise FileNotFoundError(
            f"Selected configuration not found: {configuration_path}"
        )

    if not hyperparameter_path.exists():
        raise FileNotFoundError(
            f"Hyperparameter experiment results not found: "
            f"{hyperparameter_path}"
        )

    with open(configuration_path, "r") as file:
        selection_report = json.load(file)

    selected_config_id = selection_report.get("selected_config_id")

    if selected_config_id is None:
        raise ValueError(
            f"selected_config_id is missing from {configuration_path}"
        )

    experiments = pd.read_csv(hyperparameter_path)

    required_columns = {
        "config_id",
        *RANKING_METRIC_COLUMNS.values(),
    }

    missing_columns = required_columns - set(experiments.columns)

    if missing_columns:
        raise ValueError(
            f"Missing ranking stability columns for {dataset}: "
            f"{sorted(missing_columns)}. "
            "Make sure the updated unsupervised_model.py has finished "
            "and regenerated the hyperparameter experiment CSV."
        )

    selected_rows = experiments[
        experiments["config_id"].astype(str)
        == str(selected_config_id)
    ]

    if len(selected_rows) != 1:
        raise ValueError(
            f"Expected exactly one selected configuration row for "
            f"{dataset}, found {len(selected_rows)}. "
            f"Selected config ID: {selected_config_id}"
        )

    selected_row = selected_rows.iloc[0]

    ranking_metrics = {}

    for metric_name, column_name in RANKING_METRIC_COLUMNS.items():
        value = float(selected_row[column_name])

        if not np.isfinite(value):
            raise ValueError(
                f"Non-finite value for {metric_name} in {dataset}"
            )

        ranking_metrics[metric_name] = value

    print(f"\n{dataset.upper()} ranking stability metrics:")

    for metric_name, value in ranking_metrics.items():
        print(f"  {metric_name}: {value:.6f}")

    return {
        "selected_config_id": str(selected_config_id),
        "metrics": ranking_metrics,
    }


def build_tiff_index(directory):
    """Index TIFF files without loading their contents."""
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    index = {}

    for path in directory.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {
            ".tif",
            ".tiff",
        }:
            continue

        key = path.name.casefold()

        if key in index:
            raise ValueError(
                f"Duplicate TIFF filename: {path.name}"
            )

        index[key] = path

    return index


def find_image_path(sample_id, image_index):
    """Find a normalized image using case-insensitive matching."""
    sample_key = sample_id.strip().casefold()

    matches = [
        path
        for filename, path in image_index.items()
        if (
            Path(filename).stem.casefold() == sample_key
            or Path(filename).stem.casefold().startswith(
                sample_key + "_"
            )
        )
    ]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one normalized image for {sample_id}, "
            f"found {len(matches)}: "
            f"{[path.name for path in matches]}"
        )

    return matches[0]


def load_binary_prediction(path, expected_shape=None):
    """Load a prediction without modifying its segmentation labels."""
    mask = tifffile.imread(path)

    if mask.ndim != 3:
        raise ValueError(
            f"Expected a 3D prediction: {path.name}, got {mask.shape}"
        )

    if expected_shape is not None and mask.shape != expected_shape:
        raise ValueError(
            f"Shape mismatch for {path.name}: "
            f"{mask.shape} versus {expected_shape}"
        )

    values = np.unique(mask)

    if not np.all(np.isin(values, [0, 1])):
        raise ValueError(
            f"Prediction is not binary: {path.name}. "
            f"Found values: {values[:10]}"
        )

    return mask


def make_region_slices(volume_shape, grid_shape):
    """Divide a 3D volume into regular spatial regions."""
    if len(volume_shape) != 3:
        raise ValueError(
            f"Expected a 3D volume, received {volume_shape}"
        )

    if any(size < count for size, count in zip(volume_shape, grid_shape)):
        raise ValueError(
            f"Grid {grid_shape} is too fine for volume {volume_shape}"
        )

    boundaries = [
        np.linspace(0, size, count + 1, dtype=int)
        for size, count in zip(volume_shape, grid_shape)
    ]

    regions = []

    for iz in range(grid_shape[0]):
        for iy in range(grid_shape[1]):
            for ix in range(grid_shape[2]):
                region = (
                    slice(boundaries[0][iz], boundaries[0][iz + 1]),
                    slice(boundaries[1][iy], boundaries[1][iy + 1]),
                    slice(boundaries[2][ix], boundaries[2][ix + 1]),
                )

                regions.append((iz, iy, ix, region))

    return regions


def expand_region_with_halo(region, volume_shape, halo=1):
    """
    Add neighboring voxels around a region.

    The halo prevents artificial boundaries at the edges of regional tiles.
    """
    expanded = []
    core = []

    for axis, region_slice in enumerate(region):
        start = region_slice.start
        stop = region_slice.stop

        expanded_start = max(0, start - halo)
        expanded_stop = min(volume_shape[axis], stop + halo)

        expanded.append(slice(expanded_start, expanded_stop))

        core.append(
            slice(
                start - expanded_start,
                stop - expanded_start,
            )
        )

    return tuple(expanded), tuple(core)


def compute_gradient_magnitude(image):
    """
    Calculate 3D image-gradient magnitude.

    CUDA uses chunked central differences to avoid loading an entire
    512-cubed volume into GPU memory simultaneously.
    """
    depth, height, width = image.shape

    gradient_volume = np.empty(
        image.shape,
        dtype=np.float32,
    )

    if DEVICE.type == "cuda":
        print(
            f"Calculating image gradients using GPU "
            f"in {GPU_CHUNK_DEPTH}-slice chunks."
        )

        for start in range(0, depth, GPU_CHUNK_DEPTH):
            stop = min(start + GPU_CHUNK_DEPTH, depth)

            halo_start = max(0, start - 1)
            halo_stop = min(depth, stop + 1)

            slab = np.ascontiguousarray(
                image[halo_start:halo_stop]
            )

            tensor = torch.from_numpy(slab).to(
                device=DEVICE,
                dtype=torch.float32,
            )

            tensor = tensor.unsqueeze(0).unsqueeze(0)
            tensor = tensor / 65535.0

            padded = F.pad(
                tensor,
                (1, 1, 1, 1, 1, 1),
                mode="replicate",
            )

            grad_z = (
                padded[:, :, 2:, 1:-1, 1:-1]
                - padded[:, :, :-2, 1:-1, 1:-1]
            ) * 0.5

            grad_y = (
                padded[:, :, 1:-1, 2:, 1:-1]
                - padded[:, :, 1:-1, :-2, 1:-1]
            ) * 0.5

            grad_x = (
                padded[:, :, 1:-1, 1:-1, 2:]
                - padded[:, :, 1:-1, 1:-1, :-2]
            ) * 0.5

            magnitude = torch.sqrt(
                grad_z.square()
                + grad_y.square()
                + grad_x.square()
            )

            local_start = start - halo_start
            local_stop = local_start + (stop - start)

            gradient_chunk = (
                magnitude[0, 0, local_start:local_stop]
                .detach()
                .cpu()
                .numpy()
            )

            gradient_volume[start:stop] = gradient_chunk

            del tensor, padded
            del grad_z, grad_y, grad_x, magnitude

        torch.cuda.synchronize()

    else:
        print("Calculating image gradients using CPU.")

        image_float = image.astype(np.float32) / 65535.0

        for start in range(0, depth, GPU_CHUNK_DEPTH):
            stop = min(start + GPU_CHUNK_DEPTH, depth)

            halo_start = max(0, start - 1)
            halo_stop = min(depth, stop + 1)

            slab = image_float[halo_start:halo_stop]

            gradients = np.gradient(
                slab,
                axis=(0, 1, 2),
            )

            magnitude = np.sqrt(
                gradients[0] ** 2
                + gradients[1] ** 2
                + gradients[2] ** 2
            )

            local_start = start - halo_start
            local_stop = local_start + (stop - start)

            gradient_volume[start:stop] = (
                magnitude[local_start:local_stop]
            )

            del gradients, magnitude

    return gradient_volume


def percentile_risk(values, higher_is_worse=True):
    """Convert measurements to relative risk scores between zero and one."""
    values = np.asarray(values, dtype=np.float64)

    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite values encountered in risk calculation.")

    if np.all(values == values[0]):
        if not higher_is_worse and values[0] <= EPSILON:
            return np.ones(len(values), dtype=np.float64)

        return np.zeros(len(values), dtype=np.float64)

    ranks = pd.Series(values).rank(
        method="average",
        pct=True,
    ).to_numpy()

    if not higher_is_worse:
        ranks = 1.0 - ranks

    return np.clip(ranks, 0.0, 1.0)


def robust_anomaly(values):
    """Calculate robust deviations from a tomogram's regional distribution."""
    values = np.asarray(values, dtype=np.float64)

    median = np.median(values)
    mad = np.median(np.abs(values - median))

    scale = 1.4826 * mad

    if scale < EPSILON:
        scale = np.std(values)

    if scale < EPSILON:
        return np.zeros_like(values)

    return np.abs(values - median) / (scale + EPSILON)


def calculate_region_metrics(
    mask_halo,
    image_gradient_region,
    disagreement_region,
    core_slice,
):
    """
    Calculate five spatial measurements in one region.

    Connected components and boundaries use a one-voxel halo so
    region borders are not incorrectly treated as segmentation edges.
    """
    mask_halo = mask_halo.astype(bool)

    structure = ndi.generate_binary_structure(3, 1)

    labels, _ = ndi.label(
        mask_halo,
        structure=structure,
    )

    core_labels = labels[core_slice]
    core_mask = mask_halo[core_slice]

    total_voxels = core_mask.size
    foreground_voxels = int(np.count_nonzero(core_mask))

    foreground_occupancy = (
        foreground_voxels / max(total_voxels, 1)
    )

    component_labels = np.unique(core_labels)
    component_count = int(
        np.count_nonzero(component_labels)
    )

    eroded = ndi.binary_erosion(
        mask_halo,
        structure=structure,
        border_value=1,
    )

    boundary_halo = mask_halo & ~eroded
    boundary_core = boundary_halo[core_slice]

    boundary_voxel_count = int(
        np.count_nonzero(boundary_core)
    )

    if foreground_voxels > 0:
        boundary_irregularity = (
            boundary_voxel_count / foreground_voxels
        )
    else:
        boundary_irregularity = 0.0

    component_density = (
        component_count / max(total_voxels, 1)
    )

    disagreement = float(
        np.mean(disagreement_region)
    )

    if boundary_voxel_count > 0:
        boundary_gradient_support = float(
            np.mean(image_gradient_region[boundary_core])
        )
    else:
        boundary_gradient_support = 0.0

    return {
        "prediction_disagreement": disagreement,
        "boundary_gradient_support": boundary_gradient_support,
        "foreground_occupancy": foreground_occupancy,
        "component_density": component_density,
        "boundary_irregularity": boundary_irregularity,
    }


def load_sample_predictions(sample_rows, prediction_index):
    """Resolve prediction paths using filenames from the assessment CSV."""
    paths = []

    for filename in sample_rows["prediction_file"]:
        basename = Path(str(filename)).name.casefold()

        if basename not in prediction_index:
            raise FileNotFoundError(
                f"Prediction from assessment CSV was not found: "
                f"{filename}"
            )

        paths.append(prediction_index[basename])

    return paths


def calculate_spatial_risks(region_dataframe):
    """
    Calculate risk scores across all predictions and regions
    within the same tomogram.

    This makes spatial scores comparable between predictions
    belonging to the same tomogram.
    """
    risks = {}

    risks["prediction_disagreement_risk"] = percentile_risk(
        region_dataframe["prediction_disagreement"].to_numpy(),
        higher_is_worse=True,
    )

    risks["boundary_gradient_risk"] = percentile_risk(
        region_dataframe["boundary_gradient_support"].to_numpy(),
        higher_is_worse=False,
    )

    occupancy_anomaly = robust_anomaly(
        region_dataframe["foreground_occupancy"].to_numpy()
    )

    risks["foreground_occupancy_anomaly_risk"] = percentile_risk(
        occupancy_anomaly,
        higher_is_worse=True,
    )

    component_anomaly = robust_anomaly(
        region_dataframe["component_density"].to_numpy()
    )

    risks["component_density_anomaly_risk"] = percentile_risk(
        component_anomaly,
        higher_is_worse=True,
    )

    irregularity_anomaly = robust_anomaly(
        region_dataframe["boundary_irregularity"].to_numpy()
    )

    risks["boundary_irregularity_anomaly_risk"] = percentile_risk(
        irregularity_anomaly,
        higher_is_worse=True,
    )

    for column, values in risks.items():
        region_dataframe[column] = values * 100.0

    region_dataframe["combined_spatial_risk"] = 0.0

    for metric, weight in SPATIAL_WEIGHTS.items():
        region_dataframe["combined_spatial_risk"] += (
            region_dataframe[f"{metric}_risk"] * weight
        )

    return region_dataframe


def assess_one_sample(
    dataset,
    sample_id,
    sample_rows,
    image_path,
    prediction_paths,
    grid_shape,
    output_dir,
):
    """Calculate spatial metrics for every prediction in one tomogram."""
    print(f"\nProcessing {dataset}: {sample_id}")

    image = tifffile.imread(image_path)

    if image.ndim != 3:
        raise ValueError(
            f"Expected a 3D image for {sample_id}, got {image.shape}"
        )

    if image.dtype != np.uint16:
        raise ValueError(
            f"Expected normalized uint16 image for {sample_id}, "
            f"got {image.dtype}"
        )

    volume_shape = image.shape

    print(f"Image shape: {volume_shape}")
    print(f"Predictions: {len(prediction_paths)}")

    image_gradient = compute_gradient_magnitude(image)

    prediction_sum = np.zeros(
        volume_shape,
        dtype=np.uint8,
    )

    for prediction_path in prediction_paths:
        mask = load_binary_prediction(
            prediction_path,
            expected_shape=volume_shape,
        )

        np.add(
            prediction_sum,
            mask,
            out=prediction_sum,
            casting="unsafe",
        )

        del mask

    regions = make_region_slices(
        volume_shape,
        grid_shape,
    )

    sample_region_records = []

    for row_index, prediction_path in enumerate(prediction_paths):
        print(
            f"  Prediction {row_index + 1}/{len(prediction_paths)}: "
            f"{prediction_path.name}"
        )

        candidate_mask = load_binary_prediction(
            prediction_path,
            expected_shape=volume_shape,
        )

        other_prediction_count = len(prediction_paths) - 1

        for iz, iy, ix, region in regions:
            expanded_region, core_slice = expand_region_with_halo(
                region,
                volume_shape,
                halo=1,
            )

            mask_halo = candidate_mask[expanded_region]
            gradient_region = image_gradient[region]

            if other_prediction_count > 0:
                other_sum = (
                    prediction_sum[region].astype(np.float32)
                    - candidate_mask[region].astype(np.float32)
                )

                other_consensus = (
                    other_sum / other_prediction_count
                )

                disagreement_region = np.abs(
                    candidate_mask[region].astype(np.float32)
                    - other_consensus
                )
            else:
                disagreement_region = np.zeros(
                    candidate_mask[region].shape,
                    dtype=np.float32,
                )

            metrics = calculate_region_metrics(
                mask_halo=mask_halo,
                image_gradient_region=gradient_region,
                disagreement_region=disagreement_region,
                core_slice=core_slice,
            )

            record = {
                "dataset": dataset,
                "sample_id": sample_id,
                "prediction_file": prediction_path.name,
                "region_z": iz,
                "region_y": iy,
                "region_x": ix,
            }

            record.update(metrics)
            sample_region_records.append(record)

        del candidate_mask

    del prediction_sum
    del image_gradient
    del image

    gc.collect()

    region_dataframe = pd.DataFrame(sample_region_records)

    region_dataframe = calculate_spatial_risks(
        region_dataframe
    )

    map_directory = (
        output_dir / "suspicious_region_maps" / sample_id
    )

    map_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    sample_prediction_records = []

    sample_rows_by_filename = {
        Path(str(row["prediction_file"])).name.casefold(): row
        for _, row in sample_rows.iterrows()
    }

    for prediction_path in prediction_paths:
        candidate_regions = region_dataframe[
            region_dataframe["prediction_file"].str.casefold()
            == prediction_path.name.casefold()
        ].copy()

        map_shape = grid_shape

        map_arrays = {}

        map_columns = [
            "prediction_disagreement_risk",
            "boundary_gradient_risk",
            "foreground_occupancy_anomaly_risk",
            "component_density_anomaly_risk",
            "boundary_irregularity_anomaly_risk",
            "combined_spatial_risk",
            "prediction_disagreement",
            "boundary_gradient_support",
            "foreground_occupancy",
            "component_density",
            "boundary_irregularity",
        ]

        for column in map_columns:
            map_arrays[column] = (
                candidate_regions[column]
                .to_numpy(dtype=np.float32)
                .reshape(map_shape)
            )

        safe_stem = prediction_path.stem.replace(" ", "_")

        map_path = (
            map_directory
            / f"{safe_stem}_spatial_map.npz"
        )

        np.savez_compressed(
            map_path,
            **map_arrays,
        )

        original_row = sample_rows_by_filename.get(
            prediction_path.name.casefold()
        )

        if original_row is None:
            raise KeyError(
                f"Could not match prediction to its assessment CSV row: "
                f"{prediction_path.name}"
            )

        spatial_mean = float(
            candidate_regions["combined_spatial_risk"].mean()
        )

        spatial_max = float(
            candidate_regions["combined_spatial_risk"].max()
        )

        global_risk = float(
            original_row["combined_review_risk"]
        )

        combined_review_risk = (
            GLOBAL_WEIGHT * global_risk
            + SPATIAL_WEIGHT * spatial_mean
        )

        sample_prediction_records.append({
            "dataset": dataset,
            "sample_id": sample_id,
            "prediction_file": prediction_path.name,
            "global_review_risk": global_risk,
            "global_review_priority_rank": int(
                original_row["expert_review_priority_rank"]
            ),
            "mean_spatial_review_risk": spatial_mean,
            "maximum_spatial_review_risk": spatial_max,
            "highest_risk_region_count": int(
                np.sum(
                    candidate_regions["combined_spatial_risk"] >= 80.0
                )
            ),
            "combined_review_risk": combined_review_risk,
            "spatial_map_file": str(
                map_path.relative_to(PROJECT_ROOT)
            ),
        })

    prediction_dataframe = pd.DataFrame(
        sample_prediction_records
    )

    prediction_dataframe["combined_review_priority_rank"] = (
        prediction_dataframe["combined_review_risk"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    prediction_dataframe["combined_review_risk_percentile"] = (
        prediction_dataframe["combined_review_risk"]
        .rank(method="average", pct=True)
        * 100.0
    )

    return region_dataframe, prediction_dataframe


def assess_dataset(dataset, config):
    """Run the spatial quality assessment for one dataset."""
    print_section(
        f"SPATIAL QUALITY ASSESSMENT: {dataset.upper()}"
    )

    model_information = load_model_configuration(
        dataset,
        config,
    )

    ranking_information = load_selected_ranking_metrics(
        dataset,
        config,
    )

    assessment_csv = config["assessment_csv"]

    if not assessment_csv.exists():
        raise FileNotFoundError(
            f"Unsupervised results not found: {assessment_csv}"
        )

    dataframe = pd.read_csv(assessment_csv)

    required_columns = {
        "dataset",
        "sample_id",
        "prediction_file",
        "combined_review_risk",
        "expert_review_priority_rank",
    }

    missing_columns = required_columns - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns in {assessment_csv}: "
            f"{sorted(missing_columns)}"
        )

    dataframe["dataset"] = (
        dataframe["dataset"].astype(str).str.lower()
    )

    dataframe = dataframe[
        dataframe["dataset"] == dataset
    ].copy()

    if dataframe.empty:
        raise ValueError(
            f"No assessment records found for {dataset}"
        )

    if dataframe["prediction_file"].duplicated().any():
        raise ValueError(
            f"Duplicate prediction filenames in {assessment_csv}"
        )

    if not dataframe["combined_review_risk"].between(
        0, 100
    ).all():
        raise ValueError(
            "Existing global review-risk scores must be between 0 and 100."
        )

    image_index = build_tiff_index(
        config["image_dir"]
    )

    prediction_index = build_tiff_index(
        config["prediction_dir"]
    )

    output_dir = OUTPUT_ROOT / dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    all_region_results = []
    all_prediction_results = []

    grouped = dataframe.groupby(
        "sample_id",
        sort=True,
    )

    for sample_id, sample_rows in tqdm(
        grouped,
        total=dataframe["sample_id"].nunique(),
        desc=f"{dataset} samples",
    ):
        sample_rows = sample_rows.reset_index(drop=True)

        image_path = find_image_path(
            sample_id,
            image_index,
        )

        prediction_paths = load_sample_predictions(
            sample_rows,
            prediction_index,
        )

        region_results, prediction_results = assess_one_sample(
            dataset=dataset,
            sample_id=sample_id,
            sample_rows=sample_rows,
            image_path=image_path,
            prediction_paths=prediction_paths,
            grid_shape=config["grid_shape"],
            output_dir=output_dir,
        )

        all_region_results.append(region_results)
        all_prediction_results.append(prediction_results)

        del region_results, prediction_results
        gc.collect()

    region_dataframe = pd.concat(
        all_region_results,
        ignore_index=True,
    )

    prediction_dataframe = pd.concat(
        all_prediction_results,
        ignore_index=True,
    )

    prediction_dataframe["dataset_combined_rank"] = (
        prediction_dataframe["combined_review_risk"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    region_csv = (
        output_dir / "spatial_region_scores.csv"
    )

    prediction_csv = (
        output_dir / "spatial_assessment.csv"
    )

    region_dataframe.to_csv(
        region_csv,
        index=False,
    )

    prediction_dataframe.to_csv(
        prediction_csv,
        index=False,
    )

    mean_spatial_features = {
        metric_name: float(region_dataframe[column_name].mean())
        for metric_name, column_name in SPATIAL_METRIC_COLUMNS.items()
    }

    summary = {
        "dataset": dataset,
        "prediction_count": int(len(prediction_dataframe)),
        "sample_count": int(
            prediction_dataframe["sample_id"].nunique()
        ),
        "region_count": int(len(region_dataframe)),
        "grid_shape": list(config["grid_shape"]),
        "selected_model_configuration": (
            model_information["selected_configuration"]
        ),
        "saved_model_parameter_verification": (
            model_information["verification"]
        ),
        "saved_model_score_weights": (
            model_information["score_weights"]
        ),
        "ranking_stability_metrics": {
            "selected_config_id": (
                ranking_information["selected_config_id"]
            ),
            **ranking_information["metrics"],
        },
        "mean_spatial_feature_values": mean_spatial_features,
        "all_ten_metrics_reported": True,
        "spatial_metrics": [
            "prediction_disagreement",
            "boundary_gradient_risk",
            "foreground_occupancy_anomaly",
            "component_density_anomaly",
            "boundary_irregularity_anomaly",
        ],
        "spatial_weights": SPATIAL_WEIGHTS,
        "global_weight": GLOBAL_WEIGHT,
        "spatial_weight": SPATIAL_WEIGHT,
        "compute_device": str(DEVICE),
        "gpu_used_for_gradient_calculation": (
            DEVICE.type == "cuda"
        ),
        "ground_truth_used": False,
        "reference_masks_loaded": False,
        "quality_labels_used": False,
        "prediction_masks_modified": False,
        "global_model_retrained": False,
        "global_scores_preserved": True,
        "interpretation": (
            "Combined scores are provisional unsupervised review-risk "
            "estimates, not verified segmentation accuracy. Ranking "
            "stability metrics measure agreement between model "
            "configurations, not segmentation accuracy. Spatial feature "
            "means are descriptive measurements and are not directly "
            "comparable across different imaging datasets."
        ),
        "prediction_results_csv": str(prediction_csv),
        "region_results_csv": str(region_csv),
    }

    summary_path = (
        output_dir / "spatial_assessment_summary.json"
    )

    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=4)

    print(f"\nCompleted {dataset.upper()}")
    print(f"Predictions assessed: {len(prediction_dataframe)}")
    print(f"Regions assessed: {len(region_dataframe)}")
    print(f"Prediction results: {prediction_csv}")
    print(f"Region results: {region_csv}")
    print(f"Summary: {summary_path}")

    return (
        prediction_dataframe,
        region_dataframe,
        ranking_information,
        mean_spatial_features,
    )


def main():
    print_section(
        "SPATIAL QUALITY ASSESSMENT PIPELINE"
    )

    print_device_info()

    print("\nReading existing unsupervised model results.")
    print("Loading selected model parameters from generated JSON files.")
    print("Verifying saved Isolation Forest model artifacts.")
    print("Loading the five ranking stability metrics for each dataset.")
    print("No model retraining will be performed.")
    print("No ground-truth annotations will be loaded.")
    print("Original prediction masks will not be modified.")

    all_prediction_results = []
    all_region_results = []
    all_ranking_metric_records = []
    all_ten_metric_records = []

    for dataset, config in DATASETS.items():
        (
            prediction_results,
            region_results,
            ranking_information,
            mean_spatial_features,
        ) = assess_dataset(dataset, config)

        all_prediction_results.append(
            prediction_results
        )

        all_region_results.append(
            region_results
        )

        for metric_name, value in ranking_information["metrics"].items():
            all_ranking_metric_records.append({
                "dataset": dataset,
                "selected_config_id": (
                    ranking_information["selected_config_id"]
                ),
                "metric": metric_name,
                "value": value,
            })

            all_ten_metric_records.append({
                "dataset": dataset,
                "metric_category": "ranking_stability",
                "metric": metric_name,
                "value": value,
            })

        for metric_name, value in mean_spatial_features.items():
            all_ten_metric_records.append({
                "dataset": dataset,
                "metric_category": "spatial_feature_mean",
                "metric": metric_name,
                "value": value,
            })

    combined_predictions = pd.concat(
        all_prediction_results,
        ignore_index=True,
    )

    combined_regions = pd.concat(
        all_region_results,
        ignore_index=True,
    )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined_predictions.to_csv(
        OUTPUT_ROOT / "all_spatial_assessments.csv",
        index=False,
    )

    combined_regions.to_csv(
        OUTPUT_ROOT / "all_spatial_region_scores.csv",
        index=False,
    )

    ranking_metrics_dataframe = pd.DataFrame(
        all_ranking_metric_records
    )

    ranking_metrics_dataframe.to_csv(
        OUTPUT_ROOT / "ranking_stability_metrics.csv",
        index=False,
    )

    ten_metrics_dataframe = pd.DataFrame(
        all_ten_metric_records
    )

    ten_metrics_dataframe.to_csv(
        OUTPUT_ROOT / "ten_metrics_summary.csv",
        index=False,
    )

    print_section("FINAL PIPELINE SUMMARY")

    print(
        f"Total predictions assessed: "
        f"{len(combined_predictions)}"
    )

    print(
        f"Total spatial regions assessed: "
        f"{len(combined_regions)}"
    )

    for dataset in DATASETS:
        count = int(
            (
                combined_predictions["dataset"] == dataset
            ).sum()
        )

        print(f"{dataset.upper()} predictions: {count}")

    print(f"Compute device: {DEVICE}")

    print("\nRanking stability metrics:")
    print(
        OUTPUT_ROOT / "ranking_stability_metrics.csv"
    )

    print("\nTen-metric summary:")
    print(
        OUTPUT_ROOT / "ten_metrics_summary.csv"
    )

    print(
        "\nGLOBAL AND SPATIAL QUALITY ASSESSMENT COMPLETED."
    )

    print(
        "The combined scores are estimated review risks, "
        "not verified segmentation accuracy."
    )


if __name__ == "__main__":
    warnings.filterwarnings(
        "ignore",
        message="Mean of empty slice",
    )

    main()
