
"""
Unsupervised segmentation quality assessment for microscopy predictions.

This module compares multiple Isolation Forest configurations using
normalized numerical features, without ground-truth annotations.

CryoET and placenta are processed independently.

Hyperparameters are selected using within-tomogram ranking stability
and agreement across experimental configurations.

Five ranking-stability metrics are reported:
1. Spearman correlation
2. Kendall's Tau-b
3. Top-3 Jaccard
4. Symmetric pairwise NDCG@3
5. Normalized rank displacement

The combined score represents estimated review risk, not verified
segmentation accuracy.
"""

import gc
import itertools
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.stats import kendalltau
from sklearn.ensemble import IsolationForest


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIRECTORY = PROJECT_ROOT / "results" / "feature_normalization"
OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "unsupervised_model"

DATASETS = {
    "cryoet": {
        "input": INPUT_DIRECTORY / "cryoet" / "normalized_features.csv",
        "expected_records": 376,
    },
    "placenta": {
        "input": INPUT_DIRECTORY / "placenta" / "normalized_features.csv",
        "expected_records": 200,
    },
}

SCORE_WEIGHTS = {
    "isolation_forest": 0.50,
    "robust_feature_anomaly": 0.30,
    "prediction_disagreement": 0.20,
}

IDENTIFIER_COLUMNS = {
    "dataset",
    "sample_id",
    "prediction_file",
    "prediction_path",
    "image_id",
    "sampled_slices",
    "total_slices",
}

DISAGREEMENT_COLUMN = "inter_prediction_disagreement"

HYPERPARAMETER_GRID = {
    "n_estimators": [100, 200, 300, 500],
    "max_samples": [
        "auto",
        64,
        128,
        256,
        0.5,
        0.75,
        1.0,
    ],
    "max_features": [0.5, 0.75, 1.0],
    "bootstrap": [False, True],
    "random_state": [21, 42, 84],
}

FIXED_MODEL_PARAMETERS = {
    "contamination": "auto",
    "n_jobs": -1,
    "verbose": 0,
    "warm_start": False,
}

BASELINE_CONFIG = {
    "n_estimators": 300,
    "max_samples": "auto",
    "max_features": 1.0,
    "bootstrap": False,
    "random_state": 42,
}

TOP_K = 3


def print_section(title):
    """Print a readable section heading."""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def load_feature_data(dataset_name, config):
    """Load and validate one dataset's normalized feature table."""

    input_path = config["input"]

    if not input_path.exists():
        raise FileNotFoundError(
            f"Normalized feature file not found: {input_path}"
        )

    print(f"\nLoading {dataset_name} features...")

    dataframe = pd.read_csv(input_path)

    if dataframe.empty:
        raise ValueError(
            f"No feature records found for {dataset_name}."
        )

    required_columns = {
        "sample_id",
        "prediction_file",
        DISAGREEMENT_COLUMN,
    }

    missing_columns = required_columns - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if dataframe["sample_id"].isna().any():
        raise ValueError(
            f"Missing sample identifiers in {dataset_name}."
        )

    if "dataset" not in dataframe.columns:
        dataframe["dataset"] = dataset_name

    unexpected_datasets = (
        set(dataframe["dataset"].dropna().unique())
        - {dataset_name}
    )

    if unexpected_datasets:
        raise ValueError(
            f"Unexpected dataset identifiers: {unexpected_datasets}"
        )

    dataframe["dataset"] = dataset_name

    if dataframe["prediction_file"].isna().any():
        raise ValueError(
            "Missing prediction file identifiers."
        )

    if dataframe.duplicated(
        subset=["sample_id", "prediction_file"]
    ).any():
        raise ValueError(
            f"Duplicate prediction records in {dataset_name}."
        )

    expected_records = config["expected_records"]

    if len(dataframe) != expected_records:
        raise ValueError(
            f"{dataset_name}: expected {expected_records} records, "
            f"found {len(dataframe)}."
        )

    print(f"Loaded records: {len(dataframe)}")
    print(f"Unique samples: {dataframe['sample_id'].nunique()}")

    return dataframe


def select_model_features(dataframe):
    """Select numerical features without identifiers."""

    numeric_columns = dataframe.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    feature_columns = [
        column
        for column in numeric_columns
        if column not in IDENTIFIER_COLUMNS
    ]

    if len(feature_columns) < 2:
        raise ValueError(
            "At least two numerical features are required."
        )

    feature_data = dataframe[feature_columns].copy()

    feature_data = feature_data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if feature_data.isna().any().any():
        raise ValueError(
            "Missing or infinite values found in model features."
        )

    if not np.isfinite(feature_data.to_numpy()).all():
        raise ValueError(
            "Non-finite values detected in the feature matrix."
        )

    constant_features = [
        column
        for column in feature_columns
        if feature_data[column].nunique() <= 1
    ]

    if constant_features:
        print(
            "Excluding constant features:",
            constant_features
        )

        feature_data = feature_data.drop(
            columns=constant_features
        )

    if feature_data.shape[1] < 2:
        raise ValueError(
            "Fewer than two usable features remain."
        )

    return feature_data, constant_features


def calculate_percentile_score(values):
    """Convert values into percentile scores between zero and one."""

    return pd.Series(values).rank(
        method="average",
        pct=True
    ).to_numpy(dtype=np.float64)


def calculate_robust_feature_anomaly(feature_data):
    """
    Calculate unusual feature profiles using robust deviations.

    Median and IQR are used to reduce sensitivity to extreme values.
    Disagreement is excluded because it has its own score component.
    """

    anomaly_columns = [
        column
        for column in feature_data.columns
        if column != DISAGREEMENT_COLUMN
    ]

    if not anomaly_columns:
        raise ValueError(
            "No features available for robust anomaly analysis."
        )

    values = feature_data[anomaly_columns].to_numpy(
        dtype=np.float64
    )

    medians = np.median(values, axis=0)

    q25 = np.percentile(values, 25, axis=0)
    q75 = np.percentile(values, 75, axis=0)

    iqrs = q75 - q25

    mads = np.median(
        np.abs(values - medians),
        axis=0
    )

    scales = np.where(
        iqrs > 1e-12,
        iqrs / 1.349,
        mads * 1.4826
    )

    standard_deviations = np.std(values, axis=0)

    scales = np.where(
        scales > 1e-12,
        scales,
        standard_deviations
    )

    usable_features = scales > 1e-12

    if not usable_features.any():
        return np.full(len(feature_data), 0.5)

    deviations = np.abs(
        values[:, usable_features]
        - medians[usable_features]
    )

    robust_scores = (
        deviations / scales[usable_features]
    )

    robust_scores = np.clip(
        robust_scores,
        0,
        5
    )

    row_scores = np.mean(
        robust_scores,
        axis=1
    )

    return calculate_percentile_score(row_scores)


def calculate_disagreement_score(dataframe):
    """Convert normalized disagreement into a percentile score."""

    if DISAGREEMENT_COLUMN not in dataframe.columns:
        raise ValueError(
            f"Required feature missing: {DISAGREEMENT_COLUMN}"
        )

    disagreement = pd.to_numeric(
        dataframe[DISAGREEMENT_COLUMN],
        errors="coerce"
    )

    values = disagreement.to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError(
            "Prediction disagreement contains invalid values."
        )

    return calculate_percentile_score(values)


def calculate_combined_risk(
    isolation_scores,
    robust_scores,
    disagreement_scores
):
    """Combine the three review-risk components."""

    combined_score = (
        SCORE_WEIGHTS["isolation_forest"] * isolation_scores
        + SCORE_WEIGHTS["robust_feature_anomaly"] * robust_scores
        + SCORE_WEIGHTS["prediction_disagreement"] * disagreement_scores
    )

    return combined_score * 100.0


def rank_predictions(dataframe):
    """Rank predictions separately within each tomogram."""

    dataframe = dataframe.copy()

    grouping = dataframe.groupby(
        ["dataset", "sample_id"]
    )["combined_review_risk"]

    dataframe["estimated_relative_rank"] = (
        grouping.rank(
            method="min",
            ascending=True
        ).astype(int)
    )

    dataframe["expert_review_priority_rank"] = (
        grouping.rank(
            method="min",
            ascending=False
        ).astype(int)
    )

    dataframe["within_sample_review_risk"] = (
        grouping.rank(
            method="average",
            pct=True
        ) * 100.0
    )

    return dataframe


def effective_max_samples(value, record_count):
    """Calculate the effective number of samples used per tree."""

    if value == "auto":
        return min(256, record_count)

    if isinstance(value, float):
        return max(
            1,
            int(value * record_count)
        )

    return min(int(value), record_count)


def build_experiment_configurations(record_count):
    """Build configurations and remove duplicate sample settings."""

    unique_sample_values = []
    observed_effective_sizes = set()

    for value in HYPERPARAMETER_GRID["max_samples"]:
        effective_size = effective_max_samples(
            value,
            record_count
        )

        if effective_size not in observed_effective_sizes:
            unique_sample_values.append(value)
            observed_effective_sizes.add(effective_size)

    configurations = []

    parameter_combinations = itertools.product(
        HYPERPARAMETER_GRID["n_estimators"],
        unique_sample_values,
        HYPERPARAMETER_GRID["max_features"],
        HYPERPARAMETER_GRID["bootstrap"],
        HYPERPARAMETER_GRID["random_state"],
    )

    for (
        n_estimators,
        max_samples,
        max_features,
        bootstrap,
        random_state,
    ) in parameter_combinations:

        config = {
            "n_estimators": n_estimators,
            "max_samples": max_samples,
            "max_features": max_features,
            "bootstrap": bootstrap,
            "random_state": random_state,
            **FIXED_MODEL_PARAMETERS,
        }

        sample_label = str(max_samples)

        config["config_id"] = (
            f"trees{n_estimators}"
            f"_samples{sample_label}"
            f"_features{max_features}"
            f"_bootstrap{int(bootstrap)}"
            f"_seed{random_state}"
        )

        config["effective_max_samples"] = (
            effective_max_samples(
                max_samples,
                record_count
            )
        )

        configurations.append(config)

    return configurations


def find_baseline_configuration(configurations):
    """Find the original 300-tree baseline configuration."""

    for index, config in enumerate(configurations):

        matches = all(
            config[key] == value
            for key, value in BASELINE_CONFIG.items()
        )

        if matches:
            return index

    raise ValueError(
        "The original baseline configuration was not included."
    )


def fit_isolation_forest(feature_data, model_config):
    """Fit Isolation Forest and calculate continuous anomaly scores."""

    if len(feature_data) < 3:
        raise ValueError(
            "At least three records are required for Isolation Forest."
        )

    model = IsolationForest(
        **{
            key: value
            for key, value in model_config.items()
            if key not in {
                "config_id",
                "effective_max_samples",
            }
        }
    )

    model.fit(feature_data)

    anomaly_scores = -model.score_samples(feature_data)

    percentile_scores = calculate_percentile_score(
        anomaly_scores
    )

    return model, percentile_scores


def build_sample_groups(dataframe):
    """Return positional indices for each individual tomogram."""

    return [
        group.index.to_numpy(dtype=int)
        for _, group in dataframe.groupby(
            ["dataset", "sample_id"],
            sort=False
        )
    ]


def calculate_jaccard_matrix(binary_matrix):
    """Calculate pairwise Jaccard overlap between configuration sets."""

    binary_values = binary_matrix.astype(np.int32)

    intersection = binary_values @ binary_values.T

    set_sizes = binary_values.sum(axis=1)

    union = (
        set_sizes[:, None]
        + set_sizes[None, :]
        - intersection
    )

    return np.divide(
        intersection,
        union,
        out=np.zeros_like(
            intersection,
            dtype=np.float64
        ),
        where=union > 0
    )


def calculate_top_k_membership(priority_ranks, k=3):
    """
    Select exactly k predictions per configuration.

    Ties are resolved deterministically using the original prediction
    order. This prevents tied ranks from producing more than k members.
    """

    configuration_count, sample_size = priority_ranks.shape

    actual_k = min(k, sample_size)

    membership = np.zeros(
        (configuration_count, sample_size),
        dtype=bool
    )

    for index in range(configuration_count):
        selected = np.argsort(
            priority_ranks[index],
            kind="stable"
        )[:actual_k]

        membership[index, selected] = True

    return membership


def ndcg_at_k_from_ranks(
    predicted_ranks,
    reference_ranks,
    k=3
):
    """
    Calculate NDCG using another configuration's ranking as relevance.

    This is a pairwise ranking-agreement measure. It does not use
    ground-truth segmentation labels or verified quality scores.
    """

    sample_size = len(predicted_ranks)
    actual_k = min(k, sample_size)

    if sample_size == 0:
        return 1.0

    predicted_order = np.argsort(
        predicted_ranks,
        kind="stable"
    )

    relevance = np.maximum(
        sample_size - reference_ranks,
        0
    )

    gains = np.power(
        2.0,
        relevance
    ) - 1.0

    discounts = 1.0 / np.log2(
        np.arange(sample_size) + 2.0
    )

    dcg = np.sum(
        gains[predicted_order[:actual_k]]
        * discounts[:actual_k]
    )

    ideal_gains = np.sort(gains)[::-1]

    ideal_dcg = np.sum(
        ideal_gains[:actual_k]
        * discounts[:actual_k]
    )

    if ideal_dcg <= 0:
        return 1.0

    return float(dcg / ideal_dcg)


def calculate_pairwise_ranking_metrics(
    first_ranks,
    second_ranks,
    sample_size
):
    """Calculate Kendall, symmetric NDCG and rank displacement."""

    tau_result = kendalltau(
        first_ranks,
        second_ranks,
        variant="b"
    )

    kendall_value = tau_result.statistic

    if not np.isfinite(kendall_value):
        kendall_value = 0.0

    ndcg_forward = ndcg_at_k_from_ranks(
        first_ranks,
        second_ranks,
        k=TOP_K
    )

    ndcg_reverse = ndcg_at_k_from_ranks(
        second_ranks,
        first_ranks,
        k=TOP_K
    )

    symmetric_ndcg = (
        ndcg_forward + ndcg_reverse
    ) / 2.0

    mean_displacement = np.mean(
        np.abs(first_ranks - second_ranks)
    )

    normalized_displacement = (
        mean_displacement / max(sample_size - 1, 1)
    )

    return (
        float(kendall_value),
        float(symmetric_ndcg),
        float(normalized_displacement),
    )


def evaluate_configuration_stability(
    score_matrix,
    configurations,
    sample_groups,
    baseline_index,
):
    """
    Compare configurations using within-tomogram ranking stability.

    Reports five metrics:
    - Spearman correlation
    - Kendall's Tau-b
    - Top-3 Jaccard
    - Symmetric pairwise NDCG@3
    - Normalized rank displacement

    Baseline metrics compare each configuration with the original
    baseline configuration.
    """

    configuration_count = len(configurations)

    if configuration_count < 2:
        raise ValueError(
            "At least two configurations are required."
        )

    correlation_sum = np.zeros(
        (configuration_count, configuration_count),
        dtype=np.float64
    )

    top3_overlap_sum = np.zeros_like(correlation_sum)
    top1_overlap_sum = np.zeros_like(correlation_sum)

    kendall_sum = np.zeros(
        configuration_count,
        dtype=np.float64
    )

    ndcg_sum = np.zeros(
        configuration_count,
        dtype=np.float64
    )

    displacement_sum = np.zeros(
        configuration_count,
        dtype=np.float64
    )

    baseline_correlation_sum = np.zeros(
        configuration_count,
        dtype=np.float64
    )

    baseline_top3_sum = np.zeros(
        configuration_count,
        dtype=np.float64
    )

    baseline_top1_sum = np.zeros(
        configuration_count,
        dtype=np.float64
    )

    baseline_kendall_sum = np.zeros(
        configuration_count,
        dtype=np.float64
    )

    baseline_ndcg_sum = np.zeros(
        configuration_count,
        dtype=np.float64
    )

    baseline_displacement_sum = np.zeros(
        configuration_count,
        dtype=np.float64
    )

    for sample_number, indices in enumerate(
        sample_groups,
        start=1
    ):

        sample_scores = score_matrix[:, indices]
        sample_size = sample_scores.shape[1]

        if sample_size < 2:
            raise ValueError(
                "Each tomogram must contain at least two predictions."
            )

        # Average ranks preserve ties for correlation calculations.
        rank_matrix = pd.DataFrame(
            sample_scores
        ).rank(
            axis=1,
            method="average",
            ascending=True
        ).to_numpy(dtype=np.float64)

        correlation_matrix = np.corrcoef(rank_matrix)

        correlation_matrix = np.nan_to_num(
            correlation_matrix,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        # Remove self-comparisons from pairwise averages.
        np.fill_diagonal(
            correlation_matrix,
            0.0
        )

        correlation_sum += correlation_matrix

        # High review-risk scores receive priority rank 1.
        priority_ranks = pd.DataFrame(
            -sample_scores
        ).rank(
            axis=1,
            method="average",
            ascending=True
        ).to_numpy(dtype=np.float64)

        # Select exactly three predictions, resolving ties stably.
        top3_matrix = calculate_top_k_membership(
            priority_ranks,
            k=TOP_K
        )

        top1_matrix = calculate_top_k_membership(
            priority_ranks,
            k=1
        )

        jaccard3 = calculate_jaccard_matrix(
            top3_matrix
        )

        jaccard1 = calculate_jaccard_matrix(
            top1_matrix
        )

        top3_overlap_sum += jaccard3
        top1_overlap_sum += jaccard1

        # Baseline agreement for the existing metrics.
        baseline_correlation_sum += (
            correlation_matrix[:, baseline_index]
        )

        baseline_top3_sum += (
            jaccard3[:, baseline_index]
        )

        baseline_top1_sum += (
            jaccard1[:, baseline_index]
        )

        baseline_ranks = priority_ranks[baseline_index]

        # Calculate all pairwise ranking metrics.
        for first in range(configuration_count):

            for second in range(
                first + 1,
                configuration_count
            ):

                first_ranks = priority_ranks[first]
                second_ranks = priority_ranks[second]

                (
                    tau,
                    pair_ndcg,
                    normalized_displacement,
                ) = calculate_pairwise_ranking_metrics(
                    first_ranks,
                    second_ranks,
                    sample_size
                )

                # Each pair contributes once to each configuration.
                kendall_sum[first] += tau
                kendall_sum[second] += tau

                ndcg_sum[first] += pair_ndcg
                ndcg_sum[second] += pair_ndcg

                displacement_sum[first] += (
                    normalized_displacement
                )

                displacement_sum[second] += (
                    normalized_displacement
                )

        # Calculate agreement against the original baseline.
        for index in range(configuration_count):

            if index == baseline_index:
                baseline_kendall_sum[index] += 1.0
                baseline_ndcg_sum[index] += 1.0
                baseline_displacement_sum[index] += 0.0
                continue

            (
                baseline_tau,
                baseline_ndcg,
                baseline_displacement,
            ) = calculate_pairwise_ranking_metrics(
                priority_ranks[index],
                baseline_ranks,
                sample_size
            )

            baseline_kendall_sum[index] += baseline_tau
            baseline_ndcg_sum[index] += baseline_ndcg

            baseline_displacement_sum[index] += (
                baseline_displacement
            )

        if sample_number % 10 == 0:
            print(
                f"Stability evaluated for "
                f"{sample_number}/{len(sample_groups)} samples."
            )

    sample_count = len(sample_groups)

    pair_count = configuration_count - 1

    denominator = sample_count * pair_count

    mean_correlation = (
        correlation_sum / sample_count
    )

    mean_top3_overlap = (
        top3_overlap_sum / sample_count
    )

    mean_top1_overlap = (
        top1_overlap_sum / sample_count
    )

    baseline_correlation = (
        baseline_correlation_sum / sample_count
    )

    baseline_top3_overlap = (
        baseline_top3_sum / sample_count
    )

    baseline_top1_overlap = (
        baseline_top1_sum / sample_count
    )

    # The baseline compared with itself has perfect agreement.
    baseline_correlation[baseline_index] = 1.0
    baseline_top3_overlap[baseline_index] = 1.0
    baseline_top1_overlap[baseline_index] = 1.0

    metrics = []

    for index, config in enumerate(configurations):

        metrics.append({
            "config_id": config["config_id"],
            "n_estimators": config["n_estimators"],
            "max_samples": str(config["max_samples"]),
            "effective_max_samples": config["effective_max_samples"],
            "max_features": config["max_features"],
            "bootstrap": config["bootstrap"],
            "random_state": config["random_state"],

            "mean_pairwise_spearman": float(
                mean_correlation[index].sum() / pair_count
            ),

            "mean_pairwise_kendall_tau": float(
                kendall_sum[index] / denominator
            ),

            "mean_pairwise_top3_jaccard": float(
                mean_top3_overlap[index].sum() / pair_count
            ),

            "mean_pairwise_ndcg_at_3": float(
                ndcg_sum[index] / denominator
            ),

            "mean_pairwise_normalized_rank_displacement": float(
                displacement_sum[index] / denominator
            ),

            "mean_pairwise_top1_jaccard": float(
                mean_top1_overlap[index].sum() / pair_count
            ),

            "baseline_spearman": float(
                baseline_correlation[index]
            ),

            "baseline_kendall_tau": float(
                baseline_kendall_sum[index] / sample_count
            ),

            "baseline_top3_jaccard": float(
                baseline_top3_overlap[index]
            ),

            "baseline_ndcg_at_3": float(
                baseline_ndcg_sum[index] / sample_count
            ),

            "baseline_normalized_rank_displacement": float(
                baseline_displacement_sum[index] / sample_count
            ),

            "baseline_top1_jaccard": float(
                baseline_top1_overlap[index]
            ),

            "is_original_baseline": index == baseline_index,
        })

    metrics_dataframe = pd.DataFrame(metrics)

    # Preserve the original selection rule so that adding reporting
    # metrics does not silently change the selected model configuration.
    metrics_dataframe = metrics_dataframe.sort_values(
        by=[
            "mean_pairwise_spearman",
            "mean_pairwise_top3_jaccard",
            "baseline_spearman",
        ],
        ascending=False
    ).reset_index(drop=True)

    return metrics_dataframe


def run_hyperparameter_experiments(
    dataset_name,
    dataframe,
    feature_data,
):
    """Run the full Isolation Forest hyperparameter experiment."""

    print_section(
        f"HYPERPARAMETER EXPERIMENTS: {dataset_name.upper()}"
    )

    isolation_feature_data = feature_data.drop(
        columns=[DISAGREEMENT_COLUMN]
    )

    if isolation_feature_data.shape[1] < 2:
        raise ValueError(
            "Isolation Forest requires at least two features."
        )

    model_features = isolation_feature_data.to_numpy(
        dtype=np.float64
    )

    robust_scores = calculate_robust_feature_anomaly(
        feature_data
    )

    disagreement_scores = calculate_disagreement_score(
        dataframe
    )

    configurations = build_experiment_configurations(
        len(dataframe)
    )

    baseline_index = find_baseline_configuration(
        configurations
    )

    experiment_count = len(configurations)

    print(
        f"Isolation Forest features: "
        f"{isolation_feature_data.shape[1]}"
    )

    unique_sample_sizes = {
        config["effective_max_samples"]
        for config in configurations
    }

    print(
        f"Unique max_samples settings: "
        f"{len(unique_sample_sizes)}"
    )

    print(
        f"Configurations to run: {experiment_count}"
    )

    print(
        f"Baseline configuration: "
        f"{configurations[baseline_index]['config_id']}"
    )

    score_results = []

    start_time = time.perf_counter()

    for experiment_number, model_config in enumerate(
        configurations,
        start=1
    ):

        model, isolation_scores = fit_isolation_forest(
            model_features,
            model_config
        )

        combined_scores = calculate_combined_risk(
            isolation_scores,
            robust_scores,
            disagreement_scores
        )

        score_results.append(combined_scores)

        del model
        del isolation_scores
        del combined_scores

        if (
            experiment_number % 20 == 0
            or experiment_number == experiment_count
        ):

            elapsed = (
                time.perf_counter() - start_time
            )

            print(
                f"Completed {experiment_number}/"
                f"{experiment_count} configurations "
                f"({elapsed:.1f} seconds)."
            )

        if experiment_number % 50 == 0:
            gc.collect()

    score_matrix = np.vstack(score_results)

    print("\nAll configurations fitted successfully.")

    print("\nEvaluating within-tomogram ranking stability...")

    sample_groups = build_sample_groups(dataframe)

    metrics_dataframe = evaluate_configuration_stability(
        score_matrix,
        configurations,
        sample_groups,
        baseline_index
    )

    experiment_directory = (
        OUTPUT_DIRECTORY / dataset_name
    )

    experiment_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    experiment_path = (
        experiment_directory / "hyperparameter_experiments.csv"
    )

    metrics_dataframe.to_csv(
        experiment_path,
        index=False
    )

    best_config_id = metrics_dataframe.iloc[0]["config_id"]

    selected_config = next(
        config
        for config in configurations
        if config["config_id"] == best_config_id
    )

    selected_original_index = next(
        index
        for index, config in enumerate(configurations)
        if config["config_id"] == best_config_id
    )

    selected_scores = score_matrix[
        selected_original_index
    ]

    selection_report = {
        "dataset": dataset_name,
        "experiment_count": experiment_count,
        "sample_count": len(sample_groups),
        "prediction_count": len(dataframe),
        "baseline_config": BASELINE_CONFIG,
        "selected_config": {
            key: value
            for key, value in selected_config.items()
            if key not in {
                "config_id",
                "effective_max_samples",
            }
        },
        "selected_config_id": best_config_id,
        "selection_method": (
            "Highest mean pairwise within-tomogram Spearman "
            "ranking correlation, with top-three Jaccard "
            "agreement and baseline Spearman agreement as tie-breakers. "
            "Kendall's Tau, symmetric NDCG@3 and normalized rank "
            "displacement are additionally reported as stability "
            "diagnostics and do not alter the existing selection rule."
        ),
        "selected_config_metrics": (
            metrics_dataframe.iloc[0].to_dict()
        ),
        "ground_truth_used": False,
        "reference_masks_loaded": False,
        "quality_labels_used": False,
        "interpretation_warning": (
            "The selected configuration is the most central and "
            "stable under the specified selection rule among the "
            "tested configurations. This does not establish "
            "segmentation accuracy."
        ),
    }

    selection_path = (
        experiment_directory / "selected_configuration.json"
    )

    with open(
        selection_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            selection_report,
            file,
            indent=4,
            default=str
        )

    selected_metrics = metrics_dataframe.iloc[0]

    print("\nSelected configuration:")
    print(json.dumps(
        selection_report["selected_config"],
        indent=4
    ))

    print("\nSelected configuration stability metrics:")

    for metric in [
        "mean_pairwise_spearman",
        "mean_pairwise_kendall_tau",
        "mean_pairwise_top3_jaccard",
        "mean_pairwise_ndcg_at_3",
        "mean_pairwise_normalized_rank_displacement",
    ]:
        print(
            f"{metric}: "
            f"{selected_metrics[metric]:.4f}"
        )

    print(f"\nExperiment report: {experiment_path}")
    print(f"Selection report: {selection_path}")

    return (
        selected_config,
        selected_scores,
        robust_scores,
        disagreement_scores,
        metrics_dataframe,
        selection_report,
        isolation_feature_data,
    )


def save_final_assessment(
    dataset_name,
    dataframe,
    feature_data,
    selected_config,
    selected_scores,
    robust_scores,
    disagreement_scores,
    constant_features,
):
    """Save final assessment using the selected stable configuration."""

    print_section(
        f"SAVING FINAL ASSESSMENT: {dataset_name.upper()}"
    )

    isolation_feature_data = feature_data.drop(
        columns=[DISAGREEMENT_COLUMN]
    )

    model_features = isolation_feature_data.to_numpy(
        dtype=np.float64
    )

    model, verified_scores = fit_isolation_forest(
        model_features,
        selected_config
    )

    verified_combined_scores = calculate_combined_risk(
        verified_scores,
        robust_scores,
        disagreement_scores
    )

    if not np.allclose(
        selected_scores,
        verified_combined_scores,
        atol=1e-10
    ):
        maximum_difference = float(
            np.max(
                np.abs(
                    selected_scores - verified_combined_scores
                )
            )
        )

        raise RuntimeError(
            "The selected configuration did not reproduce "
            "its combined experiment scores. "
            f"Maximum difference: {maximum_difference:.12g}"
        )

    combined_scores = verified_combined_scores

    results = dataframe.copy()

    results["isolation_forest_risk"] = (
        verified_scores * 100.0
    )

    results["robust_feature_risk"] = (
        robust_scores * 100.0
    )

    results["prediction_disagreement_risk"] = (
        disagreement_scores * 100.0
    )

    results["combined_review_risk"] = combined_scores

    results = rank_predictions(results)

    output_directory = (
        OUTPUT_DIRECTORY / dataset_name
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    results_path = (
        output_directory / "unsupervised_assessment.csv"
    )

    model_path = (
        output_directory / "isolation_forest.joblib"
    )

    results.to_csv(
        results_path,
        index=False
    )

    model_package = {
        "model": model,
        "feature_columns": isolation_feature_data.columns.tolist(),
        "model_config": {
            key: value
            for key, value in selected_config.items()
            if key not in {
                "config_id",
                "effective_max_samples",
            }
        },
        "score_weights": SCORE_WEIGHTS,
        "dataset": dataset_name,
        "selection_method": (
            "Unsupervised ranking stability and configuration agreement."
        ),
        "ground_truth_used": False,
    }

    joblib.dump(
        model_package,
        model_path
    )

    sample_count = results["sample_id"].nunique()

    summary = {
        "dataset": dataset_name,
        "prediction_records": len(results),
        "sample_count": int(sample_count),
        "feature_count": int(feature_data.shape[1]),
        "isolation_forest_feature_count": int(
            isolation_feature_data.shape[1]
        ),
        "feature_columns": feature_data.columns.tolist(),
        "excluded_constant_features": constant_features,
        "model": "IsolationForest",
        "selected_model_config": model_package["model_config"],
        "score_weights": SCORE_WEIGHTS,
        "ground_truth_used": False,
        "reference_masks_loaded": False,
        "prediction_masks_loaded": False,
        "quality_labels_used": False,
        "ranking_method": "Within-sample estimated review risk",
        "score_interpretation": (
            "Higher scores indicate greater estimated review risk. "
            "They do not establish segmentation inaccuracy."
        ),
        "mean_review_risk": float(
            results["combined_review_risk"].mean()
        ),
        "minimum_review_risk": float(
            results["combined_review_risk"].min()
        ),
        "maximum_review_risk": float(
            results["combined_review_risk"].max()
        ),
        "results_csv": str(results_path),
        "model_file": str(model_path),
    }

    summary_path = (
        output_directory / "model_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            default=str
        )

    print(f"Predictions assessed: {len(results)}")
    print(f"Samples assessed: {sample_count}")
    print(f"Results: {results_path}")
    print(f"Model: {model_path}")

    return summary, results


def process_dataset(dataset_name, config):
    """Run experiments and final assessment for one dataset."""

    print_section(
        f"UNSUPERVISED ASSESSMENT: {dataset_name.upper()}"
    )

    dataframe = load_feature_data(
        dataset_name,
        config
    )

    feature_data, constant_features = (
        select_model_features(dataframe)
    )

    print(f"Features used: {feature_data.shape[1]}")

    (
        selected_config,
        selected_scores,
        robust_scores,
        disagreement_scores,
        metrics_dataframe,
        selection_report,
        isolation_feature_data,
    ) = run_hyperparameter_experiments(
        dataset_name,
        dataframe,
        feature_data
    )

    summary, results = save_final_assessment(
        dataset_name,
        dataframe,
        feature_data,
        selected_config,
        selected_scores,
        robust_scores,
        disagreement_scores,
        constant_features,
    )

    summary["hyperparameter_experiment_count"] = len(
        metrics_dataframe
    )

    summary["selected_configuration"] = (
        selection_report["selected_config"]
    )

    summary["experiment_results"] = str(
        OUTPUT_DIRECTORY
        / dataset_name
        / "hyperparameter_experiments.csv"
    )

    summary["selection_report"] = str(
        OUTPUT_DIRECTORY
        / dataset_name
        / "selected_configuration.json"
    )

    return summary, results


def main():
    """Run the complete model comparison and assessment pipeline."""

    print_section(
        "MICROSCOPY UNSUPERVISED QUALITY ASSESSMENT"
    )

    print("Hyperparameter search enabled.")
    print("Ground-truth annotations are not used.")
    print("Reference masks are not loaded.")
    print("Prediction masks are not loaded.")
    print("Original feature tables will not be modified.")

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    all_summaries = []
    all_results = []

    for dataset_name, config in DATASETS.items():

        summary, results = process_dataset(
            dataset_name,
            config
        )

        all_summaries.append(summary)
        all_results.append(results)

        gc.collect()

    combined_results = pd.concat(
        all_results,
        ignore_index=True
    )

    combined_path = (
        OUTPUT_DIRECTORY / "all_dataset_assessments.csv"
    )

    combined_results.to_csv(
        combined_path,
        index=False
    )

    overall_summary = {
        "total_prediction_records": len(combined_results),
        "datasets_processed": [
            summary["dataset"]
            for summary in all_summaries
        ],
        "dataset_summaries": all_summaries,
        "hyperparameter_search": HYPERPARAMETER_GRID,
        "score_weights": SCORE_WEIGHTS,
        "selection_method": (
            "Within-tomogram ranking stability and configuration agreement. "
            "The existing selection rule uses Spearman correlation, "
            "Top-3 Jaccard and baseline Spearman as tie-breakers. "
            "Kendall's Tau, symmetric NDCG@3 and normalized rank "
            "displacement are additionally reported."
        ),
        "ranking_stability_metrics": [
            "mean_pairwise_spearman",
            "mean_pairwise_kendall_tau",
            "mean_pairwise_top3_jaccard",
            "mean_pairwise_ndcg_at_3",
            "mean_pairwise_normalized_rank_displacement",
        ],
        "ground_truth_used": False,
        "reference_masks_loaded": False,
        "prediction_masks_loaded": False,
        "quality_labels_used": False,
        "combined_results": str(combined_path),
        "interpretation_warning": (
            "These are unsupervised review-risk estimates, "
            "not verified segmentation quality or accuracy. "
            "Configuration stability does not establish correctness. "
            "NDCG is calculated using another configuration's ranking "
            "as relevance and is not ground-truth-based."
        ),
    }

    summary_path = (
        OUTPUT_DIRECTORY / "overall_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            overall_summary,
            file,
            indent=4,
            default=str
        )

    print_section(
        "UNSUPERVISED ASSESSMENT COMPLETED"
    )

    print(
        f"Total predictions: {len(combined_results)}"
    )

    print(
        f"Datasets processed: {len(all_summaries)}"
    )

    print(
        f"Combined results: {combined_path}"
    )

    print(
        f"Overall summary: {summary_path}"
    )

    print("\nGround truth used: No")
    print("Reference masks loaded: No")
    print("Prediction masks loaded: No")
    print("Quality labels used: No")
    print("\nPrevious assessment CSVs and model files were overwritten.")


if __name__ == "__main__":
    main()
