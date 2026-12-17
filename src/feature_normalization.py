
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "feature_extraction"
    / "prediction_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "feature_normalization"
)

DATASETS = ["cryoet", "placenta"]

FEATURE_COLUMNS = [
    "foreground_fraction",
    "mean_slice_foreground_fraction",
    "std_slice_foreground_fraction",
    "slice_foreground_fraction_cv",
    "adjacent_slice_iou_mean",
    "sampled_slice_component_count_mean",
    "sampled_slice_component_count_std",
    "median_component_size_mean",
    "largest_component_size_mean",
    "boundary_gradient_mean",
    "boundary_gradient_ratio_mean",
    "foreground_intensity_mean",
    "foreground_intensity_std_mean",
    "foreground_background_contrast_mean",
    "regional_occupancy_std",
    "inter_prediction_disagreement",
]

IDENTIFIER_COLUMNS = [
    "dataset",
    "sample_id",
    "prediction_file",
]

METADATA_COLUMNS = [
    "sampled_slices",
    "total_slices",
]


def load_feature_data():
    """Load and validate the extracted prediction features."""

    print("\nLoading extracted feature data...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Feature CSV not found: {INPUT_FILE}"
        )

    dataframe = pd.read_csv(INPUT_FILE)

    required_columns = (
        IDENTIFIER_COLUMNS
        + METADATA_COLUMNS
        + FEATURE_COLUMNS
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if dataframe.empty:
        raise ValueError("Feature CSV is empty.")

    if dataframe[IDENTIFIER_COLUMNS].isnull().any().any():
        raise ValueError(
            "Missing dataset or prediction identifiers detected."
        )

    for column in FEATURE_COLUMNS:
        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

    if dataframe[FEATURE_COLUMNS].isnull().any().any():
        raise ValueError(
            "Missing or non-numeric feature values detected."
        )

    if not np.isfinite(
        dataframe[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError(
            "Infinite feature values detected."
        )

    unexpected_datasets = (
        set(dataframe["dataset"].unique())
        - set(DATASETS)
    )

    if unexpected_datasets:
        raise ValueError(
            f"Unexpected datasets found: {unexpected_datasets}"
        )

    print(f"Loaded records: {len(dataframe)}")

    for dataset_name in DATASETS:
        count = int(
            (dataframe["dataset"] == dataset_name).sum()
        )
        print(f"{dataset_name}: {count} records")

    return dataframe


def audit_features(dataframe):
    """Check feature redundancy and distributions before scaling."""

    print("\nChecking feature redundancy...")

    audit_results = {}

    for dataset_name in DATASETS:
        dataset_df = dataframe[
            dataframe["dataset"] == dataset_name
        ]

        dataset_features = dataset_df[FEATURE_COLUMNS]

        correlation_matrix = dataset_features.corr(
            method="spearman"
        )

        correlation_pairs = []

        for i, feature_a in enumerate(FEATURE_COLUMNS):
            for feature_b in FEATURE_COLUMNS[i + 1:]:
                correlation = correlation_matrix.loc[
                    feature_a,
                    feature_b,
                ]

                if pd.notna(correlation) and abs(correlation) >= 0.9:
                    correlation_pairs.append({
                        "feature_a": feature_a,
                        "feature_b": feature_b,
                        "spearman_correlation": float(correlation),
                    })

        constant_features = [
            column
            for column in FEATURE_COLUMNS
            if dataset_features[column].nunique() <= 1
        ]

        audit_results[dataset_name] = {
            "record_count": len(dataset_df),
            "constant_features": constant_features,
            "high_correlation_pairs": correlation_pairs,
        }

        dataset_output = OUTPUT_DIR / dataset_name
        dataset_output.mkdir(
            parents=True,
            exist_ok=True,
        )

        correlation_matrix.to_csv(
            dataset_output / "correlation_matrix.csv"
        )

        print(f"\n{dataset_name.upper()}")
        print(
            "Highly correlated feature pairs:",
            len(correlation_pairs),
        )
        print(
            "Constant features:",
            constant_features if constant_features else "None",
        )

        for pair in correlation_pairs:
            print(
                f"  {pair['feature_a']} <-> "
                f"{pair['feature_b']}: "
                f"{pair['spearman_correlation']:.4f}"
            )

    return audit_results


def identify_exact_redundancy(dataframe):
    """Check whether mean slice foreground fraction duplicates volume fraction."""

    print("\nChecking mathematically redundant features...")

    feature_to_check = "mean_slice_foreground_fraction"
    reference_feature = "foreground_fraction"

    differences = {}

    for dataset_name in DATASETS:
        dataset_df = dataframe[
            dataframe["dataset"] == dataset_name
        ]

        difference = np.abs(
            dataset_df[feature_to_check].to_numpy()
            - dataset_df[reference_feature].to_numpy()
        )

        maximum_difference = float(difference.max())

        differences[dataset_name] = {
            "maximum_absolute_difference": maximum_difference,
            "equivalent_within_tolerance": bool(
                np.allclose(
                    dataset_df[feature_to_check],
                    dataset_df[reference_feature],
                    rtol=1e-6,
                    atol=1e-8,
                )
            ),
        }

        print(
            f"{dataset_name}: maximum difference = "
            f"{maximum_difference:.10f}"
        )

    all_equivalent = all(
        result["equivalent_within_tolerance"]
        for result in differences.values()
    )

    dropped_features = []

    if all_equivalent:
        dropped_features.append(feature_to_check)
        print(
            f"Confirmed redundant: {feature_to_check}. "
            "It will be excluded from normalized model features."
        )
    else:
        print(
            "The two features are not equivalent in every dataset. "
            "Both will be retained."
        )

    return dropped_features, differences


def normalize_dataset(dataset_df, dataset_name, dropped_features):
    """Apply robust scaling to one dataset independently."""

    print(f"\nNormalizing {dataset_name.upper()} features...")

    dataset_output = OUTPUT_DIR / dataset_name
    dataset_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    features_to_scale = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in dropped_features
    ]

    original_features = dataset_df[
        features_to_scale
    ].copy()

    scaler = RobustScaler(
        with_centering=True,
        with_scaling=True,
        quantile_range=(25.0, 75.0),
    )

    normalized_values = scaler.fit_transform(
        original_features
    )

    normalized_dataframe = dataset_df[
        IDENTIFIER_COLUMNS + METADATA_COLUMNS
    ].copy()

    for index, feature in enumerate(features_to_scale):
        normalized_dataframe[feature] = (
            normalized_values[:, index]
        )

    output_file = (
        dataset_output / "normalized_features.csv"
    )

    normalized_dataframe.to_csv(
        output_file,
        index=False,
    )

    parameters = {
        "dataset": dataset_name,
        "record_count": len(dataset_df),
        "scaling_method": "RobustScaler",
        "quantile_range": [25.0, 75.0],
        "features_used": features_to_scale,
        "excluded_redundant_features": dropped_features,
        "center_median": {
            feature: float(scaler.center_[index])
            for index, feature in enumerate(features_to_scale)
        },
        "scale_iqr": {
            feature: float(scaler.scale_[index])
            for index, feature in enumerate(features_to_scale)
        },
        "ground_truth_used": False,
        "reference_masks_loaded": False,
    }

    parameter_file = (
        dataset_output / "normalization_parameters.json"
    )

    with open(parameter_file, "w") as file:
        json.dump(
            parameters,
            file,
            indent=4,
        )

    print(f"Normalized CSV saved: {output_file}")
    print(f"Parameters saved: {parameter_file}")

    return {
        "record_count": len(dataset_df),
        "feature_count": len(features_to_scale),
        "output_file": str(output_file),
        "parameter_file": str(parameter_file),
    }


def validate_normalized_data(dataset_name):
    """Check normalized feature output for invalid values."""

    output_file = (
        OUTPUT_DIR
        / dataset_name
        / "normalized_features.csv"
    )

    normalized_df = pd.read_csv(output_file)

    with open(
        OUTPUT_DIR
        / dataset_name
        / "normalization_parameters.json",
        "r",
    ) as file:
        parameters = json.load(file)

    features = parameters["features_used"]

    values = normalized_df[features].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(values).all():
        raise ValueError(
            f"Invalid normalized values found in {dataset_name}."
        )

    if normalized_df.empty:
        raise ValueError(
            f"Normalized output is empty for {dataset_name}."
        )

    print(
        f"{dataset_name}: normalized data validation passed."
    )

    return True


def main():
    """Run feature auditing and dataset-specific normalization."""

    print("\n" + "=" * 70)
    print("MICROSCOPY FEATURE NORMALIZATION")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe = load_feature_data()

    audit_results = audit_features(dataframe)

    dropped_features, redundancy_results = (
        identify_exact_redundancy(dataframe)
    )

    normalization_results = {}

    for dataset_name in DATASETS:
        dataset_df = dataframe[
            dataframe["dataset"] == dataset_name
        ].copy()

        if dataset_df.empty:
            raise ValueError(
                f"No records available for {dataset_name}."
            )

        normalization_results[dataset_name] = (
            normalize_dataset(
                dataset_df,
                dataset_name,
                dropped_features,
            )
        )

        validate_normalized_data(dataset_name)

    summary = {
        "total_records": len(dataframe),
        "datasets": normalization_results,
        "feature_audit": audit_results,
        "redundancy_check": redundancy_results,
        "excluded_features": dropped_features,
        "scaling_method": "RobustScaler",
        "ground_truth_used": False,
        "reference_masks_loaded": False,
        "prediction_masks_loaded": False,
        "original_feature_csv_modified": False,
        "interpretation_warning": (
            "Feature scaling does not indicate segmentation quality. "
            "It only places numerical features on comparable scales."
        ),
    }

    summary_file = (
        OUTPUT_DIR / "normalization_summary.json"
    )

    with open(summary_file, "w") as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 70)
    print("FEATURE NORMALIZATION COMPLETED")
    print("=" * 70)

    print(f"Total records: {len(dataframe)}")
    print(f"Excluded redundant features: {dropped_features}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Summary: {summary_file}")
    print("Ground truth used: No")
    print("Reference masks loaded: No")
    print("Prediction masks modified: No")
    print("Original feature CSV modified: No")


if __name__ == "__main__":
    main()
