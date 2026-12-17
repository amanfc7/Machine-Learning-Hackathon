
"""
Validate extracted microscopy segmentation features.

This script reads the existing prediction feature CSV and performs
ground-truth-independent statistical checks.

It does not load microscopy TIFF files, prediction masks, or reference
annotations. It does not modify the input CSV.

The analysis is performed separately for CryoET and placenta because
their image characteristics and feature distributions differ.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

try:
    import torch

    CUDA_AVAILABLE = torch.cuda.is_available()
    if CUDA_AVAILABLE:
        DEVICE_NAME = torch.cuda.get_device_name(0)
    else:
        DEVICE_NAME = "CPU"
except ImportError:
    torch = None
    CUDA_AVAILABLE = False
    DEVICE_NAME = "CPU (PyTorch unavailable)"


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = (
    PROJECT_ROOT
    / "results"
    / "feature_extraction"
    / "prediction_features.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "feature_validation"
PLOT_DIR = OUTPUT_DIR / "plots"

EXPECTED_RECORDS = {
    "cryoet": 376,
    "placenta": 200,
}

IDENTIFIER_COLUMNS = [
    "dataset",
    "sample_id",
    "prediction_file",
]

METADATA_COLUMNS = [
    "sampled_slices",
    "total_slices",
]

OUTLIER_Z_THRESHOLD = 3.5
CORRELATION_THRESHOLD = 0.90


def print_section(title):
    """Print a clearly separated processing section."""

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def prepare_output_directories():
    """Create the output directories if they do not already exist."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)


def load_feature_data():
    """Load and validate the existing feature extraction CSV."""

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Feature CSV was not found: {INPUT_CSV}"
        )

    print(f"Reading feature CSV: {INPUT_CSV}")

    dataframe = pd.read_csv(INPUT_CSV)

    if dataframe.empty:
        raise ValueError("The feature CSV contains no records.")

    # Remove an automatically saved pandas index only when it is
    # clearly a sequential row-number column.
    unnamed_columns = [
        column
        for column in dataframe.columns
        if str(column).startswith("Unnamed:")
    ]

    for column in unnamed_columns:
        values = pd.to_numeric(dataframe[column], errors="coerce")

        expected_zero_index = np.arange(len(dataframe))
        expected_one_index = np.arange(1, len(dataframe) + 1)

        if (
            values.notna().all()
            and (
                np.array_equal(values.to_numpy(), expected_zero_index)
                or np.array_equal(values.to_numpy(), expected_one_index)
            )
        ):
            dataframe = dataframe.drop(columns=[column])
            print(f"Removed sequential CSV index column: {column}")

    required_columns = IDENTIFIER_COLUMNS + METADATA_COLUMNS

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}"
        )

    dataframe["dataset"] = (
        dataframe["dataset"].astype(str).str.strip().str.lower()
    )

    dataframe["sample_id"] = dataframe["sample_id"].astype(str)
    dataframe["prediction_file"] = (
        dataframe["prediction_file"].astype(str)
    )

    print(f"Loaded records: {len(dataframe)}")
    print(f"Columns: {len(dataframe.columns)}")

    return dataframe


def identify_feature_columns(dataframe):
    """Identify numeric feature columns, excluding slice-count metadata."""

    excluded_columns = (
        IDENTIFIER_COLUMNS + METADATA_COLUMNS
    )

    numeric_columns = dataframe.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    feature_columns = [
        column
        for column in numeric_columns
        if column not in excluded_columns
    ]

    if not feature_columns:
        raise ValueError("No numeric feature columns were found.")

    return feature_columns


def check_record_integrity(dataframe):
    """Check record counts, duplicate predictions, and identifiers."""

    print_section("RECORD INTEGRITY CHECK")

    results = {
        "total_records": int(len(dataframe)),
        "duplicate_prediction_records": int(
            dataframe.duplicated(
                subset=["dataset", "sample_id", "prediction_file"]
            ).sum()
        ),
        "missing_identifiers": {},
        "dataset_record_counts": {},
        "unexpected_datasets": [],
    }

    for column in IDENTIFIER_COLUMNS:
        results["missing_identifiers"][column] = int(
            dataframe[column].isna().sum()
            + dataframe[column].astype(str).str.strip().eq("").sum()
        )

    dataset_counts = dataframe["dataset"].value_counts()

    for dataset, expected_count in EXPECTED_RECORDS.items():
        actual_count = int(dataset_counts.get(dataset, 0))

        results["dataset_record_counts"][dataset] = {
            "actual": actual_count,
            "expected": expected_count,
            "matches_expected": actual_count == expected_count,
        }

    results["unexpected_datasets"] = sorted(
        set(dataframe["dataset"].unique())
        - set(EXPECTED_RECORDS)
    )

    print(f"Total records: {results['total_records']}")
    print(
        "Duplicate prediction records: "
        f"{results['duplicate_prediction_records']}"
    )

    for dataset, details in results["dataset_record_counts"].items():
        print(
            f"{dataset}: {details['actual']} records "
            f"(expected {details['expected']})"
        )

    if results["duplicate_prediction_records"] > 0:
        warnings.warn("Duplicate prediction records were detected.")

    return results


def check_missing_and_infinite_values(dataframe, feature_columns):
    """Count missing and infinite values without modifying the input."""

    print_section("MISSING AND INFINITE VALUE CHECK")

    numeric_data = dataframe[feature_columns].copy()

    missing_counts = numeric_data.isna().sum()

    infinite_counts = pd.Series(
        {
            column: int(
                np.isinf(
                    pd.to_numeric(
                        numeric_data[column],
                        errors="coerce"
                    ).dropna().to_numpy(dtype=np.float64)
                ).sum()
            )
            for column in feature_columns
        }
    )

    report = pd.DataFrame({
        "feature": feature_columns,
        "missing_count": [
            int(missing_counts[column])
            for column in feature_columns
        ],
        "infinite_count": [
            int(infinite_counts[column])
            for column in feature_columns
        ],
    })

    report["invalid_count"] = (
        report["missing_count"] + report["infinite_count"]
    )

    report.to_csv(
        OUTPUT_DIR / "missing_infinite_report.csv",
        index=False
    )

    print(report.to_string(index=False))

    return report


def calculate_feature_statistics(dataframe, feature_columns):
    """Calculate descriptive statistics separately for each dataset."""

    print_section("FEATURE DISTRIBUTION STATISTICS")

    records = []

    for dataset in sorted(dataframe["dataset"].unique()):
        subset = dataframe[dataframe["dataset"] == dataset]

        for feature in feature_columns:
            values = pd.to_numeric(
                subset[feature],
                errors="coerce"
            ).replace([np.inf, -np.inf], np.nan).dropna()

            if values.empty:
                records.append({
                    "dataset": dataset,
                    "feature": feature,
                    "valid_count": 0,
                    "missing_count": int(subset[feature].isna().sum()),
                    "mean": np.nan,
                    "std": np.nan,
                    "median": np.nan,
                    "minimum": np.nan,
                    "maximum": np.nan,
                    "q01": np.nan,
                    "q25": np.nan,
                    "q75": np.nan,
                    "q99": np.nan,
                    "iqr": np.nan,
                    "constant": True,
                })
                continue

            q01 = float(values.quantile(0.01))
            q25 = float(values.quantile(0.25))
            q75 = float(values.quantile(0.75))
            q99 = float(values.quantile(0.99))

            records.append({
                "dataset": dataset,
                "feature": feature,
                "valid_count": int(values.count()),
                "missing_count": int(subset[feature].isna().sum()),
                "mean": float(values.mean()),
                "std": float(values.std()),
                "median": float(values.median()),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "q01": q01,
                "q25": q25,
                "q75": q75,
                "q99": q99,
                "iqr": q75 - q25,
                "constant": bool(values.nunique() <= 1),
            })

    statistics = pd.DataFrame(records)

    statistics.to_csv(
        OUTPUT_DIR / "feature_statistics.csv",
        index=False
    )

    print(f"Statistics saved for {len(feature_columns)} features.")

    return statistics


def calculate_robust_outliers(dataframe, feature_columns):
    """
    Detect unusually extreme feature values using robust z-scores.

    This is a statistical screening method, not a quality label.
    An unusual value does not automatically mean a bad segmentation.
    """

    print_section("ROBUST OUTLIER SCREENING")

    flagged_records = []
    summary_records = []

    for dataset in sorted(dataframe["dataset"].unique()):
        subset = dataframe[dataframe["dataset"] == dataset]

        for feature in feature_columns:
            values = pd.to_numeric(
                subset[feature],
                errors="coerce"
            ).replace([np.inf, -np.inf], np.nan)

            valid = values.dropna()

            if valid.empty:
                continue

            median = float(valid.median())
            mad = float(np.median(np.abs(valid.to_numpy() - median)))

            if mad > 0:
                scale = 1.4826 * mad
            else:
                q25 = float(valid.quantile(0.25))
                q75 = float(valid.quantile(0.75))
                iqr = q75 - q25
                scale = iqr / 1.349 if iqr > 0 else 0.0

            if scale <= 0:
                summary_records.append({
                    "dataset": dataset,
                    "feature": feature,
                    "valid_count": int(valid.count()),
                    "outlier_count": 0,
                    "outlier_fraction": 0.0,
                    "method": "No variation; outlier score unavailable",
                })
                continue

            robust_z = (values - median) / scale
            outlier_mask = robust_z.abs() > OUTLIER_Z_THRESHOLD

            outlier_indices = subset.index[outlier_mask.fillna(False)]

            for index in outlier_indices:
                row = dataframe.loc[index]

                flagged_records.append({
                    "dataset": dataset,
                    "sample_id": row["sample_id"],
                    "prediction_file": row["prediction_file"],
                    "feature": feature,
                    "feature_value": float(row[feature]),
                    "robust_z_score": float(robust_z.loc[index]),
                    "absolute_robust_z_score": float(
                        abs(robust_z.loc[index])
                    ),
                })

            outlier_count = int(outlier_mask.sum())

            summary_records.append({
                "dataset": dataset,
                "feature": feature,
                "valid_count": int(valid.count()),
                "outlier_count": outlier_count,
                "outlier_fraction": (
                    outlier_count / len(valid)
                ),
                "method": "MAD; IQR fallback when MAD is zero",
            })

    flagged = pd.DataFrame(flagged_records)
    summary = pd.DataFrame(summary_records)

    flagged.to_csv(
        OUTPUT_DIR / "outlier_records.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "outlier_summary.csv",
        index=False
    )

    print(f"Flagged feature-value observations: {len(flagged)}")

    print(
        "Important: these are unusual statistical observations, "
        "not confirmed segmentation errors."
    )

    return flagged, summary


def calculate_correlations(dataframe, feature_columns):
    """Calculate feature correlations independently for each dataset."""

    print_section("FEATURE CORRELATION ANALYSIS")

    correlation_results = {}

    for dataset in sorted(dataframe["dataset"].unique()):
        subset = dataframe.loc[
            dataframe["dataset"] == dataset,
            feature_columns
        ].copy()

        subset = subset.replace([np.inf, -np.inf], np.nan)

        correlation = subset.corr(
            method="spearman",
            min_periods=5
        )

        correlation_results[dataset] = correlation

        correlation.to_csv(
            OUTPUT_DIR / f"{dataset}_correlation_matrix.csv"
        )

        highly_correlated = []

        for i, feature_a in enumerate(feature_columns):
            for feature_b in feature_columns[i + 1:]:
                value = correlation.loc[feature_a, feature_b]

                if (
                    pd.notna(value)
                    and abs(value) >= CORRELATION_THRESHOLD
                ):
                    highly_correlated.append({
                        "dataset": dataset,
                        "feature_a": feature_a,
                        "feature_b": feature_b,
                        "spearman_correlation": float(value),
                    })

        print(
            f"{dataset}: {len(highly_correlated)} feature pairs "
            f"have absolute Spearman correlation >= "
            f"{CORRELATION_THRESHOLD}"
        )

        plot_correlation_heatmap(correlation, dataset)

        correlation_results[dataset] = {
            "matrix": correlation,
            "highly_correlated": highly_correlated,
        }

    pairs = []

    for dataset, result in correlation_results.items():
        pairs.extend(result["highly_correlated"])

    pd.DataFrame(
        pairs,
        columns=[
            "dataset",
            "feature_a",
            "feature_b",
            "spearman_correlation",
        ]
    ).to_csv(
        OUTPUT_DIR / "highly_correlated_feature_pairs.csv",
        index=False
    )

    return correlation_results


def plot_correlation_heatmap(correlation, dataset):
    """Save a correlation heatmap for one dataset."""

    figure_size = max(10, len(correlation.columns) * 0.75)

    figure, axis = plt.subplots(
        figsize=(figure_size, figure_size)
    )

    image = axis.imshow(
        correlation.to_numpy(),
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    axis.set_xticks(range(len(correlation.columns)))
    axis.set_yticks(range(len(correlation.columns)))

    axis.set_xticklabels(
        correlation.columns,
        rotation=90,
        fontsize=8
    )

    axis.set_yticklabels(
        correlation.columns,
        fontsize=8
    )

    axis.set_title(
        f"{dataset.upper()} Feature Spearman Correlations"
    )

    figure.colorbar(
        image,
        ax=axis,
        label="Spearman correlation"
    )

    figure.tight_layout()

    figure.savefig(
        PLOT_DIR / f"{dataset}_correlation_heatmap.png",
        dpi=160
    )

    plt.close(figure)


def plot_feature_distributions(dataframe, feature_columns):
    """Save feature histograms separately for each dataset."""

    print_section("FEATURE DISTRIBUTION PLOTS")

    for dataset in sorted(dataframe["dataset"].unique()):
        subset = dataframe[dataframe["dataset"] == dataset]

        dataset_plot_dir = PLOT_DIR / dataset
        dataset_plot_dir.mkdir(parents=True, exist_ok=True)

        for feature in feature_columns:
            values = pd.to_numeric(
                subset[feature],
                errors="coerce"
            ).replace([np.inf, -np.inf], np.nan).dropna()

            if values.empty:
                continue

            figure, axis = plt.subplots(figsize=(8, 5))

            axis.hist(
                values.to_numpy(),
                bins=30,
                edgecolor="black"
            )

            axis.set_title(
                f"{dataset.upper()} - {feature}"
            )

            axis.set_xlabel(feature)
            axis.set_ylabel("Number of predictions")
            axis.grid(alpha=0.2)

            figure.tight_layout()

            figure.savefig(
                dataset_plot_dir / f"{feature}.png",
                dpi=140
            )

            plt.close(figure)

        print(
            f"Saved {len(feature_columns)} possible histograms "
            f"for {dataset}."
        )


def calculate_sample_statistics(dataframe, feature_columns):
    """
    Summarize prediction feature variation within each tomogram.

    This helps distinguish between variation across tomograms and
    variation among predictions for the same tomogram.
    """

    print_section("WITHIN-SAMPLE FEATURE VARIATION")

    records = []

    for (dataset, sample_id), subset in dataframe.groupby(
        ["dataset", "sample_id"]
    ):
        for feature in feature_columns:
            values = pd.to_numeric(
                subset[feature],
                errors="coerce"
            ).replace([np.inf, -np.inf], np.nan).dropna()

            records.append({
                "dataset": dataset,
                "sample_id": sample_id,
                "prediction_count": int(len(subset)),
                "feature": feature,
                "valid_count": int(len(values)),
                "mean": (
                    float(values.mean()) if len(values) else np.nan
                ),
                "std": (
                    float(values.std()) if len(values) > 1 else np.nan
                ),
                "minimum": (
                    float(values.min()) if len(values) else np.nan
                ),
                "maximum": (
                    float(values.max()) if len(values) else np.nan
                ),
            })

    sample_statistics = pd.DataFrame(records)

    sample_statistics.to_csv(
        OUTPUT_DIR / "within_sample_feature_statistics.csv",
        index=False
    )

    print(
        f"Saved within-sample statistics for "
        f"{dataframe.groupby(['dataset', 'sample_id']).ngroups} samples."
    )

    return sample_statistics


def create_validation_summary(
    dataframe,
    feature_columns,
    integrity_report,
    missing_report,
    statistics,
    outlier_summary,
    correlation_results,
):
    """Write a machine-readable summary of the validation results."""

    dataset_summaries = {}

    for dataset in sorted(dataframe["dataset"].unique()):
        dataset_statistics = statistics[
            statistics["dataset"] == dataset
        ]

        dataset_outliers = outlier_summary[
            outlier_summary["dataset"] == dataset
        ]

        correlation_data = correlation_results[dataset]

        dataset_summaries[dataset] = {
            "prediction_records": int(
                (dataframe["dataset"] == dataset).sum()
            ),
            "feature_count": int(len(feature_columns)),
            "constant_features": dataset_statistics.loc[
                dataset_statistics["constant"],
                "feature"
            ].tolist(),
            "feature_pairs_above_correlation_threshold": int(
                len(correlation_data["highly_correlated"])
            ),
            "outlier_observations": int(
                dataset_outliers["outlier_count"].sum()
            ),
        }

    summary = {
        "input_file": str(INPUT_CSV),
        "output_directory": str(OUTPUT_DIR),
        "total_records": int(len(dataframe)),
        "feature_count": int(len(feature_columns)),
        "feature_columns": feature_columns,
        "device_available": DEVICE_NAME,
        "analysis_device": (
            "CPU for tabular statistics and plotting"
        ),
        "cuda_available": bool(CUDA_AVAILABLE),
        "ground_truth_used": False,
        "reference_masks_loaded": False,
        "prediction_masks_loaded": False,
        "input_csv_modified": False,
        "outlier_method": (
            "Robust z-score using MAD, with IQR fallback"
        ),
        "outlier_threshold": OUTLIER_Z_THRESHOLD,
        "correlation_method": "Spearman",
        "correlation_threshold": CORRELATION_THRESHOLD,
        "integrity": integrity_report,
        "missing_and_infinite_values": (
            missing_report.to_dict(orient="records")
        ),
        "datasets": dataset_summaries,
        "interpretation_warning": (
            "Statistical outliers and correlations are diagnostic "
            "observations, not ground-truth quality labels. "
            "Unusual feature values do not automatically indicate "
            "poor segmentation."
        ),
    }

    output_path = OUTPUT_DIR / "validation_report.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False,
            default=str
        )

    print(f"Validation summary saved: {output_path}")


def main():
    """Run the complete feature validation workflow."""

    print_section("MICROSCOPY FEATURE VALIDATION")

    print(f"Computing device detected: {DEVICE_NAME}")
    print("This is a small tabular analysis; CPU processing is appropriate.")

    prepare_output_directories()

    dataframe = load_feature_data()

    feature_columns = identify_feature_columns(dataframe)

    integrity_report = check_record_integrity(dataframe)

    missing_report = check_missing_and_infinite_values(
        dataframe,
        feature_columns
    )

    statistics = calculate_feature_statistics(
        dataframe,
        feature_columns
    )

    flagged, outlier_summary = calculate_robust_outliers(
        dataframe,
        feature_columns
    )

    correlation_results = calculate_correlations(
        dataframe,
        feature_columns
    )

    plot_feature_distributions(
        dataframe,
        feature_columns
    )

    calculate_sample_statistics(
        dataframe,
        feature_columns
    )

    create_validation_summary(
        dataframe,
        feature_columns,
        integrity_report,
        missing_report,
        statistics,
        outlier_summary,
        correlation_results,
    )

    print_section("FEATURE VALIDATION COMPLETED")

    print(f"Total records checked: {len(dataframe)}")
    print(f"Numeric feature columns checked: {len(feature_columns)}")
    print(f"Outlier observations flagged: {len(flagged)}")
    print(f"Output directory: {OUTPUT_DIR}")

    print()
    print("Ground truth used: No")
    print("Reference masks loaded: No")
    print("Prediction masks loaded: No")
    print("Input feature CSV modified: No")


if __name__ == "__main__":
    main()
