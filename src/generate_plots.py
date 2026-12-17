
"""
Generate five important project figures from the completed microscopy
segmentation quality-assessment results.

The script reads existing CSV and JSON outputs only.

It does not:
- Train or refit models.
- Re-run preprocessing or quality assessment.
- Read ground-truth annotations.
- Modify existing model or assessment results.

Generated figures are saved to results/plots/.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIRECTORY = PROJECT_ROOT / "results"
PLOT_DIRECTORY = RESULTS_DIRECTORY / "plots"

DATASETS = ["cryoet", "placenta"]

DATASET_LABELS = {
    "cryoet": "CryoET",
    "placenta": "Placenta",
}

COLORS = {
    "cryoet": "steelblue",
    "placenta": "darkorange",
}

RANKING_METRICS = {
    "Spearman correlation": "mean_pairwise_spearman",
    "Kendall's Tau-b": "mean_pairwise_kendall_tau",
    "Top-3 Jaccard": "mean_pairwise_top3_jaccard",
    "Symmetric NDCG@3": "mean_pairwise_ndcg_at_3",
    "Normalized rank displacement": (
        "mean_pairwise_normalized_rank_displacement"
    ),
}

SPATIAL_FEATURES = {
    "Prediction disagreement": "prediction_disagreement",
    "Boundary-gradient support": "boundary_gradient_support",
    "Foreground occupancy": "foreground_occupancy",
    "Component density": "component_density",
    "Boundary irregularity": "boundary_irregularity",
}

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
})


def print_section(title):
    """Print a readable section heading."""

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def load_json(path):
    """Load a JSON file."""

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_results():
    """Load all existing results required for figure generation."""

    paths = {
        "cryoet_experiments": (
            RESULTS_DIRECTORY
            / "unsupervised_model/cryoet/hyperparameter_experiments.csv"
        ),
        "placenta_experiments": (
            RESULTS_DIRECTORY
            / "unsupervised_model/placenta/hyperparameter_experiments.csv"
        ),
        "cryoet_configuration": (
            RESULTS_DIRECTORY
            / "unsupervised_model/cryoet/selected_configuration.json"
        ),
        "placenta_configuration": (
            RESULTS_DIRECTORY
            / "unsupervised_model/placenta/selected_configuration.json"
        ),
        "assessments": (
            RESULTS_DIRECTORY
            / "quality_assessment/all_spatial_assessments.csv"
        ),
        "regions": (
            RESULTS_DIRECTORY
            / "quality_assessment/all_spatial_region_scores.csv"
        ),
    }

    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Required result file is missing ({name}): {path}"
            )

    data = {
        "cryoet_experiments": pd.read_csv(
            paths["cryoet_experiments"]
        ),
        "placenta_experiments": pd.read_csv(
            paths["placenta_experiments"]
        ),
        "cryoet_configuration": load_json(
            paths["cryoet_configuration"]
        ),
        "placenta_configuration": load_json(
            paths["placenta_configuration"]
        ),
        "assessments": pd.read_csv(paths["assessments"]),
        "regions": pd.read_csv(paths["regions"]),
    }

    print("All required result files loaded successfully.")

    print(
        f"CryoET configurations: "
        f"{len(data['cryoet_experiments'])}"
    )
    print(
        f"Placenta configurations: "
        f"{len(data['placenta_experiments'])}"
    )
    print(
        f"Prediction assessments: "
        f"{len(data['assessments'])}"
    )
    print(
        f"Spatial region records: "
        f"{len(data['regions'])}"
    )

    return data


def get_nested_value(data, key):
    """Find a value recursively inside a JSON dictionary."""

    if isinstance(data, dict):

        if key in data:
            return data[key]

        for value in data.values():
            result = get_nested_value(value, key)

            if result is not None:
                return result

    elif isinstance(data, list):

        for value in data:
            result = get_nested_value(value, key)

            if result is not None:
                return result

    return None


def find_configuration_parameters(data):
    """Find the selected Isolation Forest parameters in a JSON object."""

    parameter_names = {
        "n_estimators",
        "max_samples",
        "max_features",
        "bootstrap",
        "random_state",
    }

    if isinstance(data, dict):

        if parameter_names.issubset(data.keys()):
            return data

        for value in data.values():
            result = find_configuration_parameters(value)

            if result is not None:
                return result

    elif isinstance(data, list):

        for value in data:
            result = find_configuration_parameters(value)

            if result is not None:
                return result

    return None


def values_match(first, second):
    """Compare configuration values while handling CSV type differences."""

    if isinstance(first, bool) or isinstance(second, bool):
        return first == second

    try:
        return np.isclose(
            float(first),
            float(second),
            rtol=1e-7,
            atol=1e-9
        )
    except (TypeError, ValueError):
        return str(first).lower() == str(second).lower()


def get_selected_configuration_row(experiments, configuration):
    """
    Retrieve the exact selected configuration.

    First attempts to match the selected configuration ID.
    If unavailable, matches the selected model parameters.
    """

    selected_id = get_nested_value(
        configuration,
        "selected_config_id"
    )

    possible_id_columns = [
        "config_id",
        "configuration_id",
        "experiment_id",
        "config",
    ]

    if selected_id is not None:

        for column in possible_id_columns:

            if column in experiments.columns:

                matches = experiments[
                    experiments[column].astype(str)
                    == str(selected_id)
                ]

                if len(matches) == 1:
                    return matches.iloc[0]

    parameters = find_configuration_parameters(configuration)

    if parameters is not None:

        required_parameters = [
            "n_estimators",
            "max_samples",
            "max_features",
            "bootstrap",
            "random_state",
        ]

        if all(
            parameter in experiments.columns
            for parameter in required_parameters
        ):

            matching_rows = []

            for _, row in experiments.iterrows():

                matches = all(
                    values_match(
                        row[parameter],
                        parameters[parameter]
                    )
                    for parameter in required_parameters
                )

                if matches:
                    matching_rows.append(row)

            if len(matching_rows) == 1:
                return matching_rows[0]

    raise ValueError(
        "Could not identify the selected configuration uniquely. "
        "Check selected_configuration.json and "
        "hyperparameter_experiments.csv."
    )


def save_figure(filename):
    """Save the current figure as a high-resolution PNG."""

    output_path = PLOT_DIRECTORY / filename

    plt.tight_layout()

    plt.savefig(
        output_path,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close()

    print(f"Saved: {output_path}")


def validate_columns(dataframe, columns, description):
    """Check that the required columns are available."""

    missing = [
        column
        for column in columns
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {description}: {missing}"
        )


def get_dataset_subset(dataframe, dataset):
    """Return records belonging to one dataset."""

    validate_columns(
        dataframe,
        ["dataset"],
        "assessment results"
    )

    return dataframe[
        dataframe["dataset"].astype(str).str.lower() == dataset
    ].copy()


def plot_selected_ranking_stability(data):
    """
    Figure 1:
    Compare all five ranking-stability metrics for the selected models.

    Four metrics are higher-is-better.
    Normalized rank displacement is lower-is-better and is displayed
    separately to avoid confusing its interpretation.
    """

    print_section("FIGURE 1: SELECTED MODEL RANKING STABILITY")

    selected_rows = {}

    for dataset in DATASETS:

        experiments = data[f"{dataset}_experiments"]
        configuration = data[f"{dataset}_configuration"]

        selected_rows[dataset] = get_selected_configuration_row(
            experiments,
            configuration
        )

    higher_is_better = [
        "Spearman correlation",
        "Kendall's Tau-b",
        "Top-3 Jaccard",
        "Symmetric NDCG@3",
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5),
        gridspec_kw={"width_ratios": [3, 1]}
    )

    ax = axes[0]

    x = np.arange(len(higher_is_better))
    width = 0.35

    for offset, dataset in zip(
        [-width / 2, width / 2],
        DATASETS
    ):

        values = [
            float(selected_rows[dataset][
                RANKING_METRICS[metric]
            ])
            for metric in higher_is_better
        ]

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=DATASET_LABELS[dataset],
            color=COLORS[dataset]
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=8
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        higher_is_better,
        rotation=15,
        ha="right"
    )

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Mean pairwise agreement")
    ax.set_title("Higher values indicate greater stability")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]

    displacement_values = [
        float(
            selected_rows[dataset][
                RANKING_METRICS[
                    "Normalized rank displacement"
                ]
            ]
        )
        for dataset in DATASETS
    ]

    bars = ax.bar(
        ["CryoET", "Placenta"],
        displacement_values,
        color=[
            COLORS["cryoet"],
            COLORS["placenta"]
        ],
        width=0.55
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4
    )

    ax.set_ylim(
        0,
        max(displacement_values) * 1.5 + 0.005
    )

    ax.set_ylabel("Normalized rank displacement")
    ax.set_title("Lower values indicate greater stability")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Ranking Stability of Selected Isolation Forest Models",
        fontsize=14
    )

    save_figure("01_selected_model_ranking_stability.png")


def plot_hyperparameter_stability(data):
    """
    Figure 2:
    Compare ranking stability across all tested configurations.

    Selected configurations are marked with a star.
    """

    print_section("FIGURE 2: HYPERPARAMETER EXPERIMENT COMPARISON")

    metrics = list(RANKING_METRICS.items())

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9)
    )

    axes = axes.flatten()

    for index, (metric_name, column) in enumerate(metrics):

        ax = axes[index]

        datasets_values = []

        for dataset in DATASETS:

            experiments = data[f"{dataset}_experiments"]

            validate_columns(
                experiments,
                [column],
                f"{dataset} hyperparameter experiments"
            )

            values = pd.to_numeric(
                experiments[column],
                errors="coerce"
            ).dropna()

            datasets_values.append(values)

        box = ax.boxplot(
            datasets_values,
            patch_artist=True,
            widths=0.55,
            showfliers=False
        )

        for patch, dataset in zip(
            box["boxes"],
            DATASETS
        ):
            patch.set_facecolor(COLORS[dataset])
            patch.set_alpha(0.65)

        selected_values = []

        for dataset in DATASETS:

            selected_row = get_selected_configuration_row(
                data[f"{dataset}_experiments"],
                data[f"{dataset}_configuration"]
            )

            selected_values.append(
                float(selected_row[column])
            )

        ax.scatter(
            [1, 2],
            selected_values,
            marker="*",
            s=150,
            color="black",
            zorder=5,
            label="Selected configuration"
        )

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["CryoET", "Placenta"])

        ax.set_title(metric_name)
        ax.set_ylabel("Metric value")

        ax.grid(axis="y", alpha=0.25)

        if metric_name == "Normalized rank displacement":
            ax.set_title(
                metric_name + "\n(Lower is better)"
            )
        else:
            ax.set_title(
                metric_name + "\n(Higher is better)"
            )

    axes[-1].axis("off")

    handles = [
        plt.Line2D(
            [0], [0],
            color=COLORS["cryoet"],
            linewidth=8,
            label="CryoET configurations"
        ),
        plt.Line2D(
            [0], [0],
            color=COLORS["placenta"],
            linewidth=8,
            label="Placenta configurations"
        ),
        plt.Line2D(
            [0], [0],
            marker="*",
            color="black",
            linestyle="None",
            markersize=11,
            label="Selected configuration"
        ),
    ]

    fig.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.97, 0.03)
    )

    fig.suptitle(
        "Ranking Stability Across Hyperparameter Configurations",
        fontsize=14
    )

    save_figure("02_hyperparameter_stability_comparison.png")


def plot_global_review_risk(data):
    """
    Figure 3:
    Compare combined global and spatial review-risk distributions
    across all assessed predictions.
    """

    print_section("FIGURE 3: GLOBAL REVIEW-RISK DISTRIBUTIONS")

    assessments = data["assessments"]

    required_columns = [
        "dataset",
        "combined_review_risk",
    ]

    validate_columns(
        assessments,
        required_columns,
        "all_spatial_assessments.csv"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5),
        gridspec_kw={"width_ratios": [2, 1]}
    )

    ax = axes[0]

    for dataset in DATASETS:

        subset = get_dataset_subset(
            assessments,
            dataset
        )

        values = pd.to_numeric(
            subset["combined_review_risk"],
            errors="coerce"
        ).dropna()

        ax.hist(
            values,
            bins=25,
            alpha=0.55,
            label=DATASET_LABELS[dataset],
            color=COLORS[dataset],
            edgecolor="black"
        )

    ax.set_xlabel("Combined review-risk score")
    ax.set_ylabel("Number of predictions")
    ax.set_title("Review-risk score distributions")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]

    box_values = []

    for dataset in DATASETS:

        subset = get_dataset_subset(
            assessments,
            dataset
        )

        values = pd.to_numeric(
            subset["combined_review_risk"],
            errors="coerce"
        ).dropna()

        box_values.append(values)

    box = ax.boxplot(
        box_values,
        patch_artist=True,
        widths=0.5,
        showfliers=True
    )

    for patch, dataset in zip(
        box["boxes"],
        DATASETS
    ):
        patch.set_facecolor(COLORS[dataset])
        patch.set_alpha(0.65)

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["CryoET", "Placenta"])

    ax.set_ylabel("Combined review-risk score")
    ax.set_title("Risk-score spread")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Comparison of Estimated Segmentation Review Risk",
        fontsize=14
    )

    save_figure("03_global_review_risk_comparison.png")


def plot_spatial_risk_heatmaps(data):
    """
    Figure 4:
    Display representative high-risk spatial slices.

    For each dataset:
    1. Identify the prediction with the highest mean spatial risk.
    2. Identify its highest-risk z-region.
    3. Display the corresponding X-Y spatial risk heatmap.
    """

    print_section("FIGURE 4: SPATIAL REVIEW-RISK HEATMAPS")

    regions = data["regions"]

    required_columns = [
        "dataset",
        "sample_id",
        "prediction_file",
        "region_x",
        "region_y",
        "region_z",
        "combined_spatial_risk",
    ]

    validate_columns(
        regions,
        required_columns,
        "all_spatial_region_scores.csv"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 6)
    )

    for ax, dataset in zip(axes, DATASETS):

        subset = get_dataset_subset(
            regions,
            dataset
        )

        if subset.empty:
            ax.set_title(
                f"{DATASET_LABELS[dataset]} - No data"
            )
            ax.axis("off")
            continue

        subset["combined_spatial_risk"] = pd.to_numeric(
            subset["combined_spatial_risk"],
            errors="coerce"
        )

        subset = subset.dropna(
            subset=["combined_spatial_risk"]
        )

        prediction_means = (
            subset.groupby(
                ["sample_id", "prediction_file"]
            )["combined_spatial_risk"]
            .mean()
            .sort_values(ascending=False)
        )

        selected_sample, selected_file = (
            prediction_means.index[0]
        )

        prediction = subset[
            (subset["sample_id"] == selected_sample)
            & (subset["prediction_file"] == selected_file)
        ].copy()

        slice_means = (
            prediction.groupby("region_z")[
                "combined_spatial_risk"
            ].mean()
        )

        selected_z = slice_means.idxmax()

        slice_data = prediction[
            prediction["region_z"] == selected_z
        ]

        heatmap = slice_data.pivot_table(
            index="region_y",
            columns="region_x",
            values="combined_spatial_risk",
            aggfunc="mean"
        ).sort_index(ascending=True)

        heatmap = heatmap.sort_index(
            axis=1,
            ascending=True
        )

        image = ax.imshow(
            heatmap.to_numpy(),
            origin="lower",
            cmap="magma",
            vmin=0,
            vmax=100,
            aspect="equal",
            interpolation="nearest"
        )

        ax.set_title(
            f"{DATASET_LABELS[dataset]}\n"
            f"Sample: {selected_sample}\n"
            f"Prediction: {selected_file}\n"
            f"Highest-risk region slice: z={selected_z}",
            fontsize=9
        )

        ax.set_xlabel("Spatial X region")
        ax.set_ylabel("Spatial Y region")

        colorbar = fig.colorbar(
            image,
            ax=ax,
            fraction=0.046,
            pad=0.04
        )

        colorbar.set_label(
            "Combined spatial review risk"
        )

    fig.suptitle(
        "Representative High-Risk Spatial Regions",
        fontsize=14
    )

    save_figure("04_spatial_review_risk_heatmaps.png")


def plot_spatial_feature_comparison(data):
    """
    Figure 5:
    Compare the five spatial indicators between datasets.

    Each dataset has its own axis because the raw feature scales
    are not directly comparable between microscopy modalities.

    Bars show means; error bars show standard deviations.
    """

    print_section("FIGURE 5: SPATIAL FEATURE COMPARISON")

    regions = data["regions"]

    validate_columns(
        regions,
        ["dataset"] + list(SPATIAL_FEATURES.values()),
        "all_spatial_region_scores.csv"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6)
    )

    feature_names = list(SPATIAL_FEATURES.keys())

    feature_columns = list(
        SPATIAL_FEATURES.values()
    )

    for ax, dataset in zip(axes, DATASETS):

        subset = get_dataset_subset(
            regions,
            dataset
        )

        means = []
        standard_deviations = []

        for column in feature_columns:

            values = pd.to_numeric(
                subset[column],
                errors="coerce"
            ).dropna()

            means.append(
                values.mean() if len(values) else np.nan
            )

            standard_deviations.append(
                values.std() if len(values) > 1 else 0
            )

        positions = np.arange(len(feature_names))

        ax.barh(
            positions,
            means,
            xerr=standard_deviations,
            color=COLORS[dataset],
            alpha=0.8,
            capsize=4
        )

        ax.set_yticks(positions)
        ax.set_yticklabels(feature_names)

        ax.invert_yaxis()

        ax.set_xlabel("Mean raw feature value")
        ax.set_title(DATASET_LABELS[dataset])

        ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Spatial Feature Characteristics Across Microscopy Datasets",
        fontsize=14
    )

    save_figure("05_spatial_feature_comparison.png")


def main():
    """Generate all five figures from completed assessment results."""

    print_section("MICROSCOPY QUALITY ASSESSMENT FIGURE GENERATION")

    PLOT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    data = load_results()

    plot_selected_ranking_stability(data)

    plot_hyperparameter_stability(data)

    plot_global_review_risk(data)

    plot_spatial_risk_heatmaps(data)

    plot_spatial_feature_comparison(data)

    print_section("FIGURE GENERATION COMPLETED")

    print("Successfully generated five figures.")

    print(f"Output directory: {PLOT_DIRECTORY}")

    print("\nGenerated files:")

    for path in sorted(PLOT_DIRECTORY.glob("*.png")):
        print(f"  {path.name}")


if __name__ == "__main__":
    main()
