
"""
Generate the main project figures from completed assessment results.

No model fitting, preprocessing, or ground-truth data is required.
All figures are generated directly from existing CSV result files.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIRECTORY = PROJECT_ROOT / "results"
PLOT_DIRECTORY = RESULTS_DIRECTORY / "plots"

DATASETS = ["cryoet", "placenta"]

COLORS = {
    "cryoet": "steelblue",
    "placenta": "darkorange",
}

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
})


def load_results():
    """Load the existing experiment and spatial assessment results."""

    paths = {
        "cryoet_experiments":
            RESULTS_DIRECTORY / "unsupervised_model/cryoet/hyperparameter_experiments.csv",
        "placenta_experiments":
            RESULTS_DIRECTORY / "unsupervised_model/placenta/hyperparameter_experiments.csv",
        "assessments":
            RESULTS_DIRECTORY / "quality_assessment/all_spatial_assessments.csv",
        "regions":
            RESULTS_DIRECTORY / "quality_assessment/all_spatial_region_scores.csv",
    }

    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Required result file not found ({name}): {path}"
            )

    data = {
        "cryoet_experiments": pd.read_csv(paths["cryoet_experiments"]),
        "placenta_experiments": pd.read_csv(paths["placenta_experiments"]),
        "assessments": pd.read_csv(paths["assessments"]),
        "regions": pd.read_csv(paths["regions"]),
    }

    return data


def save_figure(filename):
    """Save and close the current figure."""

    output_path = PLOT_DIRECTORY / filename

    plt.tight_layout()
    plt.savefig(
        output_path,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close()

    print(f"Saved: {output_path}")


def plot_ranking_stability(data):
    """Compare available ranking stability metrics."""

    metric_columns = {
        "Spearman": "mean_pairwise_spearman",
        "Top-3 Jaccard": "mean_pairwise_top3_jaccard",
        "Top-1 Jaccard": "mean_pairwise_top1_jaccard",
    }

    datasets = {
        "CryoET": data["cryoet_experiments"],
        "Placenta": data["placenta_experiments"],
    }

    values = {}

    for name, dataframe in datasets.items():

        selected = dataframe.iloc[0]

        values[name] = [
            selected[column]
            for column in metric_columns.values()
        ]

    x = np.arange(len(metric_columns))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x - width / 2,
        values["CryoET"],
        width,
        label="CryoET",
        color=COLORS["cryoet"]
    )

    ax.bar(
        x + width / 2,
        values["Placenta"],
        width,
        label="Placenta",
        color=COLORS["placenta"]
    )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_columns.keys())
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean pairwise agreement")
    ax.set_title("Ranking Stability of Selected Configurations")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    save_figure("01_ranking_stability.png")


def plot_spatial_features(data):
    """Compare the five spatial indicators using separate dataset scales."""

    regions = data["regions"]

    feature_columns = {
        "Prediction disagreement": "prediction_disagreement",
        "Boundary-gradient support": "boundary_gradient_support",
        "Foreground occupancy": "foreground_occupancy",
        "Component density": "component_density",
        "Boundary irregularity": "boundary_irregularity",
    }

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    for ax, dataset in zip(axes, DATASETS):

        subset = regions[
            regions["dataset"].str.lower() == dataset
        ]

        means = [
            subset[column].mean()
            for column in feature_columns.values()
        ]

        ax.barh(
            list(feature_columns.keys()),
            means,
            color=COLORS[dataset]
        )

        ax.set_title(dataset.upper())
        ax.set_xlabel("Mean raw feature value")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Spatial Feature Characteristics Across Datasets",
        fontsize=14
    )

    save_figure("02_spatial_feature_comparison.png")


def plot_review_risk_distribution(data):
    """Show the distribution of combined review-risk scores."""

    assessments = data["assessments"]

    fig, ax = plt.subplots(figsize=(9, 5))

    for dataset in DATASETS:

        subset = assessments[
            assessments["dataset"].str.lower() == dataset
        ]

        ax.hist(
            subset["combined_review_risk"].dropna(),
            bins=25,
            alpha=0.55,
            label=dataset.upper(),
            color=COLORS[dataset],
            edgecolor="black"
        )

    ax.set_xlabel("Combined review-risk score")
    ax.set_ylabel("Number of predictions")
    ax.set_title("Distribution of Estimated Review Risk")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    save_figure("03_review_risk_distribution.png")


def plot_spatial_heatmaps(data):
    """
    Display representative high-risk spatial slices.

    Selects the prediction with the highest mean regional risk
    in each dataset, then displays its highest-mean-risk z-slice.
    """

    regions = data["regions"]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 5)
    )

    for ax, dataset in zip(axes, DATASETS):

        subset = regions[
            regions["dataset"].str.lower() == dataset
        ].copy()

        if subset.empty:
            ax.set_title(f"{dataset.upper()} - No data")
            ax.axis("off")
            continue

        prediction_means = (
            subset.groupby(
                ["sample_id", "prediction_file"]
            )["combined_spatial_risk"]
            .mean()
            .sort_values(ascending=False)
        )

        selected_sample, selected_file = prediction_means.index[0]

        prediction = subset[
            (subset["sample_id"] == selected_sample)
            & (subset["prediction_file"] == selected_file)
        ]

        slice_means = (
            prediction.groupby("region_z")["combined_spatial_risk"]
            .mean()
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

        image = ax.imshow(
            heatmap.to_numpy(),
            origin="lower",
            cmap="magma",
            vmin=0,
            vmax=100,
            aspect="equal"
        )

        ax.set_title(
            f"{dataset.upper()}\n"
            f"{selected_sample} | {selected_file}\n"
            f"Region slice z={selected_z}"
        )

        ax.set_xlabel("Region X")
        ax.set_ylabel("Region Y")

        fig.colorbar(
            image,
            ax=ax,
            label="Spatial review risk"
        )

    fig.suptitle(
        "Representative Spatial Review-Risk Maps",
        fontsize=14
    )

    save_figure("04_spatial_risk_heatmaps.png")


def plot_prediction_rankings(data):
    """Compare prediction review priorities within representative tomograms."""

    assessments = data["assessments"]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    for ax, dataset in zip(axes, DATASETS):

        subset = assessments[
            assessments["dataset"].str.lower() == dataset
        ].copy()

        if subset.empty:
            ax.set_title(f"{dataset.upper()} - No data")
            ax.axis("off")
            continue

        sample_counts = subset.groupby("sample_id").size()

        selected_sample = sample_counts.idxmax()

        sample = subset[
            subset["sample_id"] == selected_sample
        ].sort_values(
            "combined_review_priority_rank"
        )

        ranks = sample[
            "combined_review_priority_rank"
        ]

        risks = sample["combined_review_risk"]

        ax.scatter(
            ranks,
            risks,
            color=COLORS[dataset],
            alpha=0.8,
            edgecolors="black",
            linewidths=0.4
        )

        ax.plot(
            ranks,
            risks,
            color=COLORS[dataset],
            alpha=0.35
        )

        ax.set_xlabel("Within-tomogram review priority rank")
        ax.set_ylabel("Combined review-risk score")

        ax.set_title(
            f"{dataset.upper()} | {selected_sample}"
        )

        ax.invert_xaxis()
        ax.grid(alpha=0.25)

    fig.suptitle(
        "Prediction Review Priorities Within Representative Tomograms",
        fontsize=14
    )

    save_figure("05_prediction_review_rankings.png")


def main():
    """Generate all five project figures."""

    print("\nGENERATING PROJECT FIGURES")

    PLOT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    data = load_results()

    plot_ranking_stability(data)
    plot_spatial_features(data)
    plot_review_risk_distribution(data)
    plot_spatial_heatmaps(data)
    plot_prediction_rankings(data)

    print("\nAll five figures generated successfully.")
    print(f"Output directory: {PLOT_DIRECTORY}")


if __name__ == "__main__":
    main()
