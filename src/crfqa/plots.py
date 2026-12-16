"""All CRF-QA result figures, generated from the pipeline's output folder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from scipy import stats

from .crf_energy import TERM_NAMES
from .plot_style import (
    DIVERGING, ERROR_CMAP, HEAT, NEUTRAL, SEQUENTIAL, SERIES, TERM_COLORS, TEXT, TEXT_2,
    apply_style, image_axis, plt, save,
)
from .ranker import standardize_within_volume

MAP_LABELS = {
    "heatmap": "CRF-QA heatmap",
    "edge_residual": "Edge residual",
    "belief_shift": "Mean-field belief shift",
    "disagreement": "Ensemble entropy (baseline)",
}
MAP_COLORS = {"heatmap": SERIES[0], "edge_residual": SERIES[2],
              "belief_shift": SERIES[1], "disagreement": NEUTRAL}
METHOD_COLORS = {
    "Consensus-only": TERM_COLORS["consensus"],
    "Appearance-only": TERM_COLORS["appearance"],
    "Edge-only": TERM_COLORS["edge"],
    "Physics-only": TERM_COLORS["physics"],
    "Image-only CRF (uncalibrated)": SERIES[4],
    "Image-only CRF (calibrated)": SERIES[6],
    "Uncalibrated CRF": SERIES[5],
    "Calibrated CRF-QA": SERIES[7],
    "Random (expected)": NEUTRAL,
}


class Results:
    def __init__(self, output_dir: Path):
        self.dir = Path(output_dir)
        self.rankings = pd.read_csv(self.dir / "candidate_rankings.csv", dtype={"candidate_id": str})
        self.summary = json.loads((self.dir / "evaluation_summary.json").read_text())
        self.triage = pd.read_csv(self.dir / "triage_queue.csv")
        ablation = self.dir / "ablation_table.csv"
        self.ablation = pd.read_csv(ablation) if ablation.is_file() else pd.DataFrame()
        self.spatial = {
            path.name.replace("_spatial.json", ""): json.loads(path.read_text())
            for path in sorted((self.dir / "cache").glob("*_spatial.json"))
        }
        self.annotated = self.summary.get("annotated_volumes", [])
        self.weights = np.asarray([self.summary["calibrated_weights"][t] for t in TERM_NAMES])
        self.plots = self.dir / "plots"
        self.plots.mkdir(exist_ok=True)

    def preview(self, volume_id: str) -> dict | None:
        path = self.dir / "previews" / f"{volume_id}.npz"
        return dict(np.load(path)) if path.is_file() else None


# --------------------------------------------------------------------------- #
# Ranking fidelity
# --------------------------------------------------------------------------- #
def plot_ablation(res: Results) -> None:
    table = res.ablation
    if table.empty:
        return
    metrics = [("spearman", "Spearman ρ vs Dice"), ("kendall_tau", "Kendall τ vs Dice"),
               ("top1_accuracy", "Top-1 selection accuracy"), ("dice_regret", "Dice regret (lower is better)")]
    methods = table["method"].tolist()
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    y = np.arange(len(methods))[::-1]
    for ax, (column, title) in zip(axes, metrics):
        values = table[column].to_numpy(dtype=float)
        colors = [METHOD_COLORS.get(m, NEUTRAL) for m in methods]
        ax.barh(y, np.nan_to_num(values), height=0.62, color=colors)
        pad = 0.015 * max(np.nanmax(np.abs(values)), 1e-9)
        digits = 3 if np.nanmax(np.abs(values)) < 0.1 else 2
        for yi, value in zip(y, values):
            if np.isfinite(value):
                ax.text(value + (pad if value >= 0 else -pad), yi, f"{value:.{digits}f}",
                        va="center", ha="left" if value >= 0 else "right", fontsize=7, color=TEXT)
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, methods)
    fig.suptitle(f"Ablation: leave-one-tomogram-out on {len(res.annotated)} GT tomograms "
                 "(calibrated rows never see the held-out tomogram)", color=TEXT, fontsize=11)
    fig.tight_layout()
    save(fig, res.plots / "01_ablation_ranking_metrics.png")


def plot_energy_vs_dice(res: Results) -> None:
    gt = res.rankings[res.rankings["volume_id"].isin(res.annotated)]
    if gt.empty:
        return
    volumes = sorted(gt["volume_id"].unique())
    rows = list(TERM_NAMES) + ["calibrated"]
    fig, axes = plt.subplots(len(rows), len(volumes), figsize=(3.0 * len(volumes), 2.3 * len(rows)),
                             squeeze=False)
    for c, vid in enumerate(volumes):
        group = gt[gt["volume_id"] == vid]
        for r, term in enumerate(rows):
            ax = axes[r, c]
            column = "calibrated_energy" if term == "calibrated" else f"phi_{term}"
            color = SERIES[7] if term == "calibrated" else TERM_COLORS[term]
            x, d = group[column].to_numpy(), group["dice"].to_numpy()
            ax.scatter(x, d, s=42, color=color, edgecolor="white", linewidth=1.2, zorder=3)
            best = np.argmax(d)
            ax.scatter(x[best], d[best], s=110, facecolor="none", edgecolor=TEXT, linewidth=1.2, zorder=4)
            rho = stats.spearmanr(-x, d).statistic
            ax.text(0.97, 0.06, f"ρ = {rho:+.2f}", transform=ax.transAxes, ha="right", fontsize=8,
                    color=TEXT)
            if r == 0:
                ax.set_title(vid)
            if c == 0:
                ax.set_ylabel(f"{term}\nDice")
            ax.tick_params(labelsize=7)
            ax.xaxis.get_offset_text().set_fontsize(6)
    fig.suptitle("CRF energy (x, lower = predicted better) vs true Dice (y) — ring marks the true best "
                 "candidate; ρ = Spearman(−energy, Dice)", color=TEXT, fontsize=11)
    fig.tight_layout()
    save(fig, res.plots / "02_energy_vs_dice_per_term.png")


def plot_term_correlation(res: Results) -> None:
    gt = res.rankings[res.rankings["volume_id"].isin(res.annotated)]
    if gt.empty:
        return
    volumes = sorted(gt["volume_id"].unique())
    rows = list(TERM_NAMES) + ["uncalibrated", "calibrated"]
    matrix = np.zeros((len(rows), len(volumes)))
    for c, vid in enumerate(volumes):
        group = gt[gt["volume_id"] == vid]
        for r, term in enumerate(rows):
            column = f"{term}_energy" if term in ("uncalibrated", "calibrated") else f"phi_{term}"
            matrix[r, c] = stats.spearmanr(-group[column], group["dice"]).statistic
    matrix = np.c_[matrix, np.nanmean(matrix, axis=1)]
    fig, ax = plt.subplots(figsize=(1.2 * (len(volumes) + 1) + 2.5, 0.55 * len(rows) + 1.5))
    image = ax.imshow(matrix, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(volumes) + 1), volumes + ["mean"])
    ax.set_yticks(range(len(rows)), [f"φ_{t}" if t in TERM_NAMES else f"E ({t})" for t in rows])
    ax.grid(False)
    for (r, c), value in np.ndenumerate(matrix):
        ax.text(c, r, f"{value:+.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(value) > 0.6 else TEXT)
    ax.axvline(len(volumes) - 0.5, color="white", linewidth=3)
    fig.colorbar(image, ax=ax, label="Spearman ρ (−energy vs Dice)", shrink=0.8)
    ax.set_title("Per-tomogram rank correlation of each potential with ground-truth Dice")
    save(fig, res.plots / "03_term_rank_correlation_heatmap.png")


def plot_loto_weights(res: Results) -> None:
    folds = res.summary.get("ablation", {}).get("Calibrated CRF-QA", {}).get("folds", [])
    if not folds:
        return
    labels = [f"held-out\n{f['volume_id']}" for f in folds] + ["final\n(all GT)"]
    weights = np.asarray([f["weights"] for f in folds] + [res.weights.tolist()])
    fig, ax = plt.subplots(figsize=(1.3 * len(labels) + 2, 3.8))
    x = np.arange(len(labels))
    width = 0.19
    for t, term in enumerate(TERM_NAMES):
        ax.bar(x + (t - 1.5) * (width + 0.012), weights[:, t], width, color=TERM_COLORS[term],
               label=f"w_{t + 1} {term}")
    ax.set_xticks(x, labels)
    ax.set_ylabel("normalised weight")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.13))
    ax.set_title("Pairwise-ranking weights per LOTO fold (stability of calibration)", pad=26)
    ax.grid(axis="x", visible=False)
    save(fig, res.plots / "04_calibrated_weights_loto.png")


def plot_selection_strip(res: Results) -> None:
    gt = res.rankings[res.rankings["volume_id"].isin(res.annotated)]
    folds = res.summary.get("ablation", {})
    if gt.empty or not folds:
        return
    shown = ["Consensus-only", "Image-only CRF (calibrated)", "Calibrated CRF-QA"]
    markers = {"Consensus-only": "s", "Image-only CRF (calibrated)": "D", "Calibrated CRF-QA": "*"}
    volumes = sorted(gt["volume_id"].unique())
    fig, ax = plt.subplots(figsize=(1.6 * len(volumes) + 3, 4.2))
    for c, vid in enumerate(volumes):
        # Candidate order in folds follows the energy-cache order (sorted candidate ids).
        group = gt[gt["volume_id"] == vid].sort_values("candidate_id")
        dice = group["dice"].to_numpy()
        ax.scatter(np.full(len(dice), c), dice, s=36, color=NEUTRAL, edgecolor="white", zorder=2,
                   label="candidate" if c == 0 else None)
        for k, method in enumerate(shown):
            fold = next(f for f in folds[method]["folds"] if f["volume_id"] == vid)
            offset = (k - 1) * 0.18
            ax.scatter(c + offset + 0.25, dice[fold["selected_index"]], s=90 if markers[method] == "*" else 46,
                       marker=markers[method], color=METHOD_COLORS[method], edgecolor="white",
                       linewidth=1.0, zorder=3, label=method if c == 0 else None)
    ax.set_xticks(range(len(volumes)), volumes)
    ax.set_ylabel("Dice vs ground truth")
    ax.set_title("Which candidate each method selects (held-out) among the 8 supplied predictions")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.grid(axis="x", visible=False)
    save(fig, res.plots / "05_selected_candidate_dice.png")


def plot_energy_breakdown(res: Results) -> None:
    """Energy decomposition w_t * z_t per candidate (dashboard-style bars)."""
    volumes = list(res.annotated) or list(res.triage["volume_id"].head(4))
    volumes = volumes + [v for v in res.triage["volume_id"].head(3) if v not in volumes]
    fig, axes = plt.subplots(2, int(np.ceil(len(volumes) / 2)), figsize=(4.2 * np.ceil(len(volumes) / 2), 8),
                             squeeze=False)
    for ax, vid in zip(axes.ravel(), volumes):
        group = res.rankings[res.rankings["volume_id"] == vid].sort_values("rank")
        features = group[[f"phi_{t}" for t in TERM_NAMES]].to_numpy()
        contributions = standardize_within_volume(features) * res.weights
        y = np.arange(len(group))[::-1]
        left_pos = np.zeros(len(group))
        left_neg = np.zeros(len(group))
        for t, term in enumerate(TERM_NAMES):
            values = contributions[:, t]
            left = np.where(values >= 0, left_pos, left_neg)
            ax.barh(y, values, left=left, height=0.66, color=TERM_COLORS[term],
                    edgecolor="white", linewidth=1.0, label=term)
            left_pos += np.maximum(values, 0)
            left_neg += np.minimum(values, 0)
        ax.scatter(contributions.sum(axis=1), y, marker="|", s=140, color=TEXT, zorder=4,
                   label="total E")
        dice = group["dice"].to_numpy()
        labels = [f"#{r} pred_{c}" + (f"  D={d:.3f}" if np.isfinite(d) else "")
                  for r, c, d in zip(group["rank"], group["candidate_id"], dice)]
        ax.set_yticks(y, labels, fontsize=7)
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
        ax.set_title(vid + (" (GT)" if vid in res.annotated else " (high risk)"))
        ax.grid(axis="y", visible=False)
    for ax in axes.ravel()[len(volumes):]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Calibrated energy breakdown per candidate (rank #1 at top; lower total = better)",
                 y=1.03, color=TEXT, fontsize=11)
    fig.tight_layout()
    save(fig, res.plots / "06_energy_breakdown.png")


def plot_rank_overview(res: Results) -> None:
    """Calibrated within-tomogram energy for every candidate of all tomograms."""
    table = res.rankings.copy()
    table["slot"] = table.groupby("volume_id")["candidate_id"].rank(method="first").astype(int) - 1
    pivot = table.pivot(index="volume_id", columns="slot", values="calibrated_energy")
    rank = table.pivot(index="volume_id", columns="slot", values="rank")
    fig, ax = plt.subplots(figsize=(6.5, 0.2 * len(pivot) + 1.6))
    limit = np.nanpercentile(np.abs(pivot.to_numpy()), 98)
    image = ax.imshow(pivot.to_numpy(), cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    for (r, c), value in np.ndenumerate(rank.to_numpy()):
        if value == 1:
            ax.text(c, r, "★", ha="center", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(range(len(pivot)), [v + (" (GT)" if v in res.annotated else "") for v in pivot.index],
                  fontsize=6)
    ax.set_xticks(range(pivot.shape[1]), [f"cand {i + 1}" for i in range(pivot.shape[1])], fontsize=7)
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="calibrated energy (blue = better)", shrink=0.5)
    ax.set_title("Calibrated CRF energy of every candidate (★ = selected)")
    save(fig, res.plots / "07_all_tomograms_energy_matrix.png")


# --------------------------------------------------------------------------- #
# Triage
# --------------------------------------------------------------------------- #
def plot_triage_queue(res: Results) -> None:
    table = res.triage.sort_values("risk_score", ascending=True)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 0.2 * len(table) + 1.8),
                                  gridspec_kw={"width_ratios": [1.2, 1]})
    colors = [SERIES[7] if v in res.annotated else SERIES[0] for v in table["volume_id"]]
    ax.barh(range(len(table)), table["risk_score"], color=colors, height=0.7)
    ax.set_yticks(range(len(table)), table["volume_id"], fontsize=6)
    ax.set_xlabel("Risk(x) = Var_k E + λ·min_k E   (unit-scaled components)")
    ax.set_title("Tier-1 triage queue (top = review first)")
    ax.legend(handles=[Patch(color=SERIES[0], label="unannotated"),
                       Patch(color=SERIES[7], label="has GT")], loc="lower right")
    ax.grid(axis="y", visible=False)

    ax2.scatter(res.triage["minimum_energy"], res.triage["energy_variance"], s=40, color=SERIES[0],
                edgecolor="white", linewidth=1.0, zorder=3)
    for _, row in res.triage.head(6).iterrows():
        ax2.annotate(row["volume_id"], (row["minimum_energy"], row["energy_variance"]),
                     textcoords="offset points", xytext=(5, 3), fontsize=7, color=TEXT)
    ax2.set_xlabel("min_k E (systematic failure: even best candidate violates priors)")
    ax2.set_ylabel("Var_k E (inter-model disagreement)")
    ax2.set_title("Risk components (top-6 labelled)")
    fig.tight_layout()
    save(fig, res.plots / "08_triage_queue.png")


def plot_risk_validation(res: Results) -> None:
    table = res.triage[res.triage["volume_id"].isin(res.annotated)]
    if len(table) < 2:
        return
    regret = []
    for vid in table["volume_id"]:
        fold = next(f for f in res.summary["ablation"]["Calibrated CRF-QA"]["folds"] if f["volume_id"] == vid)
        regret.append(fold["dice_regret"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, y, label in ((axes[0], 1 - table["best_available_dice"], "1 − best available Dice"),
                         (axes[1], regret, "Dice regret of selected candidate")):
        ax.scatter(table["risk_score"], y, s=60, color=SERIES[7], edgecolor="white", zorder=3)
        for x_, y_, v in zip(table["risk_score"], y, table["volume_id"]):
            ax.annotate(v, (x_, y_), textcoords="offset points", xytext=(5, 3), fontsize=7)
        rho = stats.spearmanr(table["risk_score"], y).statistic
        ax.set_xlabel("risk score")
        ax.set_ylabel(label)
        ax.set_title(f"Spearman ρ = {rho:+.2f} (n = {len(table)})")
    fig.suptitle("Does the unsupervised risk score anticipate quality problems? (GT tomograms only)",
                 color=TEXT, fontsize=11)
    fig.tight_layout()
    save(fig, res.plots / "09_risk_vs_ground_truth.png")


# --------------------------------------------------------------------------- #
# Error localisation
# --------------------------------------------------------------------------- #
def _localized(res: Results) -> dict:
    return {vid: item for vid, item in res.spatial.items() if "localization" in item}


def plot_localization_roc(res: Results) -> None:
    items = _localized(res)
    if not items:
        return
    volumes = sorted(items)
    fig, axes = plt.subplots(1, len(volumes) + 1, figsize=(3.3 * (len(volumes) + 1), 3.6), sharey=True)
    grid = np.linspace(0, 1, 201)
    mean_tpr = {name: [] for name in MAP_LABELS}
    for ax, vid in zip(axes, volumes):
        for name, label in MAP_LABELS.items():
            loc = items[vid]["localization"][name]
            fpr, tpr = np.asarray(loc["roc_fpr"]), np.asarray(loc["roc_tpr"])
            mean_tpr[name].append(np.interp(grid, fpr, tpr))
            ax.plot(fpr, tpr, color=MAP_COLORS[name], linewidth=1.6,
                    linestyle="--" if name == "disagreement" else "-",
                    label=f"{label} ({loc['auroc']:.2f})")
        ax.plot([0, 1], [0, 1], color=NEUTRAL, linewidth=0.8, linestyle=":")
        ax.set_title(vid)
        ax.set_xlabel("false-positive rate")
        ax.legend(loc="lower right", fontsize=6)
    ax = axes[-1]
    for name, label in MAP_LABELS.items():
        curve = np.mean(mean_tpr[name], axis=0)
        auc = np.trapezoid(curve, grid)
        ax.plot(grid, curve, color=MAP_COLORS[name], linestyle="--" if name == "disagreement" else "-",
                label=f"{label} ({auc:.2f})")
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linewidth=0.8, linestyle=":")
    ax.set_title("mean over GT tomograms")
    ax.set_xlabel("false-positive rate")
    ax.legend(loc="lower right", fontsize=6)
    axes[0].set_ylabel("true-positive rate (error voxels)")
    fig.suptitle("Voxel-level error localisation: spatial map vs true error map (selected ⊕ GT); "
                 "AUROC in brackets", color=TEXT, fontsize=11)
    fig.tight_layout()
    save(fig, res.plots / "10_error_localization_roc.png")


def plot_triage_efficiency(res: Results) -> None:
    items = _localized(res)
    if not items:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for zoom, ax in zip((1.0, 0.1), axes):
        for name, label in MAP_LABELS.items():
            curves = np.asarray([items[v]["localization"][name]["triage_capture"] for v in items])
            fractions = np.asarray(items[next(iter(items))]["localization"][name]["triage_fraction"])
            mean = curves.mean(axis=0)
            ax.plot(fractions * 100, mean * 100, color=MAP_COLORS[name],
                    linestyle="--" if name == "disagreement" else "-", label=label)
            ax.fill_between(fractions * 100, curves.min(axis=0) * 100, curves.max(axis=0) * 100,
                            color=MAP_COLORS[name], alpha=0.12, linewidth=0)
        ax.plot([0, 100], [0, 100], color=NEUTRAL, linewidth=0.8, linestyle=":", label="random inspection")
        ax.axvline(5, color=TEXT_2, linewidth=0.8, linestyle="--")
        ax.set_xlim(0, zoom * 100)
        ax.set_ylim(0, 100 if zoom == 1 else None)
        ax.set_xlabel("% of volume inspected (highest map value first)")
        ax.set_ylabel("% of true error voxels captured")
        ax.set_title("full range" if zoom == 1 else "zoom: first 10% (dashed = 5% budget)")
    axes[0].legend(loc="lower right")
    fig.suptitle("Triage efficiency: cumulative error capture vs inspection effort "
                 "(mean, band = min–max over GT tomograms)", color=TEXT, fontsize=11)
    fig.tight_layout()
    save(fig, res.plots / "11_triage_efficiency.png")


def plot_localization_summary(res: Results) -> None:
    items = _localized(res)
    if not items:
        return
    volumes = sorted(items)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    width = 0.2
    x = np.arange(len(volumes))
    for k, (name, label) in enumerate(MAP_LABELS.items()):
        auroc = [items[v]["localization"][name]["auroc"] for v in volumes]
        capture = [items[v]["localization"][name]["capture_at_5pct"] * 100 for v in volumes]
        for ax, values in ((axes[0], auroc), (axes[1], capture)):
            ax.bar(x + (k - 1.5) * (width + 0.01), values, width, color=MAP_COLORS[name], label=label)
    axes[0].set_ylim(0.4, 1)
    axes[0].axhline(0.5, color=NEUTRAL, linestyle=":", linewidth=0.8)
    axes[0].set_title("voxel AUROC")
    axes[1].axhline(5, color=NEUTRAL, linestyle=":", linewidth=0.8)
    axes[1].set_title("% of error captured in top-5% voxels")
    for ax in axes[:2]:
        ax.set_xticks(x, volumes, fontsize=7)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=7, loc="lower left")
    roi_capture = [items[v]["roi_error_capture"] * 100 for v in volumes]
    roi_volume = [items[v]["roi_volume_fraction"] * 100 for v in volumes]
    axes[2].bar(x - 0.2, roi_volume, 0.38, color=NEUTRAL, label="% volume inside Top-3 ROIs")
    axes[2].bar(x + 0.2, roi_capture, 0.38, color=SERIES[0], label="% of true errors inside Top-3 ROIs")
    axes[2].set_xticks(x, volumes, fontsize=7)
    axes[2].set_title("Tier-2 ROI proposals (64³ windows)")
    axes[2].legend(fontsize=7)
    axes[2].grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, res.plots / "12_localization_summary.png")


def _draw_rois(ax, rois: list[dict], z: int | None, color: str = SERIES[2]) -> None:
    for k, roi in enumerate(rois):
        (z0, y0, x0), (z1, y1, x1) = roi["start_zyx"], roi["end_zyx"]
        inside = z is None or z0 <= z < z1
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color,
                               linewidth=1.6 if inside else 0.8, linestyle="-" if inside else ":"))
        ax.text(x0 + 2, y0 + 10, f"ROI{k + 1}", color=color, fontsize=7, weight="bold")


def plot_error_overlays(res: Results) -> None:
    targets = list(res.annotated) + [v for v in res.triage["volume_id"].head(3) if v not in res.annotated]
    for vid in targets:
        preview = res.preview(vid)
        spatial = res.spatial.get(vid)
        if preview is None or spatial is None:
            continue
        z = int(preview["z"])
        image = preview["image"]
        vmin, vmax = np.percentile(image, [1, 99])
        has_gt = "reference" in preview
        panels = 6
        fig, axes = plt.subplots(1, panels, figsize=(3.1 * panels, 3.6))
        axes[0].imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
        image_axis(axes[0], f"tomogram z={z}")
        axes[1].imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
        axes[1].contour(preview["mask"], levels=[0.5], colors=[SERIES[0]], linewidths=0.8)
        image_axis(axes[1], f"selected pred_{spatial['selected_candidate']}")
        axes[2].imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
        if has_gt:
            error = np.zeros(image.shape, dtype=np.uint8)
            error[preview["mask"] & ~preview["reference"]] = 1  # false positive
            error[preview["reference"] & ~preview["mask"]] = 2  # false negative
            axes[2].imshow(error, cmap=ERROR_CMAP, vmin=0, vmax=2, interpolation="nearest")
            image_axis(axes[2], "true error: FP orange / FN blue")
        else:
            axes[2].imshow(preview["consensus_all"], cmap=SEQUENTIAL, vmin=0, vmax=1, alpha=0.8)
            image_axis(axes[2], "ensemble agreement (no GT)")
        for ax, name in zip(axes[3:5], ("edge_residual", "belief_shift")):
            data = preview[name]
            ax.imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
            ax.imshow(data, cmap=HEAT, vmin=0, vmax=max(np.percentile(data, 99.7), 1e-6))
            image_axis(ax, MAP_LABELS[name])
        axes[5].imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
        axes[5].imshow(preview["heatmap"], cmap=HEAT, vmin=0, vmax=1)
        _draw_rois(axes[5], spatial["rois"], z)
        image_axis(axes[5], "CRF-QA heatmap + ROIs")
        fig.suptitle(f"{vid}: spatial error localisation" + ("" if has_gt else " (unannotated, high risk)"),
                     color=TEXT, fontsize=11)
        fig.tight_layout()
        save(fig, res.plots / f"13_error_overlay_{vid}.png")


def plot_heatmap_gallery(res: Results) -> None:
    volumes = list(res.triage["volume_id"].head(12))
    columns = 6
    rows = int(np.ceil(len(volumes) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.7 * columns, 2.9 * rows), squeeze=False)
    for ax, vid in zip(axes.ravel(), volumes):
        preview = res.preview(vid)
        if preview is None:
            ax.set_visible(False)
            continue
        ax.imshow(preview["heatmap_mip"], cmap=SEQUENTIAL, vmin=0, vmax=1)
        _draw_rois(ax, res.spatial[vid]["rois"], None, color=SERIES[1])
        priority = int(res.triage.loc[res.triage["volume_id"] == vid, "review_priority"].iloc[0])
        image_axis(ax, f"#{priority} {vid}")
    for ax in axes.ravel()[len(volumes):]:
        ax.set_visible(False)
    fig.suptitle("Max-intensity projection of the CRF-QA heatmap with Top-3 ROIs — 12 highest-risk "
                 "tomograms", color=TEXT, fontsize=11)
    fig.tight_layout()
    save(fig, res.plots / "14_heatmap_mip_gallery.png")


def plot_feature_space(res: Results) -> None:
    """Within-volume standardised potentials of all candidates: redundancy check."""
    table = res.rankings
    z = np.vstack([
        standardize_within_volume(group[[f"phi_{t}" for t in TERM_NAMES]].to_numpy())
        for _, group in table.groupby("volume_id")
    ])
    corr = stats.spearmanr(z).statistic
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    image = axes[0].imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    axes[0].set_xticks(range(4), TERM_NAMES)
    axes[0].set_yticks(range(4), TERM_NAMES)
    axes[0].grid(False)
    for (r, c), value in np.ndenumerate(corr):
        axes[0].text(c, r, f"{value:+.2f}", ha="center", va="center", fontsize=8,
                     color="white" if abs(value) > 0.6 and r != c else TEXT)
    fig.colorbar(image, ax=axes[0], shrink=0.8)
    axes[0].set_title(f"Spearman correlation between potentials\n(all {len(z)} candidates)")
    gt = table["volume_id"].isin(res.annotated).to_numpy()
    image_only = z[:, 1:] @ np.ones(3) / 3
    axes[1].scatter(z[~gt, 0], image_only[~gt], s=14, color=SERIES[0], alpha=0.5, edgecolor="none",
                    label="unannotated")
    sc = axes[1].scatter(z[gt, 0], image_only[gt], s=40, c=table.loc[gt, "dice"], cmap=SEQUENTIAL,
                         edgecolor=TEXT, linewidth=0.5, label="GT (fill = Dice)")
    fig.colorbar(sc, ax=axes[1], label="Dice", shrink=0.8)
    axes[1].set_xlabel("consensus energy (z, within tomogram)")
    axes[1].set_ylabel("image-only energy (mean z of app/edge/phys)")
    axes[1].set_title("Consensus vs image evidence")
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    save(fig, res.plots / "15_feature_space.png")


def make_all_plots(output_dir: str | Path) -> list[Path]:
    apply_style()
    res = Results(Path(output_dir))
    for function in (
        plot_ablation, plot_energy_vs_dice, plot_term_correlation, plot_loto_weights,
        plot_selection_strip, plot_energy_breakdown, plot_rank_overview, plot_triage_queue,
        plot_risk_validation, plot_localization_roc, plot_triage_efficiency,
        plot_localization_summary, plot_error_overlays, plot_heatmap_gallery, plot_feature_space,
    ):
        try:
            function(res)
        except Exception as error:  # one broken figure must not lose the others
            print(f"  plot {function.__name__} failed: {error!r}")
    paths = sorted(res.plots.glob("*.png"))
    print(f"  wrote {len(paths)} figures to {res.plots}")
    return paths


if __name__ == "__main__":
    import sys
    make_all_plots(sys.argv[1] if len(sys.argv) > 1 else "results/cryoet_crfqa")
