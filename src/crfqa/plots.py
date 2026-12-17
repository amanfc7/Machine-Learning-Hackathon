"""All CRF-QA result figures, generated from the pipeline's output folder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
from scipy import stats

from .crf_energy import TERM_NAMES
from .plot_style import (
    DIVERGING, ERROR_CMAP, HEAT, NEUTRAL, SEQUENTIAL, SERIES, TERM_COLORS, TEXT, TEXT_2,
    apply_style, image_axis, plt, save,
)
from .ranker import CALIBRATED, standardize_within_volume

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
    "Image-only CRF": SERIES[6],
    "CRF-QA": SERIES[7],
    "CRF-QA (calibrated)": SERIES[4],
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
        self.annotated = self.summary.get("validation_volumes", [])
        self.validation = {
            vid: json.loads((self.dir / "cache" / f"{vid}_validation.json").read_text())
            for vid in self.annotated
            if (self.dir / "cache" / f"{vid}_validation.json").is_file()
        }
        self.weights = np.asarray([self.summary["term_weights"][t] for t in TERM_NAMES])
        self.dataset = self.summary.get("dataset", "CryoET")
        self.unit = "image" if self.summary.get("dataset_key") == "fibsem" else "tomogram"
        # Per-volume panels show at most 6 GT volumes (FIB-SEM validates all 169 images).
        ids = sorted(self.validation)
        picks = np.unique(np.linspace(0, len(ids) - 1, min(6, len(ids))).astype(int)) if ids else []
        self.shown = [ids[i] for i in picks]
        self.k = int(self.rankings.groupby("volume_id").size().max())
        self.plots = self.dir / "plots"
        self.plots.mkdir(exist_ok=True)

    def preview(self, volume_id: str) -> dict | None:
        path = self.dir / "previews" / f"{volume_id}.npz"
        if not path.is_file():
            return None
        preview = dict(np.load(path))
        gt_path = self.dir / "previews" / f"{volume_id}_gt.npz"
        if gt_path.is_file():  # validation-only overlay
            preview["reference"] = np.load(gt_path)["reference"]
        return preview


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
        bars = ax.barh(y, np.nan_to_num(values), height=0.62, color=colors)
        for bar, method in zip(bars, methods):
            if method == CALIBRATED:  # GT-fitted: hatched so it never reads as the GT-free method
                bar.set_hatch("///")
                bar.set_edgecolor("white")
        pad = 0.015 * max(np.nanmax(np.abs(values)), 1e-9)
        digits = 3 if np.nanmax(np.abs(values)) < 0.1 else 2
        for yi, value in zip(y, values):
            if np.isfinite(value):
                # Negative bars: label sits right of the zero line so it never hits the tick labels.
                ax.text(max(value, 0) + pad, yi, f"{value:.{digits}f}",
                        va="center", ha="left", fontsize=7, color=TEXT)
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, methods)
    fig.suptitle(f"{res.dataset}: validation on {len(res.annotated)} ground-truth {res.unit}s — solid bars: fixed "
                 "equal weights, nothing fitted; hatched: weights fitted to GT (leave-one-out)",
                 color=TEXT, fontsize=10)
    fig.tight_layout()
    save(fig, res.plots / "01_ablation_ranking_metrics.png")


def plot_energy_vs_dice(res: Results) -> None:
    gt = res.rankings[res.rankings["volume_id"].isin(res.shown)]
    if gt.empty:
        return
    volumes = list(res.shown)
    rows = list(TERM_NAMES) + ["CRF-QA"]
    fig, axes = plt.subplots(len(rows), len(volumes), figsize=(3.0 * len(volumes), 2.3 * len(rows)),
                             squeeze=False)
    for c, vid in enumerate(volumes):
        group = gt[gt["volume_id"] == vid]
        for r, term in enumerate(rows):
            ax = axes[r, c]
            column = "energy" if term == "CRF-QA" else f"phi_{term}"
            color = SERIES[7] if term == "CRF-QA" else TERM_COLORS[term]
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
    rows = list(TERM_NAMES) + ["image-only", "CRF-QA"]
    image_weights = res.weights * np.array([0, 1, 1, 1])
    image_weights = image_weights / image_weights.sum()
    matrix = np.zeros((len(rows), len(volumes)))
    for c, vid in enumerate(volumes):
        group = gt[gt["volume_id"] == vid]
        image_energy = standardize_within_volume(group[[f"phi_{t}" for t in TERM_NAMES]].to_numpy()) @ image_weights
        for r, term in enumerate(rows):
            values = {"CRF-QA": group["energy"].to_numpy(), "image-only": image_energy}.get(
                term, group.get(f"phi_{term}"))
            matrix[r, c] = stats.spearmanr(-np.asarray(values), group["dice"]).statistic
    mean_column = np.nanmean(matrix, axis=1)
    keep = [volumes.index(v) for v in res.shown]
    volumes = [volumes[i] for i in keep]
    matrix = np.c_[matrix[:, keep], mean_column]
    fig, ax = plt.subplots(figsize=(1.2 * (len(volumes) + 1) + 2.5, 0.55 * len(rows) + 1.5))
    image = ax.imshow(matrix, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(volumes) + 1), volumes + [f"mean (n={len(res.annotated)})"])
    ax.set_yticks(range(len(rows)), [f"φ_{t}" if t in TERM_NAMES else f"E {t}" for t in rows])
    ax.grid(False)
    for (r, c), value in np.ndenumerate(matrix):
        ax.text(c, r, f"{value:+.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(value) > 0.6 else TEXT)
    ax.axvline(len(volumes) - 0.5, color="white", linewidth=3)
    fig.colorbar(image, ax=ax, label="Spearman ρ (−energy vs Dice)", shrink=0.8)
    ax.set_title(f"Per-{res.unit} rank correlation of each potential with ground-truth Dice")
    save(fig, res.plots / "03_term_rank_correlation_heatmap.png")


def plot_calibrated_weights(res: Results) -> None:
    """Weights of the GT-fitted comparison method: per leave-one-out fold and on all GT volumes."""
    calibrated = res.summary.get("ablation", {}).get(CALIBRATED)
    if not calibrated:
        return
    folds = calibrated["volumes"]
    final = np.asarray(calibrated["weights"])
    x = np.arange(len(TERM_NAMES))
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    if len(folds) <= 12:
        labels = [f"held out {f['volume_id']}" for f in folds] + ["all GT (submission)"]
        weights = [np.asarray(f["fold_weights"]) for f in folds] + [final]
        width = 0.8 / len(weights)
        for k, (label, w) in enumerate(zip(labels, weights)):
            last = k == len(weights) - 1
            ax.bar(x - 0.4 + width * (k + 0.5), w, width * 0.92,
                   color=[TERM_COLORS[t] for t in TERM_NAMES], alpha=1.0 if last else 0.45,
                   edgecolor=TEXT if last else "white", linewidth=0.8 if last else 0.3)
        ax.set_title("CRF-QA (calibrated): fitted weights per leave-one-out fold (pale) and on all GT (outlined)")
    else:
        data = np.asarray([f["fold_weights"] for f in folds])
        parts = ax.boxplot(data, positions=x, widths=0.5, patch_artist=True, showfliers=False)
        for box, term in zip(parts["boxes"], TERM_NAMES):
            box.set_facecolor(TERM_COLORS[term])
            box.set_alpha(0.6)
        for median in parts["medians"]:
            median.set_color(TEXT)
        ax.scatter(x, final, marker="D", s=40, color=TEXT, zorder=3, label="all GT (submission)")
        ax.set_title(f"CRF-QA (calibrated): fitted weights over {len(folds)} leave-one-out folds")
    ax.axhline(0.25, color=NEUTRAL, linestyle=":", linewidth=0.8, label="fixed CRF-QA weight ¼")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xticks(x, TERM_NAMES)
    ax.set_ylabel("weight (sums to 1)")
    ax.grid(axis="x", visible=False)
    save(fig, res.plots / "04_calibrated_weights.png")


def plot_selection_strip(res: Results) -> None:
    gt = res.rankings[res.rankings["volume_id"].isin(res.annotated)]
    folds = res.summary.get("ablation", {})
    if gt.empty or not folds:
        return
    shown = [m for m in ("Consensus-only", "Image-only CRF", "CRF-QA", CALIBRATED)
             if m in folds and folds[m]["volumes"]]
    markers = {"Consensus-only": "s", "Image-only CRF": "D", "CRF-QA": "*", CALIBRATED: "P"}
    volumes = list(res.shown)
    fig, ax = plt.subplots(figsize=(1.6 * len(volumes) + 3, 4.2))
    for c, vid in enumerate(volumes):
        # Candidate order in folds follows the energy-cache order (sorted candidate ids).
        group = gt[gt["volume_id"] == vid].sort_values("candidate_id")
        dice = group["dice"].to_numpy()
        ax.scatter(np.full(len(dice), c), dice, s=36, color=NEUTRAL, edgecolor="white", zorder=2,
                   label="candidate" if c == 0 else None)
        for k, method in enumerate(shown):
            fold = next(f for f in folds[method]["volumes"] if f["volume_id"] == vid)
            offset = (k - 1) * 0.14
            ax.scatter(c + offset + 0.25, dice[fold["selected_index"]], s={"*": 90, "P": 80}.get(markers[method], 46),
                       marker=markers[method], color=METHOD_COLORS[method], edgecolor="white",
                       linewidth=1.0, zorder=3, label=method if c == 0 else None)
    ax.set_xticks(range(len(volumes)), volumes)
    ax.set_ylabel("Dice vs ground truth")
    ax.set_title(f"Which candidate each method selects among the {res.k} supplied predictions")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.grid(axis="x", visible=False)
    save(fig, res.plots / "05_selected_candidate_dice.png")


def plot_energy_breakdown(res: Results) -> None:
    """Energy decomposition w_t * z_t per candidate (dashboard-style bars)."""
    volumes = list(res.shown[:5]) or list(res.triage["volume_id"].head(4))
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
    fig.suptitle("Energy breakdown per candidate, fixed equal weights (rank #1 at top; lower total = better)",
                 y=1.03, color=TEXT, fontsize=11)
    fig.tight_layout()
    save(fig, res.plots / "06_energy_breakdown.png")


def plot_rank_overview(res: Results) -> None:
    """Within-tomogram energy for every candidate of all tomograms."""
    order = list(res.triage["volume_id"])[:60]  # at most 60 rows, highest risk first
    table = res.rankings[res.rankings["volume_id"].isin(order)].copy()
    table["slot"] = table.groupby("volume_id")["candidate_id"].rank(method="first").astype(int) - 1
    pivot = table.pivot(index="volume_id", columns="slot", values="energy").reindex(sorted(order))
    rank = table.pivot(index="volume_id", columns="slot", values="rank").reindex(sorted(order))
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
    fig.colorbar(image, ax=ax, label="energy (blue = better)", shrink=0.5)
    ax.set_title("CRF energy of every candidate (★ = selected)"
                 + (f" — {len(order)} highest-risk {res.unit}s" if len(res.triage) > len(order) else ""))
    save(fig, res.plots / "07_all_tomograms_energy_matrix.png")


# --------------------------------------------------------------------------- #
# Triage
# --------------------------------------------------------------------------- #
def plot_triage_queue(res: Results) -> None:
    table = res.triage.head(50).sort_values("risk_score", ascending=True)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 0.2 * len(table) + 1.8),
                                  gridspec_kw={"width_ratios": [1.2, 1]})
    colors = [SERIES[7] if v in res.annotated else SERIES[0] for v in table["volume_id"]]
    ax.barh(range(len(table)), table["risk_score"], color=colors, height=0.7)
    ax.set_yticks(range(len(table)), table["volume_id"], fontsize=6)
    ax.set_xlabel("Risk(x) = Var_k E + λ·min_k E   (unit-scaled components)")
    ax.set_title("Tier-1 triage queue (top = review first)"
                 + (f" — top 50 of {len(res.triage)}" if len(res.triage) > 50 else ""))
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
        fold = next(f for f in res.summary["ablation"]["CRF-QA"]["volumes"] if f["volume_id"] == vid)
        regret.append(fold["dice_regret"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, y, label in ((axes[0], 1 - table["best_available_dice"], "1 − best available Dice"),
                         (axes[1], regret, "Dice regret of selected candidate")):
        ax.scatter(table["risk_score"], y, s=60, color=SERIES[7], edgecolor="white", zorder=3)
        if len(table) <= 12:
            for x_, y_, v in zip(table["risk_score"], y, table["volume_id"]):
                ax.annotate(v, (x_, y_), textcoords="offset points", xytext=(5, 3), fontsize=7)
        rho = stats.spearmanr(table["risk_score"], y).statistic
        ax.set_xlabel("risk score")
        ax.set_ylabel(label)
        ax.set_title(f"Spearman ρ = {rho:+.2f} (n = {len(table)})")
    fig.suptitle(f"Does the unsupervised risk score anticipate quality problems? (GT {res.unit}s only)",
                 color=TEXT, fontsize=11)
    fig.tight_layout()
    save(fig, res.plots / "09_risk_vs_ground_truth.png")


# --------------------------------------------------------------------------- #
# Error localisation
# --------------------------------------------------------------------------- #
def _localized(res: Results) -> dict:
    """GT volumes whose selected candidate has errors (localisation is undefined otherwise)."""
    return {v: item for v, item in res.validation.items() if item.get("localization")}


def plot_localization_roc(res: Results) -> None:
    items = _localized(res)
    if not items:
        return
    volumes = [v for v in res.shown if v in items] or sorted(items)[:6]
    fig, axes = plt.subplots(1, len(volumes) + 1, figsize=(3.3 * (len(volumes) + 1), 3.6), sharey=True)
    grid = np.linspace(0, 1, 201)
    mean_tpr = {name: [np.interp(grid, np.asarray(items[v]["localization"][name]["roc_fpr"]),
                                 np.asarray(items[v]["localization"][name]["roc_tpr"])) for v in items]
                for name in MAP_LABELS}
    for ax, vid in zip(axes, volumes):
        for name, label in MAP_LABELS.items():
            loc = items[vid]["localization"][name]
            fpr, tpr = np.asarray(loc["roc_fpr"]), np.asarray(loc["roc_tpr"])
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
    ax.set_title(f"mean over {len(items)} GT {res.unit}s")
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
            ax.fill_between(fractions * 100, np.percentile(curves, 10, axis=0) * 100,
                            np.percentile(curves, 90, axis=0) * 100,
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
                 f"(mean, band = 10–90th percentile over {len(items)} GT {res.unit}s)", color=TEXT, fontsize=11)
    fig.tight_layout()
    save(fig, res.plots / "11_triage_efficiency.png")


def plot_localization_summary(res: Results) -> None:
    items = _localized(res)
    if not items:
        return
    if len(items) > 8:
        _localization_distribution(res, items)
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
    axes[2].set_title("Tier-2 ROI proposals")
    axes[2].legend(fontsize=7)
    axes[2].grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, res.plots / "12_localization_summary.png")


def _localization_distribution(res: Results, items: dict) -> None:
    """Many GT images (FIB-SEM): distributions instead of per-image bars."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    names = list(MAP_LABELS)
    for ax, key, title in ((axes[0], "auroc", "voxel AUROC"),
                           (axes[1], "capture_at_5pct", "% of error captured in top-5% pixels")):
        data = [[items[v]["localization"][n][key] * (100 if key != "auroc" else 1) for v in items] for n in names]
        parts = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False)
        for box, name in zip(parts["boxes"], names):
            box.set_facecolor(MAP_COLORS[name])
            box.set_alpha(0.75)
        for median in parts["medians"]:
            median.set_color(TEXT)
        ax.set_xticks(range(1, len(names) + 1), [MAP_LABELS[n].replace(" (baseline)", "\n(baseline)") for n in names],
                      fontsize=7)
        ax.set_title(f"{title} (n = {len(items)})")
        ax.grid(axis="x", visible=False)
    axes[0].axhline(0.5, color=NEUTRAL, linestyle=":", linewidth=0.8)
    capture = np.array([items[v]["roi_error_capture"] * 100 for v in items])
    volume = np.array([items[v]["roi_volume_fraction"] * 100 for v in items])
    axes[2].scatter(volume, capture, s=14, color=SERIES[0], alpha=0.6, edgecolor="none")
    axes[2].axline((0, 0), slope=1, color=NEUTRAL, linestyle=":", linewidth=0.8, label="random placement")
    axes[2].set_xlabel("% of image inside Top-3 ROIs")
    axes[2].set_ylabel("% of true errors inside Top-3 ROIs")
    axes[2].set_title(f"Tier-2 ROIs (median capture {np.median(capture):.0f}% of errors)")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    save(fig, res.plots / "12_localization_summary.png")


def _label_edges(labels: np.ndarray) -> np.ndarray:
    """Boolean map of pixels where the label changes (works for binary and multi-class)."""
    edges = np.zeros(labels.shape, dtype=bool)
    edges[:-1] |= labels[:-1] != labels[1:]
    edges[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return edges


def _draw_rois(ax, rois: list[dict], z: int | None, color: str = SERIES[2], scale: float = 1.0) -> None:
    for k, roi in enumerate(rois):
        (z0, y0, x0), (z1, y1, x1) = roi["start_zyx"], roi["end_zyx"]
        y0, x0, y1, x1 = y0 / scale, x0 / scale, y1 / scale, x1 / scale
        inside = z is None or z0 <= z < z1
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color,
                               linewidth=1.6 if inside else 0.8, linestyle="-" if inside else ":"))
        ax.text(x0 + 2, y0 + 10 / scale, f"ROI{k + 1}", color=color, fontsize=7, weight="bold")


def plot_error_overlays(res: Results) -> None:
    targets = list(res.shown[:5]) + [v for v in res.triage["volume_id"].head(3) if v not in res.shown[:5]]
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
        image_axis(axes[0], f"{res.unit} z={z}" if res.unit == "tomogram" else res.unit)
        axes[1].imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
        mask = preview["mask"]
        edges = _label_edges(mask)
        axes[1].imshow(np.ma.masked_where(~edges, edges), cmap=ListedColormap([SERIES[0]]),
                       interpolation="nearest")
        image_axis(axes[1], f"selected pred_{spatial['selected_candidate']}")
        axes[2].imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
        if has_gt:
            reference = preview["reference"]
            error = np.zeros(image.shape, dtype=np.uint8)
            if max(int(mask.max()), int(reference.max())) <= 1:
                error[(mask > 0) & (reference == 0)] = 1  # false positive
                error[(reference > 0) & (mask == 0)] = 2  # false negative
                title = "true error: FP orange / FN blue"
            else:
                error[mask != reference] = 1
                title = "true error: wrong class (orange)"
            axes[2].imshow(error, cmap=ERROR_CMAP, vmin=0, vmax=2, interpolation="nearest")
            image_axis(axes[2], title)
        else:
            axes[2].imshow(1 - preview["consensus_all"], cmap=SEQUENTIAL, vmin=0, vmax=1, alpha=0.8)
            image_axis(axes[2], "candidates disagreeing with selection (no GT)")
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
        scale = float(preview.get("heatmap_downsample", 1))
        _draw_rois(ax, res.spatial[vid]["rois"], None, color=SERIES[1], scale=scale)
        priority = int(res.triage.loc[res.triage["volume_id"] == vid, "review_priority"].iloc[0])
        image_axis(ax, f"#{priority} {vid}")
    for ax in axes.ravel()[len(volumes):]:
        ax.set_visible(False)
    fig.suptitle("Max-intensity projection of the CRF-QA heatmap with Top-3 ROIs — 12 highest-risk "
                 f"{res.unit}s", color=TEXT, fontsize=11)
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
    axes[1].set_xlabel(f"consensus energy (z, within {res.unit})")
    axes[1].set_ylabel("image-only energy (mean z of app/edge/phys)")
    axes[1].set_title("Consensus vs image evidence")
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    save(fig, res.plots / "15_feature_space.png")


def make_all_plots(output_dir: str | Path) -> list[Path]:
    apply_style()
    res = Results(Path(output_dir))
    for function in (
        plot_ablation, plot_energy_vs_dice, plot_term_correlation, plot_calibrated_weights,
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
