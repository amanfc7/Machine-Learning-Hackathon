"""Exploratory analysis of the Synaptic Vesicles CryoET dataset.

Computes per-tomogram statistics (intensity, candidate foreground, component
morphology, inter-candidate agreement, GT-based degradation taxonomy, membrane
profiles, missing-wedge anisotropy) and saves analysis plots.

    uv run python scripts/analyze_cryoet_data.py \
        [--data-dir data/CryoET_Synaptic_Vesicle] [--output-dir results/cryoet_data_analysis]

Statistics are cached in <output-dir>/stats so re-plotting is instant
(pass --recompute to refresh).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.crfqa.crf_energy import component_morphology  # noqa: E402
from src.crfqa.loaders import (  # noqa: E402
    VolumeEntry, discover_cryoet_volumes, estimate_gradient_noise, load_binary_mask,
    normalize_volume, read_volume,
)
from src.crfqa.plot_style import (  # noqa: E402
    NEUTRAL, SEQUENTIAL, SERIES, TEXT, TEXT_2, apply_style, image_axis, plt, save,
)

VOXEL_NM = 1.584
HIST_EDGES = np.linspace(-4, 4, 121)
SIZE_EDGES = np.logspace(0, 5, 41)
DEPTH_BINS = 40
PROFILE_RANGE = np.arange(-6, 9)
TYPE_STYLE = {  # colour (3 validated slots + neutral) and marker as secondary encoding
    "under-segmented (erosion/missed)": (SERIES[0], "v"),
    "over-segmented (dilation/merge)": (SERIES[1], "^"),
    "speckle noise": (SERIES[2], "X"),
    "mixed": (NEUTRAL, "o"),
}


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def _degradation_type(precision: float, recall: float, components: int, gt_components: int) -> str:
    if components > 3 * max(gt_components, 1):
        return "speckle noise"
    if precision > 0.98 and recall < 0.98:
        return "under-segmented (erosion/missed)"
    if recall > 0.98 and precision < 0.98:
        return "over-segmented (dilation/merge)"
    return "mixed"


def _depth_profile(mask: np.ndarray) -> np.ndarray:
    per_slice = mask.mean(axis=(1, 2))
    return np.interp(np.linspace(0, 1, DEPTH_BINS), np.linspace(0, 1, len(per_slice)), per_slice)


def _orthogonal_views(image: np.ndarray, reference: np.ndarray, sizes_threshold=(2000, 12000)) -> dict:
    labels, count = ndimage.label(reference)
    if count == 0:
        return {}
    sizes = np.bincount(labels.ravel())[1:]
    candidates = np.flatnonzero((sizes > sizes_threshold[0]) & (sizes < sizes_threshold[1]))
    label = (candidates[np.argmax(sizes[candidates])] if candidates.size else np.argmax(sizes)) + 1
    z, y, x = (int(round(c)) for c in ndimage.center_of_mass(labels == label))
    half = 24
    y0, x0 = max(0, y - half), max(0, x - half)
    crop = (slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half))
    return {
        "xy_image": image[z][crop], "xy_mask": reference[z][crop],
        "xz_image": image[:, y, crop[1]], "xz_mask": reference[:, y, crop[1]],
        "yz_image": image[:, crop[0], x], "yz_mask": reference[:, crop[0], x],
        "center_zyx": [z, y, x],
    }


def volume_statistics(entry: VolumeEntry, stats_dir: Path) -> dict:
    out = stats_dir / f"{entry.volume_id}.json"
    if out.is_file():
        return json.loads(out.read_text())
    raw = read_volume(entry.image_path).astype(np.float32)
    image = normalize_volume(raw)
    predictions = np.stack([load_binary_mask(p, image.shape) for _, p in entry.predictions])
    record: dict = {
        "volume_id": entry.volume_id,
        "shape": list(image.shape),
        "raw_mean": float(raw.mean()), "raw_std": float(raw.std()),
        "raw_p1": float(np.percentile(raw, 1)), "raw_p99": float(np.percentile(raw, 99)),
        "gradient_noise": estimate_gradient_noise(image),
        "histogram": np.histogram(image, HIST_EDGES)[0].tolist(),
        "candidate_ids": entry.candidate_ids,
        "has_gt": entry.ground_truth_path is not None,
    }
    del raw
    count = len(predictions)
    sizes = predictions.reshape(count, -1).sum(axis=1)
    agreement = np.eye(count)
    for a in range(count):
        for b in range(a + 1, count):
            agreement[a, b] = agreement[b, a] = 2 * np.count_nonzero(predictions[a] & predictions[b]) / max(
                sizes[a] + sizes[b], 1)
    record["pairwise_dice"] = agreement.tolist()
    candidates = []
    for k, mask in enumerate(predictions):
        component_sizes, sphericity = component_morphology(mask)
        candidates.append({
            "candidate_id": entry.candidate_ids[k],
            "foreground_fraction": float(mask.mean()),
            "components": int(component_sizes.size),
            "size_histogram": np.histogram(component_sizes, SIZE_EDGES)[0].tolist(),
            "fraction_in_fragments": float(component_sizes[component_sizes < 20].sum() / max(component_sizes.sum(), 1)),
        })
    record["candidates"] = candidates
    record["consensus_depth_profile"] = _depth_profile(predictions.mean(axis=0) >= 0.5).tolist()
    centre = image.shape[0] // 2
    record["_central_slice"] = image[centre, ::4, ::4]
    if entry.ground_truth_path is not None:
        reference = load_binary_mask(entry.ground_truth_path, image.shape)
        gt_sizes, gt_sphericity = component_morphology(reference)
        record["gt"] = {
            "foreground_fraction": float(reference.mean()),
            "components": int(gt_sizes.size),
            "size_histogram": np.histogram(gt_sizes, SIZE_EDGES)[0].tolist(),
            "sizes": gt_sizes.tolist(),
            "sphericity": gt_sphericity.tolist(),
            "depth_profile": _depth_profile(reference).tolist(),
        }
        for k, mask in enumerate(predictions):
            intersection = np.count_nonzero(mask & reference)
            precision = intersection / max(np.count_nonzero(mask), 1)
            recall = intersection / max(np.count_nonzero(reference), 1)
            candidates[k].update({
                "dice": 2 * intersection / max(np.count_nonzero(mask) + np.count_nonzero(reference), 1),
                "precision": precision,
                "recall": recall,
                "type": _degradation_type(precision, recall, candidates[k]["components"], gt_sizes.size),
            })
        smoothed = ndimage.gaussian_filter(image, (0.5, 1.0, 1.0))
        gradient = ndimage.gaussian_gradient_magnitude(image, (0.5, 1.0, 1.0))
        signed = ndimage.distance_transform_edt(~reference) - ndimage.distance_transform_edt(reference)
        signed = np.round(signed).astype(np.int16)
        intensity, gradient_profile = [], []
        for d in PROFILE_RANGE:
            shell = signed == d
            intensity.append(float(smoothed[shell].mean()) if shell.any() else np.nan)
            gradient_profile.append(float(gradient[shell].mean()) if shell.any() else np.nan)
        record["gt"]["profile_intensity"] = intensity
        record["gt"]["profile_gradient"] = gradient_profile
        record["gt"]["background_intensity"] = float(smoothed[signed > 10].mean())
        record["gt"]["background_gradient"] = float(gradient[signed > 10].mean())
        views = _orthogonal_views(image, reference)
        record["_views"] = views
        del smoothed, gradient, signed
    arrays = {key: record.pop(key) for key in list(record) if key.startswith("_")}
    flat = {"central_slice": arrays["_central_slice"]}
    for key, value in arrays.get("_views", {}).items():
        if key != "center_zyx":
            flat[f"view_{key}"] = value
    np.savez_compressed(stats_dir / f"{entry.volume_id}_arrays.npz", **flat)
    out.write_text(json.dumps(record))
    print(f"  analysed {entry.volume_id}", flush=True)
    return record


def collect(entries: list[VolumeEntry], stats_dir: Path, workers: int) -> list[dict]:
    if workers <= 1:
        return [volume_statistics(e, stats_dir) for e in entries]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(volume_statistics, entries, [stats_dir] * len(entries)))


def candidate_table(records: list[dict]) -> pd.DataFrame:
    rows = []
    for record in records:
        for candidate in record["candidates"]:
            rows.append({"volume_id": record["volume_id"], "has_gt": record["has_gt"],
                         **{k: v for k, v in candidate.items() if k != "size_histogram"}})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_overview(records, table, plots):
    ids = [r["volume_id"] for r in records]
    depth = [r["shape"][0] for r in records]
    noise = [r["gradient_noise"] for r in records]
    gt = [r["has_gt"] for r in records]
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    colors = [SERIES[7] if g else SERIES[0] for g in gt]
    axes[0].bar(range(len(ids)), depth, color=colors)
    axes[0].set_ylabel("z slices (×512×512)")
    axes[0].set_title("Tomogram depth (red = has GT)")
    axes[1].bar(range(len(ids)), noise, color=colors)
    axes[1].set_ylabel("MAD gradient noise σ")
    axes[1].set_title("Noise level of normalised tomogram (higher = noisier)")
    fg = table.groupby("volume_id")["foreground_fraction"]
    axes[2].vlines(range(len(ids)), fg.min().reindex(ids) * 100, fg.max().reindex(ids) * 100,
                   color=NEUTRAL, linewidth=2)
    axes[2].scatter(range(len(ids)), fg.median().reindex(ids) * 100, color=colors, s=22, zorder=3)
    gt_fg = {r["volume_id"]: r["gt"]["foreground_fraction"] * 100 for r in records if "gt" in r}
    axes[2].scatter([ids.index(v) for v in gt_fg], list(gt_fg.values()), marker="*", s=90,
                    color=TEXT, zorder=4, label="GT")
    axes[2].set_ylabel("% voxels labelled vesicle")
    axes[2].set_title("Candidate foreground fraction (line = min–max of 8 candidates, dot = median)")
    axes[2].legend()
    axes[2].set_xticks(range(len(ids)), [i.replace("CryoET", "") for i in ids], fontsize=7)
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, plots / "A01_dataset_overview.png")


def plot_montage(records, stats_dir, plots):
    columns = 8
    rows = int(np.ceil(len(records) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.0 * columns, 2.15 * rows), squeeze=False)
    for ax, record in zip(axes.ravel(), records):
        image = np.load(stats_dir / f"{record['volume_id']}_arrays.npz")["central_slice"]
        ax.imshow(image, cmap="gray", vmin=np.percentile(image, 1), vmax=np.percentile(image, 99))
        image_axis(ax, record["volume_id"] + (" (GT)" if record["has_gt"] else ""))
    for ax in axes.ravel()[len(records):]:
        ax.set_visible(False)
    fig.suptitle("Central z-slice of every tomogram (normalised, 4× downsampled)", color=TEXT)
    fig.tight_layout()
    save(fig, plots / "A02_tomogram_montage.png")


def plot_intensity(records, plots):
    centres = 0.5 * (HIST_EDGES[1:] + HIST_EDGES[:-1])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    densities = []
    for record in records:
        hist = np.asarray(record["histogram"], float)
        hist /= hist.sum() * np.diff(HIST_EDGES)
        densities.append(hist)
        axes[0].plot(centres, hist, color=NEUTRAL, linewidth=0.6, alpha=0.6)
    axes[0].plot(centres, np.mean(densities, axis=0), color=SERIES[0], linewidth=2, label="mean")
    axes[0].legend(handles=[Line2D([], [], color=NEUTRAL, lw=1, label="one tomogram"),
                            Line2D([], [], color=SERIES[0], lw=2, label="mean")])
    axes[0].set_xlabel("normalised intensity (z-score after 1–99% clip)")
    axes[0].set_ylabel("density")
    axes[0].set_title("Intensity distributions (clip spikes at ±tails)")
    ids = np.arange(len(records))
    axes[1].vlines(ids, [r["raw_p1"] for r in records], [r["raw_p99"] for r in records],
                   color=SERIES[0], linewidth=2)
    axes[1].scatter(ids, [r["raw_mean"] for r in records], color=TEXT, s=10, zorder=3)
    axes[1].set_xlabel("tomogram index")
    axes[1].set_ylabel("raw intensity")
    axes[1].set_title("Raw intensity range (p1–p99, dot = mean): strong inter-tomogram shifts")
    fig.tight_layout()
    save(fig, plots / "A03_intensity_distributions.png")


def plot_agreement(records, plots):
    ids = [r["volume_id"] for r in records]
    values = []
    for record in records:
        matrix = np.asarray(record["pairwise_dice"])
        values.append(matrix[np.triu_indices(len(matrix), 1)])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), gridspec_kw={"width_ratios": [2.4, 1, 1]})
    parts = axes[0].boxplot(values, widths=0.6, patch_artist=True, showfliers=False)
    for box, record in zip(parts["boxes"], records):
        box.set_facecolor(SERIES[7] if record["has_gt"] else "#cce3fd")
        box.set_edgecolor(TEXT_2)
    for median in parts["medians"]:
        median.set_color(TEXT)
    axes[0].set_xticks(range(1, len(ids) + 1), [i.replace("CryoET", "") for i in ids], fontsize=6)
    axes[0].set_ylabel("pairwise Dice between candidates")
    axes[0].set_title("Inter-candidate agreement per tomogram (red = GT)")
    examples = [r for r in records if r["has_gt"]][:2]
    for ax, record in zip(axes[1:], examples):
        matrix = np.asarray(record["pairwise_dice"])
        image = ax.imshow(matrix, cmap=SEQUENTIAL, vmin=0.6, vmax=1)
        ax.set_xticks(range(len(matrix)), record["candidate_ids"], rotation=90, fontsize=6)
        ax.set_yticks(range(len(matrix)), record["candidate_ids"], fontsize=6)
        ax.grid(False)
        ax.set_title(f"{record['volume_id']} pairwise Dice")
        fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    save(fig, plots / "A04_candidate_agreement.png")


def plot_degradation_taxonomy(table, plots):
    gt = table[table["has_gt"]]
    if gt.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for kind, (color, marker) in TYPE_STYLE.items():
        part = gt[gt["type"] == kind]
        if part.empty:
            continue
        axes[0].scatter(part["recall"], part["precision"], s=55, color=color, marker=marker,
                        edgecolor="white", linewidth=0.8, label=f"{kind} (n={len(part)})", zorder=3)
    axes[0].set_xlabel("recall")
    axes[0].set_ylabel("precision")
    axes[0].set_title("Candidate degradations vs GT (precision–recall)")
    axes[0].legend(fontsize=7, loc="lower left")
    volumes = sorted(gt["volume_id"].unique())
    for c, vid in enumerate(volumes):
        part = gt[gt["volume_id"] == vid]
        for _, row in part.iterrows():
            color, marker = TYPE_STYLE[row["type"]]
            axes[1].scatter(c, row["dice"], color=color, marker=marker, s=50, edgecolor="white", zorder=3)
    axes[1].set_xticks(range(len(volumes)), volumes)
    axes[1].set_ylabel("Dice vs GT")
    axes[1].set_title("Dice of the 8 candidates per GT tomogram (narrow range → hard ranking)")
    axes[1].grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, plots / "A05_degradation_taxonomy.png")


def plot_component_sizes(records, table, plots):
    centres = np.sqrt(SIZE_EDGES[1:] * SIZE_EDGES[:-1])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    gt_hist = np.sum([r["gt"]["size_histogram"] for r in records if "gt" in r], axis=0)
    by_type: dict[str, np.ndarray] = {}
    all_hist = np.zeros(len(centres))
    for record in records:
        for candidate in record["candidates"]:
            hist = np.asarray(candidate["size_histogram"], float)
            all_hist += hist
            if record["has_gt"]:
                by_type.setdefault(candidate["type"], np.zeros(len(centres)))
                by_type[candidate["type"]] += hist
    axes[0].step(centres, all_hist / all_hist.sum(), where="mid", color=SERIES[0], label="all candidates (47 tomograms)")
    axes[0].step(centres, gt_hist / gt_hist.sum(), where="mid", color=TEXT, label="ground truth (5 tomograms)")
    for ax in axes:
        ax.set_xscale("log")
        ax.axvline(20, color=NEUTRAL, linestyle=":", linewidth=1)
        ax.axvline(16000, color=NEUTRAL, linestyle=":", linewidth=1)
        ax.set_xlabel("component size (voxels, log)  — dotted: fragment / merge bounds")
    axes[0].set_ylabel("fraction of components")
    axes[0].set_title("Connected-component size distribution")
    axes[0].legend()
    for kind, hist in by_type.items():
        color, _ = TYPE_STYLE[kind]
        axes[1].step(centres, hist / max(hist.sum(), 1), where="mid", color=color, label=kind)
    axes[1].set_title("Component sizes by degradation type (GT tomograms)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, plots / "A06_component_size_distribution.png")


def plot_gt_morphology(records, plots):
    gt_records = [r for r in records if "gt" in r]
    if not gt_records:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sizes = np.concatenate([r["gt"]["sizes"] for r in gt_records])
    sphericity = np.concatenate([r["gt"]["sphericity"] for r in gt_records])
    axes[0].scatter(sizes, sphericity, s=8, color=SERIES[0], alpha=0.5, edgecolor="none")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("GT component size (voxels)")
    axes[0].set_ylabel("sphericity π^⅓(6V)^⅔ / A")
    axes[0].set_title("GT vesicle morphology: fragments (left) vs full vesicles (right)")
    vesicles = sizes[sizes >= 200]
    diameter = 2 * (3 * vesicles / (4 * np.pi)) ** (1 / 3) * VOXEL_NM
    axes[1].hist(diameter, bins=30, color=SERIES[0], edgecolor="white")
    axes[1].axvline(np.median(diameter), color=TEXT, linestyle="--", linewidth=1)
    axes[1].text(np.median(diameter), axes[1].get_ylim()[1] * 0.92, f"  median {np.median(diameter):.0f} nm",
                 fontsize=8)
    axes[1].set_xlabel("equivalent-sphere diameter of labelled voxels (nm, ≥ 200 voxels)")
    axes[1].set_ylabel("count")
    axes[1].set_title("Labelled-volume size (GT labels membrane shells,\nso true vesicle diameter is larger)")
    fig.tight_layout()
    save(fig, plots / "A07_gt_vesicle_morphology.png")


def plot_membrane_profile(records, plots):
    gt_records = [r for r in records if "gt" in r]
    if not gt_records:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for k, record in enumerate(gt_records):
        color = SERIES[k] if k < len(SERIES) else NEUTRAL
        axes[0].plot(PROFILE_RANGE, record["gt"]["profile_intensity"], color=color, marker="o",
                     markersize=4, label=record["volume_id"])
        axes[1].plot(PROFILE_RANGE, np.asarray(record["gt"]["profile_gradient"]) / record["gt"]["background_gradient"],
                     color=color, marker="o", markersize=4, label=record["volume_id"])
    for ax in axes:
        ax.axvline(0, color=TEXT_2, linewidth=0.8, linestyle="--")
        ax.set_xlabel("signed distance to GT surface (voxels; <0 inside)")
    axes[0].set_ylabel("mean smoothed intensity")
    axes[0].set_title("Intensity profile across the GT boundary")
    axes[1].axhline(1, color=NEUTRAL, linewidth=0.8, linestyle=":")
    axes[1].set_ylabel("gradient magnitude / background")
    axes[1].set_title("Edge strength peaks at the GT boundary (basis of φ_edge)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, plots / "A08_membrane_boundary_profile.png")


def plot_depth_profile(records, plots):
    depth = np.linspace(0, 100, DEPTH_BINS)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    profiles = np.asarray([r["consensus_depth_profile"] for r in records]) * 100
    for profile in profiles:
        ax.plot(depth, profile, color=NEUTRAL, linewidth=0.5, alpha=0.5)
    ax.plot(depth, profiles.mean(axis=0), color=SERIES[0], linewidth=2)
    ax.legend(handles=[Line2D([], [], color=NEUTRAL, lw=1, label="one tomogram (majority vote)"),
                       Line2D([], [], color=SERIES[0], lw=2, label="mean")])
    ax.set_xlabel("relative depth in z (%)")
    ax.set_ylabel("% voxels labelled vesicle")
    ax.set_title("Vesicle density through the slab (z-extent / missing-wedge effects)")
    save(fig, plots / "A09_depth_profile.png")


def plot_orthogonal_views(records, stats_dir, plots):
    gt_records = [r for r in records if "gt" in r]
    fig, axes = plt.subplots(len(gt_records), 3, figsize=(9, 3 * len(gt_records)), squeeze=False)
    for row, record in zip(axes, gt_records):
        arrays = np.load(stats_dir / f"{record['volume_id']}_arrays.npz")
        for ax, plane in zip(row, ("xy", "xz", "yz")):
            key = f"view_{plane}_image"
            if key not in arrays:
                ax.set_visible(False)
                continue
            image = arrays[key]
            ax.imshow(image, cmap="gray", vmin=np.percentile(image, 1), vmax=np.percentile(image, 99),
                      aspect="equal", interpolation="nearest")
            ax.contour(arrays[f"view_{plane}_mask"], levels=[0.5], colors=[SERIES[1]], linewidths=1)
            image_axis(ax, f"{record['volume_id']} {plane}")
    fig.suptitle("Orthogonal views through a GT vesicle (orange = GT membrane):\n"
                 "missing wedge removes vesicle tops/bottoms and smears along z", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, plots / "A10_missing_wedge_orthoviews.png")


def plot_fragments(table, plots):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].hist(np.log10(table["components"]), bins=40, color=SERIES[0], edgecolor="white")
    axes[0].set_xlabel("log10(# connected components per candidate)")
    axes[0].set_ylabel("candidates")
    axes[0].set_title("Component count: bimodal → speckle-noise candidates")
    axes[1].hist(table["fraction_in_fragments"] * 100, bins=40, color=SERIES[0], edgecolor="white")
    axes[1].set_xlabel("% foreground in fragments < 20 voxels")
    axes[1].set_title("Fragment mass per candidate (all 376 candidates)")
    fig.tight_layout()
    save(fig, plots / "A11_fragment_statistics.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/CryoET_Synaptic_Vesicle"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/cryoet_data_analysis"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    stats_dir = args.output_dir / "stats"
    plots = args.output_dir / "plots"
    stats_dir.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    if args.recompute:
        for path in stats_dir.glob("*"):
            path.unlink()
    entries = discover_cryoet_volumes(args.data_dir)
    if args.limit:
        gt_entries = [e for e in entries if e.ground_truth_path]
        entries = sorted({*entries[:args.limit], *gt_entries[:1]}, key=lambda e: e.volume_id)
    print(f"Analysing {len(entries)} tomograms ...")
    records = collect(entries, stats_dir, args.workers)
    table = candidate_table(records)
    table.to_csv(args.output_dir / "candidate_statistics.csv", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, dict))} | {"depth": r["shape"][0]}
                  for r in records]).to_csv(args.output_dir / "tomogram_statistics.csv", index=False)

    apply_style()
    for function, arguments in (
        (plot_overview, (records, table, plots)),
        (plot_montage, (records, stats_dir, plots)),
        (plot_intensity, (records, plots)),
        (plot_agreement, (records, plots)),
        (plot_degradation_taxonomy, (table, plots)),
        (plot_component_sizes, (records, table, plots)),
        (plot_gt_morphology, (records, plots)),
        (plot_membrane_profile, (records, plots)),
        (plot_depth_profile, (records, plots)),
        (plot_orthogonal_views, (records, stats_dir, plots)),
        (plot_fragments, (table, plots)),
    ):
        try:
            function(*arguments)
        except Exception as error:
            print(f"  plot {function.__name__} failed: {error!r}")
    print(f"Wrote {len(list(plots.glob('*.png')))} plots to {plots}")


if __name__ == "__main__":
    main()
