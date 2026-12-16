"""End-to-end CRF-QA pipeline for the Synaptic Vesicles CryoET dataset.

Pass 1  score every candidate of every tomogram with the four CRF potentials.
        Calibrate w1..w4 on the GT subset (Leave-One-Tomogram-Out) + ablations.
Pass 2  spatial error heatmap (.mrc), Top-3 ROIs and, for GT tomograms,
        voxel AUROC / triage-efficiency of the map for the selected candidate.
Report  rankings, submission CSV, triage queue, ablation table, plots.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CRFQAConfig
from .crf_energy import TERM_NAMES, ContrastModel, prediction_reliability, score_predictions
from .loaders import (
    VolumeEntry,
    discover_cryoet_volumes,
    load_binary_mask,
    normalize_volume,
    read_volume,
    write_mrc,
)
from .metrics import dice_scores, histogram_counts, roc_from_counts, triage_curve
from .ranker import ABLATION_METHODS, energy_scores, evaluate_methods, fit_pairwise_weights
from .spatial import spatial_error_maps
from .triage import propose_rois, risk_table, roi_capture

MAP_NAMES = ("heatmap", "edge_residual", "belief_shift", "disagreement")


def _load(entry: VolumeEntry, config: CRFQAConfig):
    image = normalize_volume(read_volume(entry.image_path), config.preprocess.clip_percentiles)
    predictions = np.stack([load_binary_mask(p, image.shape) for _, p in entry.predictions])
    reference = (
        load_binary_mask(entry.ground_truth_path, image.shape)
        if entry.ground_truth_path is not None else None
    )
    return image, predictions, reference


# --------------------------------------------------------------------------- #
# Pass 1: energies
# --------------------------------------------------------------------------- #
def score_volume(entry: VolumeEntry, config: CRFQAConfig, cache_dir: Path) -> dict:
    cache = cache_dir / f"{entry.volume_id}_energy.json"
    if cache.is_file():
        record = json.loads(cache.read_text())
        if record.get("candidate_ids") == entry.candidate_ids:
            return record
    started = time.perf_counter()
    image, predictions, reference = _load(entry, config)
    result = score_predictions(image, predictions, config.energy, config.preprocess)
    record = {
        "volume_id": entry.volume_id,
        "shape": list(image.shape),
        "candidate_ids": entry.candidate_ids,
        "candidate_files": [p.name for _, p in entry.predictions],
        "features": result.features.tolist(),
        "diagnostics": result.diagnostics,
        "gradient_sigma": result.gradient_sigma,
        "dice": dice_scores(predictions, reference).tolist() if reference is not None else None,
        "seconds": time.perf_counter() - started,
    }
    cache.write_text(json.dumps(record))
    print(f"  scored {entry.volume_id} ({record['seconds']:.0f}s)", flush=True)
    return record


# --------------------------------------------------------------------------- #
# Pass 2: spatial maps, ROIs, localisation metrics
# --------------------------------------------------------------------------- #
def _preview_slice(rois: list[dict], error: np.ndarray | None, heatmap: np.ndarray) -> int:
    if error is not None and error.any():
        return int(np.argmax(error.sum(axis=(1, 2))))
    if rois:
        return int((rois[0]["start_zyx"][0] + rois[0]["end_zyx"][0]) // 2)
    return int(np.argmax(heatmap.sum(axis=(1, 2))))


def map_volume(
    entry: VolumeEntry, selected: int, config: CRFQAConfig, output_dir: Path
) -> dict:
    cache = output_dir / "cache" / f"{entry.volume_id}_spatial.json"
    if cache.is_file():
        record = json.loads(cache.read_text())
        if record.get("selected_index") == selected:
            return record
    started = time.perf_counter()
    image, predictions, reference = _load(entry, config)
    contrast = ContrastModel.build(image, config.preprocess, config.energy)
    weights = prediction_reliability(predictions)
    maps = spatial_error_maps(contrast, predictions, weights, selected, config.energy, config.spatial)
    heatmap = maps["heatmap"]
    write_mrc(output_dir / "error_maps" / f"{entry.volume_id}_heatmap.mrc",
              heatmap, config.data.voxel_size_angstrom)
    rois = propose_rois(heatmap, config.triage.roi_count, tuple(config.triage.roi_window_zyx),
                        config.triage.roi_downsample)
    record: dict = {
        "volume_id": entry.volume_id,
        "selected_index": selected,
        "selected_candidate": entry.candidate_ids[selected],
        "rois": rois,
        "heatmap_path": str(output_dir / "error_maps" / f"{entry.volume_id}_heatmap.mrc"),
        "heatmap_mean": float(heatmap.mean()),
        "heatmap_p99": float(np.percentile(heatmap[::2, ::2, ::2], 99)),
    }
    mask = predictions[selected]
    error = None
    if reference is not None:
        error = mask ^ reference
        false_negative = reference & ~mask
        localisation = {}
        for name in MAP_NAMES:
            positives, negatives, _ = histogram_counts(maps[name], error)
            fpr, tpr, auroc = roc_from_counts(positives, negatives)
            fractions, capture = triage_curve(maps[name], error)
            keep = np.linspace(0, len(fpr) - 1, 256).astype(int)
            localisation[name] = {
                "auroc": auroc,
                "roc_fpr": fpr[keep].tolist(),
                "roc_tpr": tpr[keep].tolist(),
                "triage_fraction": fractions.tolist(),
                "triage_capture": capture.tolist(),
                "capture_at_5pct": float(np.interp(0.05, fractions, capture)),
            }
        record["localization"] = localisation
        record["error_fraction"] = float(error.mean())
        record["false_negative_fraction_of_error"] = float(false_negative.sum() / max(error.sum(), 1))
        record.update(roi_capture(rois, error))
    # Small 2D previews for plotting (avoids reloading 100 MB volumes later).
    z = _preview_slice(rois, error, heatmap)
    previews = {
        "z": z,
        "image": image[z],
        "mask": mask[z],
        "consensus_all": predictions[:, z].mean(axis=0),
        **{name: maps[name][z] for name in MAP_NAMES},
        "marginal": maps["marginal"][z],
        "heatmap_mip": heatmap.max(axis=0),
    }
    if reference is not None:
        previews["reference"] = reference[z]
    np.savez_compressed(output_dir / "previews" / f"{entry.volume_id}.npz", **previews)
    record["preview_z"] = z
    record["seconds"] = time.perf_counter() - started
    cache.write_text(json.dumps(record))
    print(f"  mapped {entry.volume_id} ({record['seconds']:.0f}s)", flush=True)
    return record


def _parallel(function, jobs: list[tuple], workers: int) -> list:
    if workers <= 1:
        return [function(*job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, *job) for job in jobs]
        return [future.result() for future in futures]


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_cryoet_qa(
    data_root: str | Path | None = None,
    output_dir: str | Path = "results/cryoet_qa",
    limit: int | None = None,
    config: CRFQAConfig | str | Path | None = None,
    workers: int | None = None,
    make_plots: bool = True,
) -> dict:
    """Score, calibrate, map and triage all CryoET tomograms; return the summary."""
    if not isinstance(config, CRFQAConfig):
        config = CRFQAConfig.from_toml(config)
    data_root = Path(data_root or config.data.root)
    output_dir = Path(output_dir)
    for sub in ("cache", "error_maps", "previews"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)
    workers = workers if workers is not None else max(1, min(3, (os.cpu_count() or 2) // 4))

    entries = discover_cryoet_volumes(data_root)
    if limit is not None:
        entries = entries[:limit]
    by_id = {entry.volume_id: entry for entry in entries}

    print(f"[1/3] Scoring {len(entries)} tomograms with {workers} worker(s)")
    records = _parallel(score_volume, [(e, config, output_dir / "cache") for e in entries], workers)
    annotated = [
        {"volume_id": r["volume_id"], "features": np.asarray(r["features"]), "dice": np.asarray(r["dice"])}
        for r in records if r["dice"] is not None
    ]

    print(f"[2/3] Calibrating on {len(annotated)} annotated tomogram(s) (LOTO-CV)")
    ablation = evaluate_methods(annotated, config.ranker) if annotated else {}
    weights = (
        fit_pairwise_weights(annotated, config.ranker) if len(annotated) >= 2
        else np.ones(len(TERM_NAMES)) / len(TERM_NAMES)
    )
    loto_selection = {
        fold["volume_id"]: fold["selected_index"]
        for fold in ablation.get("Calibrated CRF-QA", {}).get("folds", [])
    }

    rows = []
    selection = {}
    for record in records:
        features = np.asarray(record["features"])
        calibrated = energy_scores(features, weights)
        uncalibrated = energy_scores(features, np.ones(4) / 4)
        # GT tomograms use their held-out (LOTO) choice so localisation stays honest.
        selection[record["volume_id"]] = loto_selection.get(
            record["volume_id"], int(np.argmin(calibrated))
        )
        for index, candidate_id in enumerate(record["candidate_ids"]):
            rows.append({
                "volume_id": record["volume_id"],
                "candidate_id": candidate_id,
                "file": record["candidate_files"][index],
                **{f"phi_{name}": features[index, t] for t, name in enumerate(TERM_NAMES)},
                **record["diagnostics"][index],
                "uncalibrated_energy": uncalibrated[index],
                "calibrated_energy": calibrated[index],
                "dice": record["dice"][index] if record["dice"] is not None else np.nan,
            })
    rankings = pd.DataFrame(rows)
    for column, rank in (("uncalibrated_energy", "uncalibrated_rank"), ("calibrated_energy", "rank")):
        rankings[rank] = rankings.groupby("volume_id")[column].rank(method="first").astype(int)
    rankings["dice_rank"] = rankings.groupby("volume_id")["dice"].rank(ascending=False, method="first")
    rankings = rankings.sort_values(["volume_id", "rank"]).reset_index(drop=True)
    rankings.to_csv(output_dir / "candidate_rankings.csv", index=False)
    # Submission format requested by the organisers: one "file" column, each
    # tomogram's variants listed best -> worst.
    rankings[["file"]].to_csv(output_dir / "submission_cryoet_rankings.csv", index=False)

    risk = risk_table(rankings, weights, config.triage.risk_lambda)

    print(f"[3/3] Spatial error maps + ROIs with {workers} worker(s)")
    spatial = _parallel(
        map_volume,
        [(by_id[vid], selection[vid], config, output_dir) for vid in sorted(selection)],
        max(1, workers - 1) if workers > 2 else workers,
    )
    spatial_by_id = {item["volume_id"]: item for item in spatial}
    for column in ("roi_1", "roi_2", "roi_3"):
        risk[column] = None
    risk["selected_candidate"] = risk["volume_id"].map(
        lambda v: spatial_by_id[v]["selected_candidate"])
    risk["heatmap_p99"] = risk["volume_id"].map(lambda v: spatial_by_id[v]["heatmap_p99"])
    for position, vid in enumerate(risk["volume_id"]):
        for k, roi in enumerate(spatial_by_id[vid]["rois"][:3]):
            risk.at[position, f"roi_{k + 1}"] = (
                f"z{roi['start_zyx'][0]}-{roi['end_zyx'][0]} "
                f"y{roi['start_zyx'][1]}-{roi['end_zyx'][1]} "
                f"x{roi['start_zyx'][2]}-{roi['end_zyx'][2]}"
            )
    best_dice = rankings.groupby("volume_id")["dice"].max()
    risk["best_available_dice"] = risk["volume_id"].map(best_dice)
    risk.to_csv(output_dir / "triage_queue.csv", index=False)

    ablation_table = pd.DataFrame([
        {"method": name, **{k: v for k, v in values.items() if k != "folds"}}
        for name, values in ablation.items()
    ])
    if not ablation_table.empty:
        k = rankings.groupby("volume_id").size().mean()
        ablation_table = pd.concat([ablation_table, pd.DataFrame([{
            "method": "Random (expected)", "top1_accuracy": 1 / k, "spearman": 0.0, "kendall_tau": 0.0,
        }])], ignore_index=True)
        ablation_table.to_csv(output_dir / "ablation_table.csv", index=False)
    localisation_rows = [
        {"volume_id": item["volume_id"], "map": name, "auroc": loc["auroc"],
         "capture_at_5pct": loc["capture_at_5pct"],
         "roi_error_capture": item.get("roi_error_capture"),
         "roi_volume_fraction": item.get("roi_volume_fraction")}
        for item in spatial if "localization" in item
        for name, loc in item["localization"].items()
    ]
    if localisation_rows:
        pd.DataFrame(localisation_rows).to_csv(output_dir / "localization_metrics.csv", index=False)

    summary = _json_safe({
        "dataset": "Synaptic Vesicles CryoET",
        "volumes_scored": len(records),
        "annotated_volumes": [a["volume_id"] for a in annotated],
        "calibrated_weights": dict(zip(TERM_NAMES, weights.tolist())),
        "ablation": {
            name: {k: v for k, v in values.items() if k != "folds"} | {"folds": values["folds"]}
            for name, values in ablation.items()
        },
        "methods": [m.name for m in ABLATION_METHODS],
        "localization": {
            item["volume_id"]: {
                name: {"auroc": loc["auroc"], "capture_at_5pct": loc["capture_at_5pct"]}
                for name, loc in item["localization"].items()
            } | {"roi_error_capture": item["roi_error_capture"],
                 "roi_volume_fraction": item["roi_volume_fraction"]}
            for item in spatial if "localization" in item
        },
        "triage_queue": risk.to_dict(orient="records"),
        "regions_of_interest": {item["volume_id"]: item["rois"] for item in spatial},
        "config": config.to_dict(),
    })
    (output_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))

    if make_plots:
        from .plots import make_all_plots
        make_all_plots(output_dir)
    print(f"Done. Outputs in {output_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="CRF-QA for Synaptic Vesicles CryoET")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/cryoet_qa"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--limit", type=int, help="Score only the first N tomograms.")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    run_cryoet_qa(args.data_dir, args.output_dir, args.limit, args.config, args.workers,
                  not args.no_plots)


if __name__ == "__main__":
    main()
