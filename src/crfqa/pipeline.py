"""End-to-end CRF-QA pipeline for the three challenge datasets.

METHOD (never reads ground truth)
  1. score every candidate of every volume/image with the four CRF potentials;
     rank with FIXED term weights (config) -> rankings + submission CSV
  2. spatial error heatmap + Top-3 ROIs for the top-ranked candidate;
     dataset risk score -> triage queue
VALIDATION (the only stage that reads ground truth: sample_groundtruth/ or key.csv)
  3. Dice of every candidate, ablation of term subsets, voxel AUROC / triage
     efficiency of the maps; appended to the reports afterwards.

Large volumes (placenta, 512^3) are streamed in z-slabs (``preprocess.slab_depth``)
with one global intensity normalisation, so memory stays bounded.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from .config import CRFQAConfig
from .crf_energy import TERM_NAMES, infer_classes, score_labels
from .datasets import discover, ensure_local, ground_truth_paths
from .loaders import (
    VolumeEntry,
    apply_normalization,
    load_labels,
    normalization_stats,
    read_slab,
    volume_depth,
    write_mrc,
)
from .ranker import ABLATION_METHODS, CALIBRATED, energy_scores, evaluate_methods, normalized_weights
from .spatial import spatial_label_maps
from .triage import propose_rois, risk_table
from .validation import validate_volume

MAP_NAMES = ("heatmap", "edge_residual", "belief_shift", "disagreement")
PREVIEW_HALF_DEPTH = 8


# --------------------------------------------------------------------------- #
# Slab-wise reading (image + candidates only; never ground truth)
# --------------------------------------------------------------------------- #
class VolumeReader:
    def __init__(self, entry: VolumeEntry, config: CRFQAConfig):
        self.entry = entry
        self.config = config
        self.depth = volume_depth(entry.image_path)
        self.stats = normalization_stats(entry.image_path, config.preprocess.clip_percentiles)
        slab = config.preprocess.slab_depth
        self.slab_depth = slab if 0 < slab < self.depth else self.depth

    def ranges(self) -> list[tuple[int, int]]:
        return [(z, min(z + self.slab_depth, self.depth)) for z in range(0, self.depth, self.slab_depth)]

    def image(self, z0: int, z1: int) -> np.ndarray:
        return apply_normalization(read_slab(self.entry.image_path, (z0, z1)), self.stats)

    def labels(self, z0: int, z1: int, shape: tuple[int, ...]) -> np.ndarray:
        return np.stack([load_labels(path, shape, (z0, z1)) for _, path in self.entry.predictions])


MAP_VERSION = 2  # bump when map/ROI computation changes (2: disjoint ROIs)


def _config_key(config: CRFQAConfig) -> str:
    return json.dumps(config.to_dict(), sort_keys=True)


def _block_mean(array: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return array
    factors = tuple(min(factor, n) for n in array.shape)
    padding = tuple((0, (-n) % f) for n, f in zip(array.shape, factors))
    padded = np.pad(array, padding, mode="edge")
    shape = []
    for n, f in zip(padded.shape, factors):
        shape += [n // f, f]
    return padded.reshape(shape).mean(axis=tuple(range(1, 2 * array.ndim, 2)), dtype=np.float32)


def _candidate_name(config: CRFQAConfig, path: Path) -> str:
    return f"{path.parent.name}/{path.name}" if config.data.dataset == "fibsem" else path.name


# --------------------------------------------------------------------------- #
# Method stage 1: energies
# --------------------------------------------------------------------------- #
def score_volume(entry: VolumeEntry, config: CRFQAConfig, cache_dir: Path) -> dict:
    cache = cache_dir / f"{entry.volume_id}_energy.json"
    key = _config_key(config)
    if cache.is_file():
        record = json.loads(cache.read_text())
        if record.get("candidate_ids") == entry.candidate_ids and record.get("config_key") == key:
            return record
    started = time.perf_counter()
    reader = VolumeReader(entry, config)
    classes = list(config.data.classes)
    features_sum, diagnostics_sum, voxels, sigmas = None, None, 0, []
    for z0, z1 in reader.ranges():
        image = reader.image(z0, z1)
        labels = reader.labels(z0, z1, image.shape)
        if not classes:  # inferred from the candidates only (needs whole volume)
            classes = infer_classes(labels)
        result = score_labels(image, labels, config.energy, config.preprocess, classes)
        weight = image.size
        features_sum = result.features * weight if features_sum is None else features_sum + result.features * weight
        diagnostics = [{k: float(v) * weight for k, v in d.items()} for d in result.diagnostics]
        diagnostics_sum = diagnostics if diagnostics_sum is None else [
            {k: total[k] + d[k] for k in total} for total, d in zip(diagnostics_sum, diagnostics)
        ]
        voxels += weight
        sigmas.append(result.gradient_sigma)
        del image, labels, result
    record = {
        "volume_id": entry.volume_id,
        "depth": reader.depth,
        "slabs": len(reader.ranges()),
        "classes": classes,
        "candidate_ids": entry.candidate_ids,
        "candidate_files": [_candidate_name(config, p) for _, p in entry.predictions],
        "features": (features_sum / voxels).tolist(),
        "diagnostics": [{k: v / voxels for k, v in d.items()} for d in diagnostics_sum],
        "gradient_sigma": float(np.mean(sigmas)),
        "config_key": key,
        "seconds": time.perf_counter() - started,
    }
    cache.write_text(json.dumps(record))
    print(f"  scored {entry.volume_id} ({record['seconds']:.0f}s)", flush=True)
    return record


# --------------------------------------------------------------------------- #
# Method stage 2: spatial maps + ROIs
# --------------------------------------------------------------------------- #
def _maps(reader: VolumeReader, z0: int, z1: int, selected: int, classes: list[int]):
    config = reader.config
    image = reader.image(z0, z1)
    labels = reader.labels(z0, z1, image.shape)
    maps = spatial_label_maps(image, labels, selected, classes, config.energy, config.preprocess,
                              config.spatial)
    return image, labels, maps


def map_volume(entry: VolumeEntry, selected: int, classes: list[int], config: CRFQAConfig,
               output_dir: Path) -> dict:
    cache = output_dir / "cache" / f"{entry.volume_id}_spatial.json"
    key = _config_key(config)
    if cache.is_file():
        record = json.loads(cache.read_text())
        if (record.get("selected_index") == selected and record.get("config_key") == key
                and record.get("version") == MAP_VERSION):
            return record
    started = time.perf_counter()
    reader = VolumeReader(entry, config)
    factor = max(1, config.spatial.export_downsample)
    pieces, last = [], None
    for z0, z1 in reader.ranges():
        image, labels, maps = _maps(reader, z0, z1, selected, classes)
        pieces.append(_block_mean(maps["heatmap"], factor))
        last = (z0, image, labels, maps)
    heatmap = np.concatenate(pieces, axis=0)
    del pieces
    if reader.depth == 1:
        heatmap_path = output_dir / "error_maps" / f"{entry.volume_id}_heatmap.tif"
        tifffile.imwrite(heatmap_path, heatmap[0].astype(np.float32), compression="zlib")
    else:
        heatmap_path = output_dir / "error_maps" / f"{entry.volume_id}_heatmap.mrc"
        write_mrc(heatmap_path, heatmap, config.data.voxel_size_angstrom * factor)
    window = tuple(max(1, int(np.ceil(w / factor))) for w in config.triage.roi_window_zyx)
    rois = propose_rois(heatmap, config.triage.roi_count, window,
                        max(1, config.triage.roi_downsample // factor))
    full_shape = (reader.depth, *last[1].shape[1:])
    for roi in rois:  # back to full-resolution voxel coordinates
        roi["start_zyx"] = [min(s * factor, n - 1) for s, n in zip(roi["start_zyx"], full_shape)]
        roi["end_zyx"] = [min(e * factor, n) for e, n in zip(roi["end_zyx"], full_shape)]
    # Preview slice is chosen by the method (centre of ROI 1), never by GT errors.
    z = (rois[0]["start_zyx"][0] + rois[0]["end_zyx"][0]) // 2 if rois else int(np.argmax(heatmap.sum(axis=(1, 2)))) * factor
    z = int(min(z, reader.depth - 1))
    if len(reader.ranges()) == 1:
        z_start, image, labels, maps = last
    else:
        del last
        z_start = max(0, z - PREVIEW_HALF_DEPTH)
        image, labels, maps = _maps(reader, z_start, min(reader.depth, z + PREVIEW_HALF_DEPTH + 1),
                                    selected, classes)
    local = z - z_start
    chosen = labels[selected, local]
    np.savez_compressed(
        output_dir / "previews" / f"{entry.volume_id}.npz",
        z=z, image=image[local], mask=chosen,
        consensus_all=(labels[:, local] == chosen).mean(axis=0),
        heatmap_mip=heatmap.max(axis=0), heatmap_downsample=factor,
        **{name: maps[name][local] for name in MAP_NAMES},
    )
    record = {
        "volume_id": entry.volume_id,
        "selected_index": selected,
        "selected_candidate": entry.candidate_ids[selected],
        "rois": rois,
        "heatmap_path": str(heatmap_path),
        "heatmap_mean": float(heatmap.mean()),
        "heatmap_p99": float(np.percentile(heatmap, 99)),
        "preview_z": z,
        "version": MAP_VERSION,
        "config_key": key,
        "seconds": time.perf_counter() - started,
    }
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


def _roi_text(roi: dict) -> str:
    (z0, y0, x0), (z1, y1, x1) = roi["start_zyx"], roi["end_zyx"]
    return f"z{z0}-{z1} y{y0}-{y1} x{x0}-{x1}"


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_cryoet_qa(
    data_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    limit: int | None = None,
    config: CRFQAConfig | str | Path | None = None,
    workers: int | None = None,
    make_plots: bool = True,
    validate: bool = True,
    fetch: bool = False,
) -> dict:
    """Run the GT-free method on all volumes of a dataset, then validate on its GT."""
    if not isinstance(config, CRFQAConfig):
        config = CRFQAConfig.from_toml(config)
    if data_root is not None:
        config.data.root = str(data_root)
    output_dir = Path(output_dir or f"results/{config.data.dataset}_crfqa")
    for sub in ("cache", "error_maps", "previews"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)
    workers = workers if workers is not None else max(1, min(3, (os.cpu_count() or 2) // 4))
    weights = normalized_weights(config.energy.term_weights)
    if fetch:
        ensure_local(config)

    entries = discover(config)
    counts = collections.Counter(len(entry.predictions) for entry in entries)
    if len(counts) > 1:  # often a sign of an incomplete download
        print(f"WARNING: volumes have different candidate counts {dict(sorted(counts.items()))}; "
              "check that the dataset is fully downloaded.", flush=True)
    if limit is not None:
        entries = entries[:limit]
    by_id = {entry.volume_id: entry for entry in entries}
    dataset_name = {"cryoet": "Synaptic Vesicles CryoET", "placenta": "Human Placenta sCT",
                    "fibsem": "FIB-SEM Lamella Milling"}.get(config.data.dataset, config.data.dataset)

    # ------------------------------------------------------------ METHOD
    print(f"[1/3] {dataset_name}: scoring {len(entries)} volume(s) with {workers} worker(s) "
          f"(fixed weights {np.round(weights, 3).tolist()}, no ground truth)")
    records = _parallel(score_volume, [(e, config, output_dir / "cache") for e in entries], workers)

    rows, selection = [], {}
    for record in records:
        features = np.asarray(record["features"])
        energy = energy_scores(features, weights)
        selection[record["volume_id"]] = int(np.argmin(energy))
        for index, candidate_id in enumerate(record["candidate_ids"]):
            rows.append({
                "volume_id": record["volume_id"],
                "candidate_id": candidate_id,
                "file": record["candidate_files"][index],
                **{f"phi_{name}": features[index, t] for t, name in enumerate(TERM_NAMES)},
                **record["diagnostics"][index],
                "energy": energy[index],
            })
    rankings = pd.DataFrame(rows)
    rankings["rank"] = rankings.groupby("volume_id")["energy"].rank(method="first").astype(int)
    rankings = rankings.sort_values(["volume_id", "rank"]).reset_index(drop=True)
    # Submission format requested by the organisers: one "file" column, each
    # volume's variants listed best -> worst.
    rankings[["file"]].to_csv(output_dir / f"submission_{config.data.dataset}_rankings.csv", index=False)

    print(f"[2/3] Spatial error maps + ROIs with {workers} worker(s)")
    record_by_id = {r["volume_id"]: r for r in records}
    spatial = _parallel(
        map_volume,
        [(by_id[vid], selection[vid], record_by_id[vid]["classes"], config, output_dir) for vid in sorted(selection)],
        max(1, workers - 1) if workers > 2 else workers,
    )
    spatial_by_id = {item["volume_id"]: item for item in spatial}
    risk = risk_table(rankings, weights, config.triage.risk_lambda)
    risk["selected_candidate"] = risk["volume_id"].map(lambda v: spatial_by_id[v]["selected_candidate"])
    risk["heatmap_p99"] = risk["volume_id"].map(lambda v: spatial_by_id[v]["heatmap_p99"])
    for k in range(config.triage.roi_count):
        risk[f"roi_{k + 1}"] = risk["volume_id"].map(
            lambda v, k=k: _roi_text(spatial_by_id[v]["rois"][k]) if k < len(spatial_by_id[v]["rois"]) else None)

    # ------------------------------------------------------------ VALIDATION
    gt_paths = ground_truth_paths(config, entries) if validate else {}
    validation: dict[str, dict] = {}
    if gt_paths:
        print(f"[3/3] Validation on {len(gt_paths)} ground-truth volume(s) "
              "(CRF-QA: evaluation only; the calibrated comparison is fitted here, leave-one-out)")
        results = _parallel(
            validate_volume,
            [(by_id[vid], gt_path, selection[vid], record_by_id[vid]["classes"],
              spatial_by_id[vid]["rois"], spatial_by_id[vid]["preview_z"], config, output_dir)
             for vid, gt_path in sorted(gt_paths.items())],
            max(1, workers - 1) if workers > 2 else workers,
        )
        validation = {item["volume_id"]: item for item in results}
    else:
        print("[3/3] No ground truth available: skipping validation")

    dice_map = {(vid, cid): d for vid, item in validation.items()
                for cid, d in zip(by_id[vid].candidate_ids, item["dice"])}
    rankings["dice"] = [dice_map.get((v, c), np.nan) for v, c in zip(rankings["volume_id"], rankings["candidate_id"])]
    rankings["dice_rank"] = rankings.groupby("volume_id")["dice"].rank(ascending=False, method="first")
    if config.data.dataset == "fibsem" and validate:
        from .datasets import candidate_roles
        roles = candidate_roles(config)
        rankings["role"] = [roles.get((v, c)) for v, c in zip(rankings["volume_id"], rankings["candidate_id"])]
    rankings.to_csv(output_dir / "candidate_rankings.csv", index=False)
    risk["best_available_dice"] = risk["volume_id"].map(rankings.groupby("volume_id")["dice"].max())
    risk.to_csv(output_dir / "triage_queue.csv", index=False)

    annotated = [
        {"volume_id": r["volume_id"], "features": np.asarray(r["features"]),
         "dice": np.asarray(validation[r["volume_id"]]["dice"])}
        for r in records if r["volume_id"] in validation
    ]
    ablation = evaluate_methods(annotated, weights) if annotated else {}
    if ablation:
        k = rankings.groupby("volume_id").size().mean()
        table = pd.DataFrame([{"method": name, **{key: value for key, value in values.items()
                                                  if key not in ("volumes", "weights", "protocol")}}
                              for name, values in ablation.items()])
        table = pd.concat([table, pd.DataFrame([{"method": "Random (expected)", "top1_accuracy": 1 / k,
                                                 "spearman": 0.0, "kendall_tau": 0.0}])], ignore_index=True)
        table.to_csv(output_dir / "ablation_table.csv", index=False)
        # Calibrated comparison (GT-fitted, weights from ALL GT volumes): separate columns and a
        # separate submission file. The GT-free submission above is never touched.
        calibrated = np.asarray(ablation[CALIBRATED]["weights"])
        rankings["energy_calibrated"] = np.nan
        for record in records:
            rows_of = rankings.index[rankings["volume_id"] == record["volume_id"]]
            order = {c: i for i, c in enumerate(record["candidate_ids"])}
            values = energy_scores(np.asarray(record["features"]), calibrated)
            rankings.loc[rows_of, "energy_calibrated"] = [values[order[c]] for c in rankings.loc[rows_of, "candidate_id"]]
        rankings["rank_calibrated"] = rankings.groupby("volume_id")["energy_calibrated"].rank(method="first").astype(int)
        rankings.to_csv(output_dir / "candidate_rankings.csv", index=False)
        rankings.sort_values(["volume_id", "rank_calibrated"])[["file"]].to_csv(
            output_dir / f"submission_{config.data.dataset}_rankings_calibrated.csv", index=False)
        pd.DataFrame([
            {"volume_id": vid, "map": name, "auroc": loc["auroc"], "capture_at_5pct": loc["capture_at_5pct"],
             "roi_error_capture": item["roi_error_capture"], "roi_volume_fraction": item["roi_volume_fraction"]}
            for vid, item in validation.items() for name, loc in item["localization"].items()
        ]).to_csv(output_dir / "localization_metrics.csv", index=False)

    summary = _json_safe({
        "dataset": dataset_name,
        "dataset_key": config.data.dataset,
        "ground_truth_usage": ("CRF-QA and its ablations: validation only (no fitting, no tuning). "
                               f"'{CALIBRATED}': weights fitted to GT Dice, evaluated leave-one-volume-out; "
                               "separate submission file"),
        "calibrated_weights": (dict(zip(TERM_NAMES, ablation[CALIBRATED]["weights"])) if ablation else None),
        "volumes_scored": len(records),
        "term_weights": dict(zip(TERM_NAMES, weights.tolist())),
        "validation_volumes": sorted(validation),
        "ablation": ablation,
        "methods": [m.name for m in ABLATION_METHODS] + [CALIBRATED],
        "localization": {
            vid: {name: {"auroc": loc["auroc"], "capture_at_5pct": loc["capture_at_5pct"]}
                  for name, loc in item["localization"].items()}
            | {"roi_error_capture": item["roi_error_capture"], "roi_volume_fraction": item["roi_volume_fraction"]}
            for vid, item in validation.items()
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


run_crfqa = run_cryoet_qa  # dataset-agnostic alias


def main() -> None:
    parser = argparse.ArgumentParser(description="CRF-QA: segmentation quality without ground truth")
    parser.add_argument("--config", type=Path, default=None,
                        help="configs/cryoet_vesicles.toml | configs/sct_placenta.toml | configs/fibsem_lamella.toml")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, help="Score only the first N volumes/images.")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--fetch", action="store_true", help="Download missing data from Zenodo first.")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--no-validation", action="store_true", help="Do not read any ground truth.")
    args = parser.parse_args()
    run_cryoet_qa(args.data_dir, args.output_dir, args.limit, args.config, args.workers,
                  not args.no_plots, not args.no_validation, args.fetch)


if __name__ == "__main__":
    main()
