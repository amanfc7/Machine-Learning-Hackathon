"""Review stage: rankings, error maps, risk queue and regions of interest for ANY quality method.

The CRF-QA pipeline (src/crfqa) computes its own energies and heatmaps. This stage reuses its
triage building blocks (ROI proposals, ROC / triage curves, dashboard format) but takes the
per-candidate scores and per-voxel error maps from an external method, e.g. the learned scorer
and the error model of the agreement-baselines branch.

Two steps, kept apart like in CRF-QA:

  run       reads images, candidates, scores and maps only (never ground truth). Writes
            candidate_rankings.csv, submission_<ds>_rankings.csv, triage_queue.csv,
            error_maps/<vol>_heatmap.tif, evaluation_summary.json
  validate  reads the ground truth (sample_groundtruth/ or FIB-SEM key.csv) to check the run's
            outputs. Nothing it computes feeds back into `run`.

Inputs of `run`:
  --scores CSV  columns: volume, file, score (higher = better, ranks within a volume);
                optional est_dice (absolute quality estimate, drives the risk score) and
                map (file name of the candidate's error map in --maps; default
                errormap_<file stem>.tif)
  --maps DIR    error maps (uint8 0-255 = probability that the label is wrong), at least
                for each volume's top-ranked candidate

Risk (fixed before validation): risk = 1 - est_dice of the selected (top-ranked) candidate,
i.e. the expected share of the accepted label that is wrong. Volumes are reviewed in
descending risk; inside a volume the reviewer starts with the top-3 disjoint ROIs of the map.

Usage:
    python -m src.review.triage_review run      --dataset cryoet --data-dir data/cryoet \\
        --scores scores.csv --maps errormaps/ --out results/cryoet_review
    python -m src.review.triage_review validate --dataset cryoet --data-dir data/cryoet \\
        --maps errormaps/ --out results/cryoet_review
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from src.crfqa.metrics import ranking_metrics, triage_curve
from src.crfqa.triage import propose_rois, roi_capture

# Review unit per dataset, chosen from how the errors look (not tuned on GT):
# CryoET errors are compact (64^3), placenta errors are widespread (larger 128^3 boxes),
# FIB-SEM is 2D with thin boundary bands (128 x 128 windows; the map itself matters more).
DATASETS = {
    "cryoet": {"roi": (64, 64, 64), "export_downsample": 1, "stride": 2},
    "placenta": {"roi": (128, 128, 128), "export_downsample": 2, "stride": 2},
    "fibsem": {"roi": (1, 128, 128), "export_downsample": 1, "stride": 1},
}
BAND_WIDTH = 3      # voxels around any candidate's class boundary
MAX_SAMPLES = 2_000_000


# --------------------------------------------------------------------------- helpers
def read_labels(path: Path, binary: bool) -> np.ndarray:
    lab = tifffile.imread(path)
    lab = np.squeeze(lab)
    return (lab > 0) if binary else lab.astype(np.int16)


def read_map(path: Path) -> np.ndarray:
    m = tifffile.imread(path).astype(np.float32)
    m = m / 255.0 if m.max() > 1.0 else m
    return m[None] if m.ndim == 2 else m


def block_mean(a: np.ndarray, f: int) -> np.ndarray:
    if f <= 1:
        return a
    pad = [(0, (-n) % f) for n in a.shape]
    a = np.pad(a, pad, mode="edge")
    s = []
    for n in a.shape:
        s += [n // f, f]
    return a.reshape(s).mean(axis=tuple(range(1, 2 * a.ndim, 2)))


def macro_dice(a: np.ndarray, b: np.ndarray) -> float:
    """Mean Dice over the non-zero classes present in either label (binary = plain Dice)."""
    a, b = a.astype(np.int64).ravel(), b.astype(np.int64).ravel()
    k = int(max(a.max(), b.max())) + 1
    conf = np.bincount(a * k + b, minlength=k * k).reshape(k, k)
    d = []
    for c in range(1, k):
        s = conf[c, :].sum() + conf[:, c].sum()
        if s:
            d.append(2.0 * conf[c, c] / s)
    return float(np.mean(d)) if d else 1.0


def boundary_band(labels: list[np.ndarray], width: int) -> np.ndarray:
    edge = np.zeros(labels[0].shape, bool)
    for lab in labels:
        for ax in range(lab.ndim):
            if lab.shape[ax] < 2:
                continue
            d = np.diff(lab, axis=ax) != 0
            lo = [slice(None)] * lab.ndim
            hi = [slice(None)] * lab.ndim
            lo[ax], hi[ax] = slice(0, -1), slice(1, None)
            edge[tuple(lo)] |= d
            edge[tuple(hi)] |= d
    return ndimage.binary_dilation(edge, iterations=width)


def sample_idx(n: int, rng) -> np.ndarray:
    return np.arange(n) if n <= MAX_SAMPLES else rng.choice(n, MAX_SAMPLES, replace=False)


def map_scores(pm: np.ndarray, err: np.ndarray, rng) -> dict:
    out = {}
    if err.all() or not err.any():
        return {"auroc": np.nan, "ap": np.nan, "error_rate": float(err.mean())}
    i = sample_idx(err.size, rng)
    e, p = err[i], pm[i]
    out["auroc"] = float(roc_auc_score(e, p)) if 0 < e.sum() < e.size else np.nan
    out["ap"] = float(average_precision_score(e, p)) if e.any() else np.nan
    out["error_rate"] = float(err.mean())
    return out


# --------------------------------------------------------------------------- run (no GT)
def run(a) -> None:
    cfg = DATASETS[a.dataset]
    out = Path(a.out)
    (out / "error_maps").mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(a.scores)
    missing = {"volume", "file", "score"} - set(s.columns)
    if missing:
        raise SystemExit(f"--scores lacks columns {sorted(missing)}")
    s = s.rename(columns={"volume": "volume_id"})
    if "candidate_id" not in s:
        s["candidate_id"] = [Path(f).stem for f in s.file]
    s["rank"] = s.groupby("volume_id")["score"].rank(ascending=False, method="first").astype(int)
    s["energy"] = -s["score"]  # CRF-QA convention (lower = better), for the plots/dashboard
    s = s.sort_values(["volume_id", "rank"]).reset_index(drop=True)
    s.to_csv(out / "candidate_rankings.csv", index=False)
    s[["file"]].to_csv(out / f"submission_{a.dataset}_rankings.csv", index=False)

    window = tuple(a.roi_window) if a.roi_window else cfg["roi"]
    f = a.export_downsample if a.export_downsample is not None else cfg["export_downsample"]
    rows, rois_all, no_map = [], {}, []
    for vol, g in s.groupby("volume_id", sort=True):
        sel = g.iloc[0]
        mp = Path(a.maps) / (sel["map"] if "map" in g and isinstance(sel.get("map"), str)
                             else f"errormap_{Path(sel.file).stem}.tif")
        row = {"volume_id": vol, "selected_candidate": sel.candidate_id, "selected_file": sel.file,
               "est_dice_selected": sel.get("est_dice", np.nan),
               "score_margin": float(g.score.iloc[0] - g.score.iloc[1]) if len(g) > 1 else np.nan,
               "est_dice_spread": float(g["est_dice"].max() - g["est_dice"].min()) if "est_dice" in g else np.nan}
        rois = []
        if mp.is_file():
            heat = read_map(mp)
            win = tuple(min(w, n) for w, n in zip(window, heat.shape))
            rois = propose_rois(heat, a.roi_count, win, downsample=1 if heat.shape[0] == 1 else 4)
            row.update(heatmap_mean=float(heat.mean()), heatmap_p99=float(np.percentile(heat[::2, ::2, ::2], 99)),
                       map_file=mp.name)
            tifffile.imwrite(out / "error_maps" / f"{vol}_heatmap.tif",
                             np.round(block_mean(heat, f) * 255).astype(np.uint8), compression="zlib")
        else:
            no_map.append(vol)
        for k in range(a.roi_count):
            if k < len(rois):
                (z0, y0, x0), (z1, y1, x1) = rois[k]["start_zyx"], rois[k]["end_zyx"]
                row[f"roi_{k + 1}"] = f"z{z0}-{z1} y{y0}-{y1} x{x0}-{x1}"
        rois_all[vol] = rois
        rows.append(row)
    t = pd.DataFrame(rows)
    # risk = expected share of the accepted label that is wrong (fixed a priori)
    t["risk_score"] = 1.0 - t["est_dice_selected"] if t["est_dice_selected"].notna().any() else -t["score_margin"]
    t = t.sort_values("risk_score", ascending=False).reset_index(drop=True)
    t.insert(0, "review_priority", np.arange(1, len(t) + 1))
    t.to_csv(out / "triage_queue.csv", index=False)
    summary = {
        "dataset_key": a.dataset,
        "method": a.method_name,
        "ground_truth_usage": "run stage: none (scores and maps come from the external method)",
        "risk_definition": "1 - est_dice of the top-ranked candidate (expected share of the accepted label that is wrong)",
        "roi_window_zyx": list(window), "heatmap_export_downsample": f,
        "regions_of_interest": rois_all,
        "triage_queue": json.loads(t.to_json(orient="records")),
        "volumes_without_map": no_map,
    }
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{len(t)} volumes ranked, {len(t) - len(no_map)} with error maps -> {out}")
    if no_map:
        print(f"  no error map for the selected candidate of: {no_map[:10]}{' ...' if len(no_map) > 10 else ''}")


# --------------------------------------------------------------------------- validate (reads GT)
def ground_truth(a) -> dict[str, Path]:
    root = Path(a.data_dir)
    if a.dataset == "fibsem":
        key = pd.read_csv(root / "key.csv").set_index("image_id")
        data = pd.read_csv(root / "data.csv").set_index("image_id")
        return {i: root / data.loc[i, f"label_{next(sl for sl in 'ABCD' if key.loc[i, sl] == 'proofread')}"]
                for i in key.index if i in data.index}
    return {p.name.split("_gt")[0]: p for p in (root / "sample_groundtruth").glob("*_gt.tif*")}


def candidate_path(a, file: str) -> Path:
    root = Path(a.data_dir)
    return root / file if a.dataset == "fibsem" else root / "segmentations" / file


def validate(a) -> None:
    out = Path(a.out)
    cfg = DATASETS[a.dataset]
    binary = a.dataset != "fibsem"
    s = pd.read_csv(out / "candidate_rankings.csv")
    t = pd.read_csv(out / "triage_queue.csv")
    summary = json.loads((out / "evaluation_summary.json").read_text())
    gts = {v: p for v, p in ground_truth(a).items() if v in set(s.volume_id)}
    print(f"Validating on {len(gts)} ground-truth volumes", flush=True)
    rng = np.random.default_rng(0)
    per_vol, loc_rows, dice_of = [], [], {}
    for n, (vol, gp) in enumerate(sorted(gts.items())):
        g = s[s.volume_id == vol].sort_values("rank")
        gt = read_labels(gp, binary)
        labs = [read_labels(candidate_path(a, f), binary) for f in g.file]
        if gt.ndim == 2:  # FIB-SEM: treat an image as a volume of depth 1
            gt, labs = gt[None], [l[None] for l in labs]
        dice = np.array([macro_dice(l, gt) for l in labs])
        dice_of.update({(vol, c): d for c, d in zip(g.candidate_id, dice)})
        m = ranking_metrics(-g.score.values, dice)
        sel = labs[0]
        err = sel != gt
        row = {"volume_id": vol, **m, "true_loss_selected": 1.0 - dice[0],
               "risk_score": float(t.loc[t.volume_id == vol, "risk_score"].iloc[0])}
        mapf = t.loc[t.volume_id == vol, "map_file"].iloc[0] if "map_file" in t else np.nan
        if isinstance(mapf, str) and err.any():
            pm = read_map(Path(a.maps) / mapf).reshape(err.shape)
            st = cfg["stride"]
            view = (slice(None), slice(None, None, st), slice(None, None, st))
            band = boundary_band(labs, BAND_WIDTH)[view]
            e = err[view]
            sv = sel[view]
            disagree = np.zeros(e.shape, np.float32)
            for l in labs[1:]:
                disagree += l[view] != sv
            disagree /= max(len(labs) - 1, 1)
            maps = {"error_model": pm[view], "disagreement (baseline, uses other candidates)": disagree,
                    "random (baseline)": rng.random(e.shape, dtype=np.float32)}
            for name, mm in maps.items():
                whole, inband = map_scores(mm.ravel(), e.ravel(), rng), map_scores(mm[band], e[band], rng)
                fr, cap = triage_curve(mm.ravel(), e.ravel())
                loc_rows.append({"volume_id": vol, "map": name, "auroc_all": whole["auroc"], "auroc_band": inband["auroc"],
                                 "ap_band": inband["ap"], "band_error_rate": inband["error_rate"],
                                 "capture_at_5pct": float(np.interp(0.05, fr, cap))})
            rois = summary["regions_of_interest"].get(vol, [])
            if rois:
                row.update(roi_capture(rois, err))
        del labs, gt
        per_vol.append(row)
        print(f"  [{n + 1}/{len(gts)}] {vol}: spearman {m['spearman']:.3f}, top1 {m['top1_accuracy']:.0f}, "
              f"regret {m['dice_regret']:.4f}", flush=True)

    pv = pd.DataFrame(per_vol)
    pv.to_csv(out / "validation_per_volume.csv", index=False)
    loc = pd.DataFrame(loc_rows)
    if len(loc):
        loc.to_csv(out / "localization_metrics.csv", index=False)
    s["dice"] = [dice_of.get((v, c), np.nan) for v, c in zip(s.volume_id, s.candidate_id)]
    s.to_csv(out / "candidate_rankings.csv", index=False)
    t["true_dice_selected"] = t.volume_id.map(pv.set_index("volume_id")["true_loss_selected"].rsub(1.0))
    t.to_csv(out / "triage_queue.csv", index=False)

    res = {"volumes": len(pv),
           "ranking": {k: float(pv[k].mean()) for k in ("spearman", "kendall_tau", "top1_accuracy", "dice_regret", "ndcg")}}
    # risk: does it order the volumes by the true error of the accepted label?
    if len(pv) >= 3:
        res["risk_vs_true_loss_spearman"] = float(spearmanr(pv.risk_score, pv.true_loss_selected)[0])
        order = pv.sort_values("risk_score", ascending=False).true_loss_selected.values
        total = order.sum()
        curve = np.cumsum(order) / total if total else np.zeros_like(order)
        oracle = np.cumsum(np.sort(order)[::-1]) / total if total else curve
        res["review_curve_area"] = float(curve.mean())          # share of total error found, averaged over budgets
        res["review_curve_area_oracle"] = float(oracle.mean())
        res["review_curve_area_random"] = float(np.mean(np.arange(1, len(order) + 1) / len(order)))
    # calibration of the absolute estimate across volumes (what the risk score relies on)
    if "est_dice" in s and s.dice.notna().any():
        c = s[s.dice.notna() & s.est_dice.notna()]
        res["est_dice_vs_true_dice_pooled_spearman"] = float(spearmanr(c.est_dice, c.dice)[0])
        res["est_dice_mean_abs_error"] = float((c.est_dice - c.dice).abs().mean())
    if len(loc):
        res["localization_median"] = loc.groupby("map")[["auroc_all", "auroc_band", "ap_band", "band_error_rate",
                                                          "capture_at_5pct"]].median().to_dict(orient="index")
    if "roi_error_capture" in pv:
        res["roi_error_capture_mean"] = float(pv.roi_error_capture.mean())
        res["roi_volume_fraction_mean"] = float(pv.roi_volume_fraction.mean())
    (out / "validation_summary.json").write_text(json.dumps(res, indent=2, default=float))

    print("\n== Ranking (mean over GT volumes)")
    print(pd.Series(res["ranking"]).round(4).to_string())
    if "risk_vs_true_loss_spearman" in res:
        print(f"\n== Risk: Spearman with true error of the selected label {res['risk_vs_true_loss_spearman']:.3f} "
              f"| review-curve area {res['review_curve_area']:.3f} (random {res['review_curve_area_random']:.3f}, "
              f"oracle {res['review_curve_area_oracle']:.3f})")
    if "est_dice_vs_true_dice_pooled_spearman" in res:
        print(f"== Estimated vs true Dice across volumes: Spearman {res['est_dice_vs_true_dice_pooled_spearman']:.3f}, "
              f"MAE {res['est_dice_mean_abs_error']:.4f}")
    if len(loc):
        print("\n== Error maps of the selected candidate (median over volumes)")
        print(loc.groupby("map")[["auroc_all", "auroc_band", "ap_band", "band_error_rate", "capture_at_5pct"]]
              .median().round(3).to_string())
    if "roi_error_capture" in pv:
        print(f"\nTop ROIs: {res['roi_error_capture_mean']:.1%} of the error in "
              f"{res['roi_volume_fraction_mean']:.1%} of the volume (mean over volumes)")
    print(f"Saved to {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["run", "validate"])
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--data-dir", required=True)
    p.add_argument("--scores", help="run: per-candidate scores CSV")
    p.add_argument("--maps", required=True, help="directory with errormap_*.tif")
    p.add_argument("--out", required=True)
    p.add_argument("--method-name", default="learned scorer + error model")
    p.add_argument("--roi-count", type=int, default=3)
    p.add_argument("--roi-window", type=int, nargs=3, default=None, help="z y x (default per dataset)")
    p.add_argument("--export-downsample", type=int, default=None)
    a = p.parse_args()
    if a.step == "run":
        if not a.scores:
            p.error("run needs --scores")
        run(a)
    else:
        validate(a)


if __name__ == "__main__":
    main()
