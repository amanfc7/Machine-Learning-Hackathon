#!/usr/bin/env python3
"""
Final sweep, 3D datasets (CryoET, placenta): per-candidate features and GT-free risk maps.

  features  every volume: image + label features for each candidate (GT never read),
            plus `ref_agreement` (mean Dice to the other candidates; a reference column
            only, excluded from every selectable method). For the GT volumes, a separate
            validation step then reads GT: true Dice per candidate, and the voxel-level
            validation of the GT-free risk maps of every candidate.
  maps      risk maps + top-3 review ROIs for chosen candidates (CSV: volume,label),
            e.g. the selected method's top pick of every volume. GT not read.

Usage (remote):
  python fs_features3d.py features --dataset cryoet   --root ~/hackathon/data/cryoet   --workers 36
  python fs_features3d.py features --dataset placenta --root ~/hackathon/data/placenta --workers 6
  python fs_features3d.py maps     --dataset cryoet   --root ~/hackathon/data/cryoet --picks picks.csv --workers 36
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

import fs_common as C

PRESETS = {
    # CryoET: 15.84 A voxels, missing wedge along z -> less smoothing and in-plane moves along z,
    # vesicles are near-spherical objects (shape prior on).
    "cryoet": dict(smooth=(0.5, 1.0, 1.0), axis_w=(0.5, 1.0, 1.0), in_plane=True, small=100,
                   shape_min=200, shape_floor=0.55, roi=(64, 64, 64), band_r=5, map_ds=1, feat_ds=1),
    # Placenta: 0.81 um isotropic voxels, tissue (no shape prior; small islands / cavities matter).
    # Features and maps are computed on a 2x block-downsampled grid (1.62 um voxels): 8x less memory
    # and time; true Dice is always computed at full resolution.
    "placenta": dict(smooth=(1.0, 1.0, 1.0), axis_w=(1.0, 1.0, 1.0), in_plane=False, small=125,
                     shape_min=10 ** 12, shape_floor=0.0, roi=(32, 32, 32), band_r=3, map_ds=1, feat_ds=2),
}


def down_img(a, f):
    if f == 1:
        return a
    s = tuple(n // f * f for n in a.shape)
    a = a[:s[0], :s[1], :s[2]]
    return a.reshape(s[0] // f, f, s[1] // f, f, s[2] // f, f).mean((1, 3, 5), dtype=np.float32)


def down_lab(m, f):
    """Majority vote over f^3 blocks."""
    return m if f == 1 else down_img(m.astype(np.float32), f) > 0.5


def list_volumes(root):
    return sorted({p.name.split("_pred_")[0] for p in (root / "segmentations").glob("*_pred_*.tif*")})


def load_image(root, vol):
    p = next((root / "image").glob(f"{vol}.tif*"))
    return C.normalize(tifffile.imread(p))


def load_candidates(root, vol):
    paths = sorted((root / "segmentations").glob(f"{vol}_pred_*.tif*"))
    return [p.name for p in paths], np.stack([tifffile.imread(p) > 0 for p in paths])


def gt_path(root, vol):
    return next((root / "sample_groundtruth").glob(f"{vol}_gt.tif*"), None)


def candidate_features(ctx, m, cfg, structure):
    f, comp = C.morphology_features(m, cfg["small"], cfg["shape_min"], cfg["shape_floor"])
    f.update(C.image_label_features(ctx, m, structure, band_r=cfg["band_r"]))
    return f, comp


def preview_slice(err_or_none, m):
    """z index for figures: most error voxels if GT is known, else most label voxels."""
    a = err_or_none if err_or_none is not None else m
    return int(np.argmax(a.reshape(a.shape[0], -1).sum(1)))


def features_job(job):
    root, ds, vol, out = job
    cfg = PRESETS[ds]
    t0 = time.time()
    names, preds = load_candidates(root, vol)
    img = load_image(root, vol)
    assert img.shape == preds.shape[1:], (vol, img.shape, preds.shape)
    f_ = cfg["feat_ds"]
    gp = gt_path(root, vol)
    full_dice = None
    if gp is not None:   # validation only: true Dice at full resolution, before any downsampling
        gt_full = tifffile.imread(gp) > 0
        full_dice = [C.dice(m, gt_full) for m in preds]
        del gt_full
    if f_ > 1:
        img = down_img(img, f_)
        preds = np.stack([down_lab(m, f_) for m in preds])
    ctx = C.ImageContext(img, cfg["smooth"], cfg["axis_w"])
    structure = C.move_structure(3, cfg["in_plane"])
    rows, comps = [], []
    # ---- GT-free part
    for k, (name, m) in enumerate(zip(names, preds)):
        f, comp = candidate_features(ctx, m, cfg, structure)
        f["ref_agreement"] = float(np.mean([C.dice(m, preds[j]) for j in range(len(preds)) if j != k]))
        rows.append({"volume": vol, "label": name, "shape": "x".join(map(str, m.shape)), **f})
        comps.append(comp)
    t_feat = time.time() - t0
    # ---- validation part (GT read only here; nothing feeds back into the features)
    mrows, rrows = [], []
    if gp is not None:
        gt = down_lab(tifffile.imread(gp) > 0, f_)
        (out / "previews").mkdir(exist_ok=True)
        for k, (name, m) in enumerate(zip(names, preds)):
            rows[k]["true_dice"] = full_dice[k]
            maps = C.risk_maps(ctx, m, comps[k], cfg["small"], cfg["shape_min"], cfg["shape_floor"])
            rois = C.propose_rois(maps["combined"], 3, cfg["roi"])
            err = m != gt
            mv, rv = C.map_validation(maps, err, m, rois, seed=k)
            for r in mv:
                mrows.append({"volume": vol, "label": name, "true_dice": rows[k]["true_dice"], **r})
            rrows.append({"volume": vol, "label": name, "true_dice": rows[k]["true_dice"], **rv,
                          "rois": json.dumps(rois)})
            z = preview_slice(err, m)
            np.savez_compressed(out / "previews" / f"{Path(name).stem}.npz", z=z, image=img[z].astype(np.float16),
                                label=m[z], gt=gt[z], rois=json.dumps(rois),
                                **{f"map_{n}": (mp[z] * 255).astype(np.uint8) for n, mp in maps.items()})
            del maps, err
    print(f"  {vol}: {len(names)} cand, features {t_feat:.0f}s, total {time.time() - t0:.0f}s"
          + (" (GT validated)" if gp is not None else ""), flush=True)
    return rows, mrows, rrows


def maps_job(job):
    root, ds, vol, labels, out = job
    cfg = PRESETS[ds]
    t0 = time.time()
    img = down_img(load_image(root, vol), cfg["feat_ds"])
    ctx = C.ImageContext(img, cfg["smooth"], cfg["axis_w"])
    res = []
    for name in labels:
        m = down_lab(tifffile.imread(root / "segmentations" / name) > 0, cfg["feat_ds"])
        _, comp = C.morphology_features(m, cfg["small"], cfg["shape_min"], cfg["shape_floor"])
        maps = C.risk_maps(ctx, m, comp, cfg["small"], cfg["shape_min"], cfg["shape_floor"])
        rois = C.propose_rois(maps["combined"], 3, cfg["roi"])
        ds_ = cfg["map_ds"]
        sl = tuple(slice(None, None, ds_) for _ in range(3))
        tifffile.imwrite(out / "riskmaps" / f"riskmap_{Path(name).stem}.tif",
                         (maps["combined"][sl] * 255).astype(np.uint8), compression="zlib")
        z = int(np.mean([(r["start"][0] + r["end"][0]) // 2 for r in rois[:1]])) if rois else m.shape[0] // 2
        np.savez_compressed(out / "previews_picks" / f"{Path(name).stem}.npz", z=z, image=img[z].astype(np.float16),
                            label=m[z], rois=json.dumps(rois),
                            **{f"map_{n}": (mp[z] * 255).astype(np.uint8) for n, mp in maps.items()})
        res.append({"volume": vol, "label": name, "mean_risk": float(maps["combined"].mean()),
                    "risk_in_label": float(maps["combined"][m].mean()) if m.any() else np.nan,
                    "rois": json.dumps(rois),
                    **{f"roi_{i + 1}": (" ".join(f"{a}:{b}" for a, b in zip(r["start"], r["end"])) if i < len(rois) else "")
                       for i, r in enumerate(rois[:3])}})
    print(f"  maps {vol}: {len(labels)} in {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["features", "maps"])
    p.add_argument("--dataset", required=True, choices=PRESETS)
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="out")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--picks", help="maps: CSV with volume,label")
    p.add_argument("--volumes", nargs="*")
    a = p.parse_args()
    root = Path(a.root).expanduser()
    out = Path(a.out) / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.cmd == "features":
        vols = a.volumes or list_volumes(root)
        # GT volumes first: they take longest (risk maps for every candidate)
        vols = sorted(vols, key=lambda v: gt_path(root, v) is None)
        print(f"{a.dataset}: {len(vols)} volumes, {a.workers} workers", flush=True)
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(features_job, [(root, a.dataset, v, out) for v in vols]))
        pd.DataFrame([r for x in res for r in x[0]]).to_csv(out / "features.csv", index=False)
        pd.DataFrame([r for x in res for r in x[1]]).to_csv(out / "map_validation_gtfree.csv", index=False)
        pd.DataFrame([r for x in res for r in x[2]]).to_csv(out / "roi_validation_gtfree.csv", index=False)
        C.dump(C.environment({"step": "features3d", "dataset": a.dataset, "workers": a.workers,
                              "preset": PRESETS[a.dataset], "wall_s": time.time() - t0, "volumes": len(vols)}),
               out / "env_features.json")
    else:
        (out / "riskmaps").mkdir(exist_ok=True)
        (out / "previews_picks").mkdir(exist_ok=True)
        picks = pd.read_csv(a.picks)
        jobs = [(root, a.dataset, v, list(g.label), out) for v, g in picks.groupby("volume")]
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(maps_job, jobs))
        pd.DataFrame([r for x in res for r in x]).to_csv(out / "review_regions.csv", index=False)
        C.dump(C.environment({"step": "maps3d", "dataset": a.dataset, "workers": a.workers, "wall_s": time.time() - t0}),
               out / "env_maps.json")
    print(f"done in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
