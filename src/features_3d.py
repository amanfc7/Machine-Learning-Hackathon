#!/usr/bin/env python3
"""
Label-only feature table for the 3D datasets (CryoET, placenta).

One row per label (every prediction, plus the ground truth where it exists).
No image and no ground truth is used to compute the features, so this runs
on volumes without ground truth too. Where ground truth exists, true Dice is
added as the target for evaluation.

Features (foreground = label value > 0):
  fg_frac              labelled share of the volume
  cons_z/y/x           Dice of the label with itself shifted by 1 voxel along each axis
  obj_per_mvox         number of 26-connected objects per million voxels
  small_obj_share      share of objects smaller than --min-obj voxels
  small_fg_share       share of labelled voxels that sit in such small objects
  largest_obj_share    share of labelled voxels in the largest object
  median_obj_size      median object size (voxels)
  surface_ratio        boundary voxels / labelled voxels (thin or ragged = high)
  erode2_survival      share of labelled voxels surviving 2 erosions (thick = high)
  fill_gain_z          labelled voxels after filling enclosed holes slice by slice / before
                       (closed rings in each slice = high)
  agreement            mean Dice against the other predictions of the same volume
                       (consensus; kept separate so it can be left out)

Usage:
    python src/features_3d.py --root data/cryoet --min-obj 100              # GT volumes only
    python src/features_3d.py --root data/cryoet --min-obj 100 --all        # every volume
    python src/features_3d.py --root data/placenta --min-obj 1000
Output: results/features3d_<root name>[_all].csv
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

STRUCT26 = np.ones((3, 3, 3), bool)


def dice(a, b):
    s = np.count_nonzero(a) + np.count_nonzero(b)
    return 2.0 * np.count_nonzero(a & b) / s if s else 1.0


def shift_dice(m, axis):
    n = m.shape[axis]
    return dice(np.take(m, range(1, n), axis=axis), np.take(m, range(0, n - 1), axis=axis))


def label_features(m, min_obj):
    fg = int(np.count_nonzero(m))
    f = {"fg_frac": fg / m.size,
         "cons_z": shift_dice(m, 0), "cons_y": shift_dice(m, 1), "cons_x": shift_dice(m, 2)}
    if fg == 0:
        return f
    lab, n = ndi.label(m, STRUCT26)
    sizes = np.bincount(lab.ravel())[1:]
    del lab
    small = sizes < min_obj
    f.update({"obj_per_mvox": n / m.size * 1e6,
              "small_obj_share": float(small.mean()),
              "small_fg_share": float(sizes[small].sum() / fg),
              "largest_obj_share": float(sizes.max() / fg),
              "median_obj_size": float(np.median(sizes))})
    e1 = ndi.binary_erosion(m, border_value=1)
    f["surface_ratio"] = (fg - np.count_nonzero(e1)) / fg
    f["erode2_survival"] = np.count_nonzero(ndi.binary_erosion(e1, border_value=1)) / fg
    del e1
    f["fill_gain_z"] = sum(int(np.count_nonzero(ndi.binary_fill_holes(s))) for s in m) / fg
    return f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--min-obj", type=int, required=True,
                   help="objects smaller than this (voxels) count as small fragments")
    p.add_argument("--all", action="store_true", help="every volume, not only those with ground truth")
    a = p.parse_args()
    root = Path(a.root)

    preds_by_vol = {}
    for q in sorted((root / "segmentations").glob("*_pred_*.tif*")):
        preds_by_vol.setdefault(q.name.split("_pred_")[0], []).append(q)
    gt_by_vol = {g.name.split("_gt")[0]: g for g in (root / "sample_groundtruth").glob("*_gt.tif*")}
    vols = sorted(preds_by_vol) if a.all else sorted(v for v in gt_by_vol if v in preds_by_vol)

    rows = []
    for k, vol in enumerate(vols, 1):
        t0 = time.time()
        paths = preds_by_vol[vol]
        masks = [tifffile.imread(q) > 0 for q in paths]
        gt = tifffile.imread(gt_by_vol[vol]) > 0 if vol in gt_by_vol else None
        n = len(masks)
        D = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                D[i, j] = D[j, i] = dice(masks[i], masks[j])
        for i, (q, m) in enumerate(zip(paths, masks)):
            r = {"volume": vol, "label": q.name, "is_gt": False,
                 "true_dice": dice(m, gt) if gt is not None else np.nan,
                 "agreement": (D[i].sum() - 1) / (n - 1)}
            r.update(label_features(m, a.min_obj))
            rows.append(r)
        if gt is not None:
            r = {"volume": vol, "label": gt_by_vol[vol].name, "is_gt": True, "true_dice": 1.0,
                 "agreement": float(np.mean([dice(gt, m) for m in masks]))}
            r.update(label_features(gt, a.min_obj))
            rows.append(r)
        del masks, gt
        print(f"[{k}/{len(vols)}] {vol}: {n} predictions, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)

    out = Path("results") / f"features3d_{root.name}{'_all' if a.all else ''}.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
