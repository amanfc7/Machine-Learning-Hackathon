#!/usr/bin/env python3
"""
Do prediction boundaries sit on image edges? (no ground truth needed)

Edge strength G = in-plane Gaussian gradient magnitude of the image (the last
two axes only: CryoET has poor z resolution). For every label we measure:
  edge   = mean G on the voxels directly at the label boundary (shell 1 inside
           and shell 1 outside, averaged)
  align  = edge / mean G three voxels away from the boundary (both sides);
           > 1 means the boundary sits on a ridge of edge strength
  profile (3D only) = mean G in shells -4..-1 (inside) and +1..+4 (outside)

Each score is checked the way the agreement baseline was: per volume/image,
Spearman correlation with true Dice and top-1.

Usage:
    python src/edge_alignment.py volumes --root data/cryoet   [--sigma 2]
    python src/edge_alignment.py volumes --root data/placenta
    python src/edge_alignment.py fibsem  --root data/fibsem
Needs the agreement results from evaluate_volume_ranking.py /
evaluate_dice_ranking.py in results/ (for true Dice and the agreement score).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from scipy.stats import spearmanr

K = 4  # shells on each side of the boundary


def inplane_gradient(img, sigma):
    """Gradient magnitude over the last two axes, smoothed with sigma (pixels)."""
    img = img.astype(np.float32, copy=False)
    sig = (0,) * (img.ndim - 2) + (sigma, sigma)
    o1 = (0,) * (img.ndim - 2) + (1, 0)
    o2 = (0,) * (img.ndim - 2) + (0, 1)
    g = ndi.gaussian_filter(img, sig, order=o1)
    g *= g
    t = ndi.gaussian_filter(img, sig, order=o2)
    g += t * t
    del t
    return np.sqrt(g, out=g)


def shell_profile(G, mask):
    """Mean G in shells -K..-1 (inside) and +1..+K (outside) of a binary mask.
    Volume faces are not treated as boundaries (border_value=1 on erosion)."""
    prof = {}
    prev = mask
    for k in range(1, K + 1):
        d = ndi.binary_dilation(prev)
        sh = d & ~prev
        prof[k] = float(G[sh].mean()) if sh.any() else np.nan
        prev = d
    prev = mask
    for k in range(1, K + 1):
        e = ndi.binary_erosion(prev, border_value=1)
        sh = prev & ~e
        prof[-k] = float(G[sh].mean()) if sh.any() else np.nan
        prev = e
    return prof


def multiclass_bands(G, lab):
    """For a multi-class 2D label: mean G on boundary pixels (any class change)
    and on pixels 3 steps away from any boundary. Image border excluded."""
    b = np.zeros(lab.shape, bool)
    b[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    b[:, :-1] |= lab[:, 1:] != lab[:, :-1]
    b[1:, :] |= lab[1:, :] != lab[:-1, :]
    b[:-1, :] |= lab[1:, :] != lab[:-1, :]
    inner = np.zeros(lab.shape, bool)
    inner[8:-8, 8:-8] = True
    d2 = ndi.binary_dilation(b, iterations=2)
    d3 = ndi.binary_dilation(d2)
    far = d3 & ~d2
    edge = float(G[b & inner].mean()) if (b & inner).any() else np.nan
    away = float(G[far & inner].mean()) if (far & inner).any() else np.nan
    return edge, away


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return spearmanr(x, y)[0]


def top1(score, truth):
    return float(np.argmax(score) == np.argmax(truth))


# --------------------------------------------------------------------------
def run_volumes(root, sigma):
    agree_csv = Path("results") / f"{root.name}_agreement.csv"
    if not agree_csv.exists():
        sys.exit(f"Run evaluate_volume_ranking.py --root {root} first ({agree_csv} missing)")
    ag = pd.read_csv(agree_csv).set_index("prediction")

    rows, summ = [], []
    for img_path in sorted((root / "image").glob("*.tif*")):
        vol = img_path.name.split(".")[0]
        gt_paths = list((root / "sample_groundtruth").glob(f"{vol}_gt.tif*"))
        preds = sorted((root / "segmentations").glob(f"{vol}_pred_*.tif*"))
        if not gt_paths or not preds:
            continue
        print(f"{vol}: gradient (sigma={sigma}) ...", file=sys.stderr, flush=True)
        G = inplane_gradient(tifffile.imread(img_path), sigma)
        Gmean = float(G.mean())

        for name, path in [("GROUND_TRUTH", gt_paths[0])] + [(p.name, p) for p in preds]:
            m = tifffile.imread(path) > 0
            if m.shape != G.shape:
                sys.exit(f"{path.name}: shape {m.shape} != image {G.shape}")
            prof = shell_profile(G, m)
            r = {"volume": vol, "prediction": name,
                 "edge": (prof[-1] + prof[1]) / 2 / Gmean,
                 "align": (prof[-1] + prof[1]) / (prof[-3] + prof[3])}
            r.update({f"g{k:+d}": prof[k] / Gmean for k in sorted(prof)})
            if name in ag.index:
                r["true_dice"] = ag.loc[name, "true_dice"]
                r["agreement"] = ag.loc[name, "agreement"]
            rows.append(r)
            print(f"  {name}", file=sys.stderr, flush=True)
        del G

        v = pd.DataFrame([r for r in rows if r["volume"] == vol])
        p = v[v["prediction"] != "GROUND_TRUTH"]
        gt = v[v["prediction"] == "GROUND_TRUTH"].iloc[0]
        summ.append({
            "volume": vol,
            "rho_agreement": corr(p["agreement"], p["true_dice"]),
            "rho_edge": corr(p["edge"], p["true_dice"]),
            "rho_align": corr(p["align"], p["true_dice"]),
            "top1_agreement": top1(p["agreement"].values, p["true_dice"].values),
            "top1_edge": top1(p["edge"].values, p["true_dice"].values),
            "top1_align": top1(p["align"].values, p["true_dice"].values),
            "GT_rank_by_edge": int((p["edge"] > gt["edge"]).sum()) + 1,
            "GT_rank_by_align": int((p["align"] > gt["align"]).sum()) + 1,
            "n": len(p),
        })

    df = pd.DataFrame(rows)
    out = Path("results") / f"{root.name}_edge_alignment.csv"
    df.to_csv(out, index=False)

    pd.set_option("display.width", 200)
    prof_cols = [f"g{k:+d}" for k in list(range(-K, 0)) + list(range(1, K + 1))]
    print(f"\n== Edge-strength profile across the boundary (mean G / volume mean G), sigma={sigma}")
    print("   shells -4..-1 = inside the label, +1..+4 = outside; a peak at -1/+1 = boundary on an edge")
    for vol, v in df.groupby("volume"):
        gt = v[v["prediction"] == "GROUND_TRUTH"][prof_cols].iloc[0]
        pr = v[v["prediction"] != "GROUND_TRUTH"][prof_cols].mean()
        print(f"  {vol:10s} GT   " + " ".join(f"{x:5.2f}" for x in gt))
        print(f"  {'':10s} preds" + " ".join(f"{x:5.2f}" for x in pr))

    s = pd.DataFrame(summ)
    print("\n== Ranking predictions: Spearman with true Dice, and top-1, per volume")
    print(s.round(3).to_string(index=False))
    print("\nMean Spearman  agreement {:.3f} | edge {:.3f} | align {:.3f}".format(
        s["rho_agreement"].mean(), s["rho_edge"].mean(), s["rho_align"].mean()))
    print("Top-1          agreement {:.2f}  | edge {:.2f}  | align {:.2f}".format(
        s["top1_agreement"].mean(), s["top1_edge"].mean(), s["top1_align"].mean()))
    print("GT_rank_by_*: where the ground truth would rank among the predictions (1 = most edge-aligned)")
    print(f"Per-prediction results saved to {out}")


# --------------------------------------------------------------------------
def run_fibsem(root, sigma):
    res_csv = Path("results/baseline_macro_per_image.csv")
    if not res_csv.exists():
        sys.exit("Run evaluate_dice_ranking.py first (results/baseline_macro_per_image.csv missing)")
    res = pd.read_csv(res_csv).set_index("image_id")
    data = pd.read_csv(root / "data.csv").set_index("image_id")
    S = "ABCD"
    rows = []
    for n, img_id in enumerate(res.index, 1):
        G = inplane_gradient(np.squeeze(tifffile.imread(root / data.loc[img_id, "image"])), sigma)
        G /= G[8:-8, 8:-8].mean()
        r = res.loc[img_id]
        for s in S:
            lab = np.squeeze(tifffile.imread(root / data.loc[img_id, f"label_{s}"]))
            edge, away = multiclass_bands(G, lab)
            rows.append({"image_id": img_id, "slot": s, "name": r[f"name_{s}"],
                         "true_dice": r[f"true_{s}"], "agreement": r[f"agree_{s}"],
                         "edge": edge, "align": edge / away})
        if n % 25 == 0:
            print(f"  {n}/{len(res)}", file=sys.stderr, flush=True)
    df = pd.DataFrame(rows)
    out = Path("results/fibsem_edge_alignment.csv")
    df.to_csv(out, index=False)

    print(f"\n== FIB-SEM, {df.image_id.nunique()} images, sigma={sigma}")
    print("Mean per label identity (edge = mean G on label boundaries / image mean G):")
    print(df.groupby("name")[["edge", "align", "true_dice"]].mean().round(3).to_string())
    for feat in ["agreement", "edge", "align"]:
        pr_top, pr_rank, rho = [], [], []
        for _, g in df.groupby("image_id"):
            v = g[feat].values
            gi = int(np.where(g["name"].values == "proofread")[0][0])
            pr_top.append(float(np.argmax(v) == gi))
            pr_rank.append(int((v > v[gi]).sum()) + 1)
            m = g[g["name"] != "proofread"]
            rho.append(corr(m[feat], m["true_dice"]))
        rk = pd.Series(pr_rank).value_counts().sort_index().to_dict()
        print(f"  {feat:9s}: picks proofread {np.mean(pr_top):.3f} (chance 0.25) | "
              f"proofread rank counts {rk} | models-only Spearman {np.nanmean(rho):.3f}")
    print(f"Per-label results saved to {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["volumes", "fibsem"])
    p.add_argument("--root", required=True)
    p.add_argument("--sigma", type=float, default=2.0)
    a = p.parse_args()
    (run_volumes if a.mode == "volumes" else run_fibsem)(Path(a.root), a.sigma)


if __name__ == "__main__":
    main()
