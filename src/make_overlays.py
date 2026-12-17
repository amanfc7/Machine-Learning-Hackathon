#!/usr/bin/env python3
"""
Presentation figures: one randomly chosen image per dataset with its expert label
(ground truth) overlaid. Left panel: the raw image; right panel: image + label.

  CryoET   random GT volume, the slice with the most labelled voxels (vesicle membranes)
  Placenta random GT volume, middle slice (tissue)
  FIB-SEM  random image whose proofread label (key.csv) contains all 4 classes

Usage:
    python src/make_overlays.py --seed 0 --out presentation/img
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# categorical slots 1-4 of the dataviz reference palette (light mode), fixed order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
RED = "#ec4647"  # palette red: stands out on the grainy grey CryoET images
TEXT = "#191919"
FIBSEM_CLASSES = {1: "band below lamella", 2: "lamella", 3: "small regions", 4: "trench"}


def gray(img):
    lo, hi = np.percentile(img, (1, 99))
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)


def figure(img, lab, colors, title, legend, out, fill_alpha=0.4, contour=True):
    h, w = img.shape
    fig, axes = plt.subplots(1, 2, figsize=(12, 6 * h / w + 0.9), dpi=200)
    for ax in axes:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_axis_off()
    axes[0].set_title("Image", color=TEXT, fontsize=12)
    axes[1].set_title("Image + expert label", color=TEXT, fontsize=12)
    classes = sorted(c for c in np.unique(lab) if c != 0)
    for c in classes:
        m = lab == c
        col = colors[c]
        axes[1].imshow(np.ma.masked_where(~m, m), cmap=ListedColormap([col]), alpha=fill_alpha,
                       interpolation="nearest")
        if contour:
            axes[1].contour(m.astype(float), levels=[0.5], colors=[col], linewidths=0.8)
    axes[1].legend(handles=[Patch(facecolor=colors[c], edgecolor=colors[c], label=legend[c]) for c in classes],
                   loc="lower right", fontsize=9, framealpha=0.9, labelcolor=TEXT)
    fig.suptitle(title, color=TEXT, fontsize=14, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="presentation/img")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # CryoET
    gts = sorted((data / "cryoet" / "sample_groundtruth").glob("*_gt.tif*"))
    gp = gts[rng.integers(len(gts))]
    vol = gp.name.split("_gt")[0]
    gt = tifffile.imread(gp) > 0
    z = int(np.argmax(gt.sum(axis=(1, 2))))
    img = tifffile.imread(next((data / "cryoet" / "image").glob(f"{vol}.tif*")), key=z)
    print(f"CryoET: {vol}, slice {z}")
    figure(gray(img), gt[z].astype(np.uint8), {1: RED},
           f"CryoET synaptic vesicles: {vol}, slice {z}", {1: "vesicle membrane"},
           out / "cryoet_overlay.png", fill_alpha=1.0, contour=False)

    # Placenta
    gts = sorted((data / "placenta" / "sample_groundtruth").glob("*_gt.tif*"))
    gp = gts[rng.integers(len(gts))]
    vol = gp.name.split("_gt")[0]
    n = len(tifffile.TiffFile(gp).pages)
    z = n // 2
    lab = (tifffile.imread(gp, key=z) > 0).astype(np.uint8)
    img = tifffile.imread(next((data / "placenta" / "image").glob(f"{vol}.tif*")), key=z)
    print(f"Placenta: {vol}, slice {z}")
    figure(gray(img), lab, {1: SERIES[0]}, f"Placenta synchrotron CT: {vol}, slice {z}", {1: "tissue"},
           out / "placenta_overlay.png", fill_alpha=0.35, contour=True)

    # FIB-SEM
    root = data / "fibsem"
    d = pd.read_csv(root / "data.csv")
    key = pd.read_csv(root / "key.csv").set_index("image_id")
    # only images whose proofread label contains all 4 classes, so the legend shows every class
    full = []
    for r in d.itertuples():
        slot = next(s for s in "ABCD" if key.loc[r.image_id, s] == "proofread")
        lab = np.squeeze(tifffile.imread(root / getattr(r, f"label_{slot}")))
        if set(range(1, 5)) <= set(np.unique(lab).tolist()):
            full.append((r.Index, slot))
    i, slot = full[rng.integers(len(full))]
    r = d.loc[i]
    print(f"FIB-SEM: {len(full)} of {len(d)} images have all 4 classes in the proofread label")
    img = np.squeeze(tifffile.imread(root / r.image))
    lab = np.squeeze(tifffile.imread(root / r[f"label_{slot}"]))
    print(f"FIB-SEM: {r.image_id}, proofread slot {slot}")
    figure(gray(img), lab, dict(zip(range(1, 5), SERIES)), f"FIB-SEM lamella milling: {r.image_id}",
           {c: f"{c}: {n}" for c, n in FIBSEM_CLASSES.items()}, out / "fibsem_overlay.png",
           fill_alpha=0.35, contour=True)


if __name__ == "__main__":
    main()
