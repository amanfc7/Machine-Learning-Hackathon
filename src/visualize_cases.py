#!/usr/bin/env python3
"""
Side-by-side view of the 4 candidate labels for chosen images (dataset 3).

Row 1: SEM image, then each label as a colour overlay. Titles give the slot,
       its identity from key.csv, the agreement score (mean Dice vs the other
       3 labels) and its true Dice vs the proofread label.
Row 2: how many of the 4 labels disagree with the majority at each pixel,
       then, per label, the pixels where it differs from the proofread label.

Usage:
    python src/visualize_cases.py --root data/fibsem --results results/baseline_macro_per_image.csv \
        --ids img_0001 img_0002          # explicit images
    python src/visualize_cases.py ... --failures 8   # the 8 worst baseline failures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.colors import ListedColormap

SLOTS = ["A", "B", "C", "D"]
CLASS_NAMES = ["background", "GIS", "lamella", "cracks/holes", "vacuum"]
CLASS_COLORS = [(0, 0, 0, 0), (1.0, 0.85, 0.0, 0.5), (0.1, 0.5, 1.0, 0.4),
                (1.0, 0.1, 0.1, 0.75), (0.7, 0.2, 0.9, 0.45)]


def norm_img(img):
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, (1, 99))
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def plot_case(img_id, data, res, root, out_dir):
    row = data.loc[img_id]
    r = res.loc[img_id]
    sem = norm_img(np.squeeze(tifffile.imread(root / row["image"])))
    labels = [np.squeeze(tifffile.imread(root / row[f"label_{s}"])) for s in SLOTS]
    names = [r[f"name_{s}"] for s in SLOTS]
    gt = labels[names.index("proofread")]

    stack = np.stack(labels)
    counts = np.stack([(stack == c).sum(0) for c in range(len(CLASS_NAMES))])
    n_disagree = len(SLOTS) - counts.max(0)  # labels not voting with majority

    cmap = ListedColormap(CLASS_COLORS)
    fig, ax = plt.subplots(2, 5, figsize=(26, 8.5))
    ax[0, 0].imshow(sem, cmap="gray")
    ax[0, 0].set_title(f"{img_id}\n{Path(row['image']).parent.parent.name}", fontsize=10)
    ax[1, 0].imshow(sem, cmap="gray")
    ax[1, 0].imshow(np.ma.masked_equal(n_disagree, 0), cmap="autumn_r", vmin=1, vmax=2,
                    alpha=0.8, interpolation="nearest")
    ax[1, 0].set_title("pixels where labels disagree\n(yellow=1, red=2 dissenting)", fontsize=10)

    best = int(np.argmax([r[f"agree_{s}"] for s in SLOTS]))
    for i, s in enumerate(SLOTS):
        a = ax[0, i + 1]
        a.imshow(sem, cmap="gray")
        a.imshow(labels[i], cmap=cmap, vmin=0, vmax=len(CLASS_NAMES) - 1,
                 interpolation="nearest")
        tag = "  <- baseline pick" if i == best else ""
        bold = "bold" if names[i] == "proofread" else "normal"
        a.set_title(f"{s}: {names[i]}{tag}\nagree {r[f'agree_{s}']:.4f} | "
                    f"true {r[f'true_{s}']:.4f}", fontsize=10, fontweight=bold)
        b = ax[1, i + 1]
        b.imshow(sem, cmap="gray")
        diff = labels[i] != gt
        b.imshow(np.ma.masked_equal(diff.astype(np.uint8), 0), cmap="cool", vmin=0, vmax=1,
                 alpha=0.9, interpolation="nearest")
        b.set_title(f"{s}: differs from proofread ({diff.mean() * 100:.2f}% of pixels)",
                    fontsize=10)
    for a in ax.flat:
        a.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c[:3]) for c in CLASS_COLORS[1:]]
    fig.legend(handles, CLASS_NAMES[1:], loc="lower center", ncol=4, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = out_dir / f"{img_id}.png"
    fig.savefig(out, dpi=70)
    plt.close(fig)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/fibsem")
    p.add_argument("--data", default=None, help="default: <root>/data.csv")
    p.add_argument("--results", default="results/baseline_macro_per_image.csv")
    p.add_argument("--ids", nargs="*", default=[])
    p.add_argument("--failures", type=int, default=0,
                   help="add the N images where the proofread label ranked lowest")
    p.add_argument("--out", default="results/cases")
    args = p.parse_args()

    root = Path(args.root)
    data = pd.read_csv(args.data or root / "data.csv").set_index("image_id")
    res = pd.read_csv(args.results).set_index("image_id")
    ids = list(args.ids)
    if args.failures:
        gap = []
        for img_id, r in res.iterrows():
            names = [r[f"name_{s}"] for s in SLOTS]
            ag = np.array([r[f"agree_{s}"] for s in SLOTS])
            gap.append((ag.max() - ag[names.index("proofread")], img_id))
        ids += [i for g, i in sorted(gap, reverse=True)[: args.failures] if i not in ids]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for img_id in ids:
        print(plot_case(img_id, data, res, root, out_dir))


if __name__ == "__main__":
    main()
