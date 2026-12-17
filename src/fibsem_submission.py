#!/usr/bin/env python3
"""
FIB-SEM ranking submission without ground truth.

Each label slot (A-D) of an image is scored by its agreement: the mean
macro Dice (classes != 0) against the other slots of the same image. Only
data.csv and the label images are read; key.csv is never opened, so this also
runs on the held-back test set.

Output: a single `file` column (label path relative to its batch folder, e.g.
sem-D_labels/img_0001.tif), images in data.csv order, each image's labels
best first. A second CSV keeps the scores for inspection.

It also writes terms_fibsem.csv: label-only terms per slot, all GT-free, as
inputs for the calibrated quality score (calibrated_score.py):
  agreement         mean macro Dice against the other slots
  fg_frac           share of non-background pixels
  lone_frac         share of pixels where this slot alone differs from the
                    other three, which agree with each other
  lone_blob_share   share of those lone-dissent pixels in blobs >= 50 px
                    (coherent edits rather than speckle)
  lone_blobs_mpx    number of such blobs per megapixel
  boundary_density  share of pixels with a 4-neighbour of another class
  roughness         pixels changed by a 3x3 open+close per class / labelled pixels
  frag_mpx          components < 50 px (any class) per megapixel
  holes_mpx         enclosed holes < 50 px (any class) per megapixel

Usage:
    python src/fibsem_submission.py --data data/fibsem/data.csv --root data/fibsem
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from evaluate_dice_ranking import SLOTS, pairwise_dice, read_image


SMALL = 50  # px; below this a component or blob counts as speckle


def slot_terms(masks):
    """Label-only terms for each slot of one image (no GT)."""
    out = []
    st = ndi.generate_binary_structure(2, 1)
    for k, m in enumerate(masks):
        others = [masks[j] for j in range(len(masks)) if j != k]
        rest_agree = np.logical_and.reduce([o == others[0] for o in others[1:]])
        lone = rest_agree & (m != others[0])
        lab, n = ndi.label(lone, st)
        sizes = np.bincount(lab.ravel())[1:] if n else np.zeros(0, int)
        mpx = m.size / 1e6
        bnd = np.zeros(m.shape, bool)
        for ax in (0, 1):
            d = np.diff(m, axis=ax) != 0
            sl_lo = [slice(None)] * 2; sl_lo[ax] = slice(None, -1)
            sl_hi = [slice(None)] * 2; sl_hi[ax] = slice(1, None)
            bnd[tuple(sl_lo)] |= d; bnd[tuple(sl_hi)] |= d
        changed = frag = holes = 0
        for c in np.unique(m):
            if c == 0:
                continue
            mc = m == c
            sm = ndi.binary_closing(ndi.binary_opening(mc, st), st)
            changed += np.count_nonzero(mc ^ sm)
            cl, cn = ndi.label(mc, st)
            frag += int((np.bincount(cl.ravel())[1:] < SMALL).sum()) if cn else 0
            hl, hn = ndi.label(ndi.binary_fill_holes(mc) & ~mc, st)
            holes += int((np.bincount(hl.ravel())[1:] < SMALL).sum()) if hn else 0
        fg = np.count_nonzero(m)
        out.append({"fg_frac": fg / m.size, "lone_frac": float(lone.mean()),
                    "lone_blob_share": float(sizes[sizes >= SMALL].sum() / max(sizes.sum(), 1)),
                    "lone_blobs_mpx": float((sizes >= SMALL).sum() / mpx),
                    "boundary_density": float(bnd.mean()), "roughness": changed / max(fg, 1),
                    "frag_mpx": frag / mpx, "holes_mpx": holes / mpx})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="results/gtfree/fibsem")
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    data = pd.read_csv(a.data)
    for n, r in enumerate(data.itertuples(index=False), 1):
        masks = [read_image(root / getattr(r, f"label_{s}")) for s in SLOTS]
        D = pairwise_dice(masks)
        agree = (D.sum(1) - 1) / (len(SLOTS) - 1)
        for s, ag, t in zip(SLOTS, agree, slot_terms(masks)):
            path = Path(getattr(r, f"label_{s}"))
            rows.append({"image_id": r.image_id, "slot": s, "file": f"{path.parent.name}/{path.name}",
                         "agreement": ag, **t})
        if n % 25 == 0:
            print(f"  {n}/{len(data)}", flush=True)
    df = pd.DataFrame(rows)
    df["rank_in_image"] = df.groupby("image_id").agreement.rank(ascending=False, method="first").astype(int)
    df = df.sort_values(["image_id", "rank_in_image"], kind="stable")
    df.to_csv(out / "scores_fibsem.csv", index=False)
    df.drop(columns=["rank_in_image"]).to_csv(out / "terms_fibsem.csv", index=False)
    df[["file"]].to_csv(out / "submission_fibsem_rankings.csv", index=False)
    print(f"{df.image_id.nunique()} images -> {out}/submission_fibsem_rankings.csv")


if __name__ == "__main__":
    main()
