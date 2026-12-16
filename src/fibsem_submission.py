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

Usage:
    python src/fibsem_submission.py --data data/fibsem/data.csv --root data/fibsem
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_dice_ranking import SLOTS, pairwise_dice, read_image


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
        for s, ag in zip(SLOTS, agree):
            path = Path(getattr(r, f"label_{s}"))
            rows.append({"image_id": r.image_id, "slot": s, "file": f"{path.parent.name}/{path.name}",
                         "agreement": ag})
        if n % 25 == 0:
            print(f"  {n}/{len(data)}", flush=True)
    df = pd.DataFrame(rows)
    df["rank_in_image"] = df.groupby("image_id").agreement.rank(ascending=False, method="first").astype(int)
    df = df.sort_values(["image_id", "rank_in_image"], kind="stable")
    df.to_csv(out / "scores_fibsem.csv", index=False)
    df[["file"]].to_csv(out / "submission_fibsem_rankings.csv", index=False)
    print(f"{df.image_id.nunique()} images -> {out}/submission_fibsem_rankings.csv")


if __name__ == "__main__":
    main()
