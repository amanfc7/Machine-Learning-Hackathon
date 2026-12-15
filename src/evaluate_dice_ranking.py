#!/usr/bin/env python3
"""
Step 6: evaluate a no-ground-truth quality score against real quality.

Method under test (needs NO ground truth):
    agreement score of a prediction = mean Dice against the other predictions
    of the same image.

Reference ("true quality", uses key.csv):
    key.csv says which slot (A-D) holds the 'proofread' segmentation (the
    ground truth) and which hold model_1..model_3. True quality of a slot =
    Dice against the proofread slot (the proofread slot itself scores 1.0).

Reported:
    - Spearman and Kendall rank correlation between score and true quality
      (per image, then averaged)
    - Top-1 accuracy: does the highest-scoring slot match the truly best slot?
      Ties in the score are handled fairly (credit is split among tied slots).
    Two settings:
      all4   : rank all four slots (proofread is one of the candidates)
      models : rank only the three model slots (proofread excluded from
               the candidates, but still used as the reference)

Usage:
    python src/evaluate_dice_ranking.py --data data/fibsem/data.csv --key data/fibsem/key.csv \
        --root data/fibsem
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

SLOTS = ["A", "B", "C", "D"]


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def read_image(path):
    try:
        import tifffile
        arr = tifffile.imread(str(path))
    except ImportError:
        from skimage import io
        arr = io.imread(str(path))
    arr = np.squeeze(arr)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        # RGB(A) label image -> one integer per unique colour
        rgb = arr[..., :3].astype(np.int64)
        arr = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    return arr


# --------------------------------------------------------------------------
# Dice
# --------------------------------------------------------------------------
def dice(a, b, ignore=(0,), binary=False):
    """Macro-averaged Dice over classes present in either mask.

    - ignore: label values not counted as classes (default: 0 = background)
    - binary: treat every non-ignored label as one single foreground class
    - both masks empty -> 1.0 (they agree that nothing is there)
    """
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")

    if binary:
        fa = ~np.isin(a, ignore)
        fb = ~np.isin(b, ignore)
        total = fa.sum() + fb.sum()
        return 1.0 if total == 0 else 2.0 * np.logical_and(fa, fb).sum() / total

    classes = np.union1d(np.unique(a), np.unique(b))
    classes = [c for c in classes if c not in ignore]
    if not classes:
        return 1.0
    scores = []
    for c in classes:
        ma, mb = (a == c), (b == c)
        total = ma.sum() + mb.sum()
        scores.append(1.0 if total == 0 else 2.0 * np.logical_and(ma, mb).sum() / total)
    return float(np.mean(scores))


def pairwise_dice(masks, **kw):
    n = len(masks)
    D = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = dice(masks[i], masks[j], **kw)
    return D


# --------------------------------------------------------------------------
# Ranking metrics
# --------------------------------------------------------------------------
def top1_credit(score, truth, tol=1e-9):
    """Fraction of the top-scoring candidates that are truly best.
    Equals 1 or 0 when there are no ties; splits credit if scores are tied."""
    score, truth = np.asarray(score), np.asarray(truth)
    top = np.where(score >= score.max() - tol)[0]
    best = set(np.where(truth >= truth.max() - tol)[0])
    return sum(t in best for t in top) / len(top)


def safe_corr(fn, x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan  # correlation undefined for constant input
    return fn(x, y)[0]


def evaluate_ranking(score, truth):
    return {
        "spearman": safe_corr(spearmanr, score, truth),
        "kendall": safe_corr(kendalltau, score, truth),
        "top1": top1_credit(score, truth),
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data.csv")
    p.add_argument("--key", default="key.csv")
    p.add_argument("--root", default=".", help="Folder the CSV paths are relative to")
    p.add_argument("--binary", action="store_true",
                   help="Treat all non-background labels as one class")
    p.add_argument("--ignore", type=int, nargs="*", default=[0],
                   help="Label values to ignore (default: 0)")
    p.add_argument("--limit", type=int, default=None, help="Only first N images (debug)")
    p.add_argument("--out", default="per_image_results.csv")
    args = p.parse_args()

    root = Path(args.root)
    data = pd.read_csv(args.data).set_index("image_id")
    key = pd.read_csv(args.key).set_index("image_id")
    ids = [i for i in data.index if i in key.index]
    if len(ids) < len(data):
        print(f"Warning: {len(data) - len(ids)} images in data.csv have no key entry.",
              file=sys.stderr)
    if args.limit:
        ids = ids[: args.limit]

    kw = dict(ignore=tuple(args.ignore), binary=args.binary)
    rows = []

    for n, img_id in enumerate(ids, 1):
        names = [key.loc[img_id, s] for s in SLOTS]
        if "proofread" not in names:
            print(f"Skipping {img_id}: no 'proofread' slot in key", file=sys.stderr)
            continue
        gt_idx = names.index("proofread")

        try:
            masks = [read_image(root / data.loc[img_id, f"label_{s}"]) for s in SLOTS]
            D = pairwise_dice(masks, **kw)
        except Exception as e:  # missing file, shape mismatch, ...
            print(f"Skipping {img_id}: {e}", file=sys.stderr)
            continue

        # method under test: mean Dice to the other predictions (no GT used)
        agreement = (D.sum(axis=1) - 1.0) / (len(SLOTS) - 1)
        # reference: true quality = Dice against the proofread slot
        truth = D[:, gt_idx]

        row = {"image_id": img_id}
        for i, s in enumerate(SLOTS):
            row[f"agree_{s}"] = agreement[i]
            row[f"true_{s}"] = truth[i]
            row[f"name_{s}"] = names[i]

        r_all = evaluate_ranking(agreement, truth)
        model_idx = [i for i in range(len(SLOTS)) if i != gt_idx]
        r_mod = evaluate_ranking(agreement[model_idx], truth[model_idx])
        for k, v in r_all.items():
            row[f"all4_{k}"] = v
        for k, v in r_mod.items():
            row[f"models_{k}"] = v

        # which model name did the method pick as best among the models?
        best_pick = model_idx[int(np.argmax(agreement[model_idx]))]
        row["models_pick"] = names[best_pick]
        row["models_true_best"] = names[model_idx[int(np.argmax(truth[model_idx]))]]
        rows.append(row)

        if n % 25 == 0:
            print(f"  processed {n}/{len(ids)}", file=sys.stderr)

    if not rows:
        sys.exit("No images evaluated.")

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    # ---------------- summary ----------------
    print(f"\nEvaluated {len(df)} images "
          f"({'binary' if args.binary else 'macro-averaged per class'} Dice, "
          f"ignoring label(s) {args.ignore})\n")

    for setting, chance in (("all4", 1 / 4), ("models", 1 / 3)):
        label = ("All 4 slots (proofread included as a candidate)"
                 if setting == "all4" else
                 "Model slots only (proofread excluded from candidates)")
        print(f"== {label} ==")
        print(f"  Spearman (mean):  {df[f'{setting}_spearman'].mean():.3f}"
              f"   [{df[f'{setting}_spearman'].isna().sum()} undefined]")
        print(f"  Kendall  (mean):  {df[f'{setting}_kendall'].mean():.3f}")
        print(f"  Top-1 accuracy:   {df[f'{setting}_top1'].mean():.3f}"
              f"   (random chance = {chance:.3f})\n")

    # How good is each model, and which does the method choose?
    print("Mean true Dice (vs proofread) per model:")
    for m in sorted(set(np.concatenate([df[f"name_{s}"].values for s in SLOTS]))):
        if m == "proofread":
            continue
        vals = np.concatenate([df.loc[df[f"name_{s}"] == m, f"true_{s}"].values
                               for s in SLOTS])
        print(f"  {m}: {vals.mean():.3f}  (n={len(vals)})")

    print("\nModel the method picks as best (models-only setting):")
    print(df["models_pick"].value_counts().to_string())
    print("\nModel that is truly best:")
    print(df["models_true_best"].value_counts().to_string())

    print(f"\nPer-image results saved to {args.out}")


if __name__ == "__main__":
    main()
