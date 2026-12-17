#!/usr/bin/env python3
"""
Agreement baseline for the 3D datasets (1: CryoET, 2: placenta), checked
against the few volumes that have ground truth.

Method under test (needs NO ground truth):
    agreement score of a prediction = mean Dice against the other predictions
    of the same volume.
Reference ("true quality"): Dice against <volume>_gt.tif(f).

Reported per volume: Spearman / Kendall correlation between agreement and true
Dice, top-1 (does the highest-agreement prediction have the highest true
Dice?), and where the truly best prediction lands in the agreement ranking.
Ground truth is not among the candidates here (unlike dataset 3).

Usage:
    python src/evaluate_volume_ranking.py --root data/placenta
    python src/evaluate_volume_ranking.py --root data/cryoet --ignore    # macro over all labels
Expects <root>/sample_groundtruth/<VOL>_gt.tif[f] and <root>/segmentations/<VOL>_pred_*.tif
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.stats import kendalltau, spearmanr


def dice_per_class(a, b, classes):
    out = []
    for c in classes:
        ma, mb = a == c, b == c
        total = np.count_nonzero(ma) + np.count_nonzero(mb)
        out.append(1.0 if total == 0 else 2.0 * np.count_nonzero(ma & mb) / total)
    return float(np.mean(out))


def safe_corr(fn, x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return fn(x, y)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--ignore", type=int, nargs="*", default=[0],
                   help="label values not scored (default 0; pass --ignore with no value to score all)")
    p.add_argument("--out", default=None, help="per-prediction CSV (default results/<root name>_agreement.csv)")
    args = p.parse_args()

    root = Path(args.root)
    gts = sorted((root / "sample_groundtruth").glob("*_gt.tif*"))
    if not gts:
        sys.exit(f"No ground truth found in {root / 'sample_groundtruth'}")

    rows, summary = [], []
    for gt_path in gts:
        vol = gt_path.name.split("_gt")[0]
        pred_paths = sorted((root / "segmentations").glob(f"{vol}_pred_*.tif*"))
        if len(pred_paths) < 2:
            print(f"Skipping {vol}: {len(pred_paths)} predictions on disk", file=sys.stderr)
            continue
        gt = tifffile.imread(gt_path)
        preds = [tifffile.imread(pp) for pp in pred_paths]
        bad = [pp.name for pp, pr in zip(pred_paths, preds) if pr.shape != gt.shape]
        if bad:
            sys.exit(f"{vol}: shape mismatch with GT {gt.shape}: {bad}")
        classes = [c for c in np.unique(np.concatenate([np.unique(x) for x in [gt, *preds]]))
                   if c not in args.ignore]

        n = len(preds)
        D = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                D[i, j] = D[j, i] = dice_per_class(preds[i], preds[j], classes)
        agree = (D.sum(1) - 1) / (n - 1)
        truth = np.array([dice_per_class(pr, gt, classes) for pr in preds])

        best_true = int(np.argmax(truth))
        rank_of_best = int((agree > agree[best_true]).sum()) + 1
        rank_of_worst = int((agree < agree[int(np.argmin(truth))]).sum()) + 1
        summary.append({
            "volume": vol, "n_preds": n,
            "spearman": safe_corr(spearmanr, agree, truth),
            "kendall": safe_corr(kendalltau, agree, truth),
            "top1": float(int(np.argmax(agree)) == best_true),
            "agree_rank_of_true_best": rank_of_best,
            "agree_rank_of_true_worst_from_bottom": rank_of_worst,
            "true_dice_of_agree_pick": truth[int(np.argmax(agree))],
            "true_dice_best": truth.max(), "true_dice_median": float(np.median(truth)),
        })
        fg = {int(c): float(np.mean(gt == c)) for c in classes}
        print(f"\n== {vol}: {n} predictions, scored classes {list(map(int, classes))}, "
              f"GT class fractions {({k: round(v, 3) for k, v in fg.items()})}")
        order = np.argsort(-truth)
        for i in order:
            mark = " <- agreement pick" if i == int(np.argmax(agree)) else ""
            print(f"  {pred_paths[i].name:24s} true {truth[i]:.4f}   agree {agree[i]:.4f}"
                  f"   (agree rank {int((agree > agree[i]).sum()) + 1}){mark}")
            rows.append({"volume": vol, "prediction": pred_paths[i].name,
                         "true_dice": truth[i], "agreement": agree[i]})

    out = Path(args.out or f"results/{root.name}_agreement.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)

    s = pd.DataFrame(summary)
    print("\n== Summary (one row per GT volume) ==")
    print(s.round(4).to_string(index=False))
    print(f"\nMean Spearman {s.spearman.mean():.3f} | mean Kendall {s.kendall.mean():.3f} | "
          f"top-1 {s.top1.mean():.2f} (chance ~{np.mean(1 / s.n_preds):.2f})")
    print(f"Per-prediction results saved to {out}")


if __name__ == "__main__":
    main()
