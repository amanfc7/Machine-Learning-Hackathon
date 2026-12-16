#!/usr/bin/env python3
"""
Slice-to-slice consistency of 3D labels (no ground truth needed).

For each label: Dice between the label and itself shifted by one voxel along
an axis (z, y, x). A label that changes smoothly between neighbouring slices
scores high; labels made or damaged slice by slice score lower.
Checked like the other scores: per volume, Spearman with true Dice, top-1,
and where the ground truth would rank among the predictions.

Usage: python src/slice_consistency.py --root data/cryoet   (needs results/<root name>_agreement.csv)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.stats import spearmanr


def shift_dice(m, axis):
    a = np.take(m, range(1, m.shape[axis]), axis=axis)
    b = np.take(m, range(0, m.shape[axis] - 1), axis=axis)
    s = np.count_nonzero(a) + np.count_nonzero(b)
    return 2.0 * np.count_nonzero(a & b) / s if s else 1.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    root = Path(p.parse_args().root)
    ag = pd.read_csv(Path("results") / f"{root.name}_agreement.csv").set_index("prediction")
    rows = []
    for gt_path in sorted((root / "sample_groundtruth").glob("*_gt.tif*")):
        vol = gt_path.name.split("_gt")[0]
        labels = [("GROUND_TRUTH", gt_path)] + [(q.name, q) for q in sorted((root / "segmentations").glob(f"{vol}_pred_*.tif*"))]
        for name, path in labels:
            m = tifffile.imread(path) > 0
            r = {"volume": vol, "prediction": name,
                 "cons_z": shift_dice(m, 0), "cons_y": shift_dice(m, 1), "cons_x": shift_dice(m, 2)}
            r["cons_mean"] = (r["cons_z"] + r["cons_y"] + r["cons_x"]) / 3
            if name in ag.index:
                r["true_dice"], r["agreement"] = ag.loc[name, "true_dice"], ag.loc[name, "agreement"]
            rows.append(r)
    df = pd.DataFrame(rows)
    out = Path("results") / f"{root.name}_slice_consistency.csv"
    df.to_csv(out, index=False)

    feats = ["agreement", "cons_z", "cons_y", "cons_x", "cons_mean"]
    summ = []
    for vol, v in df.groupby("volume"):
        pr, gt = v[v["prediction"] != "GROUND_TRUTH"], v[v["prediction"] == "GROUND_TRUTH"].iloc[0]
        r = {"volume": vol}
        for f in feats:
            r[f"rho_{f}"] = spearmanr(pr[f], pr["true_dice"])[0]
            r[f"top1_{f}"] = float(np.argmax(pr[f].values) == np.argmax(pr["true_dice"].values))
            if f != "agreement":
                r[f"GTrank_{f}"] = int((pr[f] > gt[f]).sum()) + 1
        summ.append(r)
        print(f"\n{vol}: consistency z / y / x    (GT first, then predictions by true Dice)")
        for _, x in pd.concat([v[v["prediction"] == "GROUND_TRUTH"], pr.sort_values("true_dice", ascending=False)]).iterrows():
            td = "" if x["prediction"] == "GROUND_TRUTH" else f"true {x['true_dice']:.3f}"
            print(f"  {x['prediction']:24s} {x['cons_z']:.3f} {x['cons_y']:.3f} {x['cons_x']:.3f}   {td}")
    s = pd.DataFrame(summ)
    pd.set_option("display.width", 250)
    print("\nSpearman with true Dice (per volume):")
    print(s[["volume"] + [f"rho_{f}" for f in feats]].round(3).to_string(index=False))
    print("Mean:   " + "  ".join(f"{f} {s[f'rho_{f}'].mean():.3f}" for f in feats))
    print("Top-1:  " + "  ".join(f"{f} {s[f'top1_{f}'].mean():.2f}" for f in feats))
    print("GT rank among predictions (1 = most consistent):")
    print(s[["volume"] + [f"GTrank_{f}" for f in feats[1:]]].to_string(index=False))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
