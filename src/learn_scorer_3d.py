#!/usr/bin/env python3
"""
Evaluate the 3D label features and a small learned scorer on them.

1. Per feature: Spearman with true Dice inside each volume, averaged.
2. Learned scorer, leave-one-volume-out: train on all other GT volumes,
   score the held-out volume's predictions, measure Spearman / top-1 /
   regret (true Dice of the best prediction minus that of the pick).

Features are used raw and relative to the volume ("rel_": minus the median
over that volume's predictions), because absolute levels differ between
volumes. Target: true Dice minus the volume's mean true Dice.
Ground-truth rows are never used for training; they are scored to show
where the ground truth would rank.

Usage:
    python src/learn_scorer_3d.py results/features3d_cryoet.csv [results/features3d_placenta.csv ...]
"""
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ID_COLS = {"dataset", "volume", "label", "is_gt", "true_dice", "target"}


def load(paths):
    dfs = []
    for p in paths:
        d = pd.read_csv(p)
        d["dataset"] = p.split("features3d_")[-1].replace(".csv", "")
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    base = [c for c in df.columns if c not in ID_COLS]
    for c in base:  # relative to the volume's predictions (no GT involved)
        med = df[~df.is_gt].groupby("volume")[c].median()
        df[f"rel_{c}"] = df[c] - df["volume"].map(med)
    pm = df[~df.is_gt].groupby("volume")["true_dice"].mean()
    df["target"] = df["true_dice"] - df["volume"].map(pm)
    return df, base


def rank_metrics(score, dice):
    score, dice = np.asarray(score), np.asarray(dice)
    rho = spearmanr(score, dice)[0] if np.ptp(score) > 0 else np.nan
    pick = int(np.argmax(score))
    return rho, float(dice[pick] == dice.max()), float(dice.max() - dice[pick])


def feature_table(df, base):
    print("== Single features: mean Spearman with true Dice within a volume (sign = direction)")
    rows = []
    for c in base:
        r = {"feature": c}
        for ds, d in df[~df.is_gt].groupby("dataset"):
            r[ds] = np.nanmean([spearmanr(v[c], v["true_dice"])[0] for _, v in d.groupby("volume")])
        rows.append(r)
    t = pd.DataFrame(rows).set_index("feature")
    t["mean_abs"] = t.abs().mean(axis=1)
    print(t.sort_values("mean_abs", ascending=False).round(3).to_string())
    return t


def lovo(df, feats, model_fn, label):
    """Leave one volume out over all volumes in df."""
    res, gt_ranks = [], []
    for vol in df.volume.unique():
        tr = df[(df.volume != vol) & ~df.is_gt]
        te = df[df.volume == vol]
        m = model_fn().fit(tr[feats].values, tr["target"].values)
        s = m.predict(te[feats].values)
        pr = ~te.is_gt.values
        rho, top1, regret = rank_metrics(s[pr], te["true_dice"].values[pr])
        res.append({"model": label, "volume": vol, "spearman": rho, "top1": top1, "regret": regret})
        if (~pr).any():
            gt_ranks.append(int((s[pr] > s[~pr][0]).sum()) + 1)
    r = pd.DataFrame(res)
    return r, gt_ranks


def main():
    paths = sys.argv[1:] or ["results/features3d_cryoet.csv"]
    df, base = load(paths)
    feature_table(df, base)

    no_agree = [c for c in base if c != "agreement"]
    sets = {
        "label-only raw (no other predictions used)": no_agree,
        "label-only": no_agree + [f"rel_{c}" for c in no_agree],
        "label-only+agreement": base + [f"rel_{c}" for c in base],
    }
    models = {
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "gboost": lambda: GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05,
                                                    subsample=0.8, random_state=0),
    }
    print("\n== Learned scorer, leave-one-volume-out")
    scopes = [(ds, d) for ds, d in df.groupby("dataset")]
    if df.dataset.nunique() > 1:
        scopes.append(("pooled", df))
    summary = []
    for scope, d in scopes:
        if d.volume.nunique() < 2:
            continue
        # agreement alone, for reference (no training)
        ag = [rank_metrics(v[~v.is_gt]["agreement"], v[~v.is_gt]["true_dice"]) for _, v in d.groupby("volume")]
        summary.append({"scope": scope, "model": "agreement alone (no training)",
                        "spearman": np.nanmean([a[0] for a in ag]), "top1": np.mean([a[1] for a in ag]),
                        "regret": np.mean([a[2] for a in ag]), "GT_rank": ""})
        for sname, feats in sets.items():
            for mname, fn in models.items():
                r, gtr = lovo(d, feats, fn, f"{mname} / {sname}")
                summary.append({"scope": scope, "model": f"{mname} / {sname}",
                                "spearman": r.spearman.mean(), "top1": r.top1.mean(),
                                "regret": r.regret.mean(), "GT_rank": " ".join(map(str, gtr))})
    s = pd.DataFrame(summary)
    pd.set_option("display.width", 220)
    print(s.round(3).to_string(index=False))
    print("\nregret = true Dice of the best prediction minus that of the pick (0 = picked the best)")
    print("GT_rank = where the ground truth lands among the predictions by the learned score, per held-out volume")

    # what the gradient boosting model leans on (fit on everything, label-only)
    d = df[~df.is_gt]
    m = models["gboost"]().fit(d[sets["label-only"]].values, d["target"].values)
    imp = pd.Series(m.feature_importances_, index=sets["label-only"]).sort_values(ascending=False)
    print("\nTop feature importances (gradient boosting, label-only, all GT volumes):")
    print(imp.head(10).round(3).to_string())


if __name__ == "__main__":
    main()
