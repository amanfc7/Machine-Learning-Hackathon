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
    # also rank every volume (feature tables from features_3d.py --all), writing submission CSVs:
    python src/learn_scorer_3d.py results/features3d_cryoet_all.csv results/features3d_placenta_all.csv --predict-all
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ID_COLS = {"dataset", "volume", "label", "is_gt", "true_dice", "target"}


def load(paths, extra=None):
    dfs = []
    for p in paths:
        d = pd.read_csv(p)
        d["dataset"] = p.replace("\\", "/").split("features3d_")[-1].replace(".csv", "").replace("_all", "")
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    if extra:  # error-model scores (error_model.py scores_*.csv), matched by file name;
        # with several files the first one wins for a candidate scored in more than one
        e = pd.concat([pd.read_csv(x) for x in extra], ignore_index=True)
        gt_names = df[df.is_gt].set_index("volume")["label"]
        e["label"] = [gt_names.get(v, c) if c == "GROUND_TRUTH" else c for v, c in zip(e.volume, e.candidate)]
        e = e.drop_duplicates("label", keep="first")
        df = df.merge(e[["label", "est_dice"]].rename(columns={"est_dice": "err_est_dice"}), on="label", how="left")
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


def predict_all(df, feats, model_fn, out_dir):
    """Fit on all GT volumes (pooled), score every prediction, write rankings.

    scores_<ds>.csv also holds score_oof: for GT volumes the leave-one-volume-out score
    (model fitted without that volume), elsewhere the same as score. Use score_oof
    whenever GT volumes are used to validate something downstream (maps, triage).
    """
    train_df = df[~df.is_gt & df.target.notna()]
    model = model_fn().fit(train_df[feats].values, train_df["target"].values)
    pr = df[~df.is_gt].copy()
    missing = pr[pr[feats].isna().any(axis=1)]
    if len(missing):
        raise SystemExit(f"{len(missing)} predictions lack a feature value (e.g. no error-model score) in volumes "
                         f"{sorted(missing.volume.unique())[:10]}; score them first or pick a feature set without err_")
    pr["score"] = model.predict(pr[feats].values)
    pr["score_oof"] = pr["score"]
    for vol in train_df.volume.unique():
        m = model_fn().fit(train_df.loc[train_df.volume != vol, feats].values,
                           train_df.loc[train_df.volume != vol, "target"].values)
        sel = pr.volume == vol
        pr.loc[sel, "score_oof"] = m.predict(pr.loc[sel, feats].values)
    pr["rank_in_volume"] = pr.groupby("volume")["score"].rank(ascending=False, method="first").astype(int)
    pr = pr.sort_values(["dataset", "volume", "rank_in_volume"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for ds, d in pr.groupby("dataset"):
        d[["label"]].rename(columns={"label": "file"}).to_csv(out_dir / f"submission_{ds}_rankings.csv", index=False)
        cols = ["volume", "label", "rank_in_volume", "score", "score_oof"] + \
            (["err_est_dice"] if "err_est_dice" in d else []) + ["true_dice"]
        d[cols].to_csv(out_dir / f"scores_{ds}.csv", index=False)
        n_vol = d.volume.nunique()
        print(f"  {ds}: {n_vol} volumes, {len(d)} predictions -> {out_dir / f'submission_{ds}_rankings.csv'}")
        # sanity check on GT volumes (in-sample, so optimistic)
        g = d[d.true_dice.notna()]
        if len(g):
            rho = np.mean([spearmanr(v.score, v.true_dice)[0] for _, v in g.groupby("volume")])
            print(f"     in-sample Spearman on its {g.volume.nunique()} GT volumes: {rho:.3f} (optimistic: trained on them)")
    return pr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", default=["results/features3d_cryoet.csv"])
    ap.add_argument("--predict-all", action="store_true",
                    help="after evaluating, fit on all GT volumes and rank every volume")
    ap.add_argument("--model", default="gboost", choices=["gboost", "ridge"])
    ap.add_argument("--features", default="error model + label-only",
                    choices=[p + f for p in ("", "error model + ") for f in
                             ("label-only raw (no other predictions used)", "label-only", "label-only+agreement")])
    ap.add_argument("--out", default="results/rankings_3d")
    ap.add_argument("--extra", nargs="+", default=None,
                    help="error-model scores CSV(s) to add as a feature (err_est_dice); first file wins on overlap, "
                         "e.g. leave-one-out scores_all.csv first, then scores_final.csv for the volumes without GT")
    args = ap.parse_args()
    df_all, base = load(args.paths, args.extra)
    gt_vols = df_all.loc[df_all.true_dice.notna(), "volume"].unique()
    if args.extra:  # evaluate only where the error-model score exists
        gt_vols = [v for v in gt_vols if df_all.loc[df_all.volume == v, "err_est_dice"].notna().all()]
    df = df_all[df_all.volume.isin(gt_vols)].copy()   # evaluation only where ground truth exists
    print(f"{df_all.volume.nunique()} volumes loaded, {len(gt_vols)} with ground truth used for evaluation\n")
    feature_table(df, base)

    no_agree = [c for c in base if c != "agreement"]
    err = [c for c in base if c.startswith("err_")]
    no_agree = [c for c in no_agree if c not in err]
    lab = [c for c in base if c not in err]
    sets = {
        "label-only raw (no other predictions used)": no_agree,
        "label-only": no_agree + [f"rel_{c}" for c in no_agree],
        "label-only+agreement": lab + [f"rel_{c}" for c in lab],
    }
    if err:
        sets["error model + label-only raw (no other predictions used)"] = no_agree + err
        sets["error model + label-only"] = sets["label-only"] + err + [f"rel_{c}" for c in err]
        sets["error model + label-only+agreement"] = sets["label-only+agreement"] + err + [f"rel_{c}" for c in err]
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
        if "err_est_dice" in d:
            em = [rank_metrics(v[~v.is_gt]["err_est_dice"], v[~v.is_gt]["true_dice"]) for _, v in d.groupby("volume")]
            summary.append({"scope": scope, "model": "error model alone (no training)",
                            "spearman": np.nanmean([a[0] for a in em]), "top1": np.mean([a[1] for a in em]),
                            "regret": np.mean([a[2] for a in em]), "GT_rank": ""})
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

    if args.predict_all:
        if args.features not in sets:
            raise SystemExit(f"--features '{args.features}' needs the error-model scores: pass --extra")
        print(f"\n== Ranking every volume: {args.model} / {args.features}, trained on all {len(gt_vols)} GT volumes")
        predict_all(df_all, sets[args.features], models[args.model], Path(args.out))


if __name__ == "__main__":
    main()
