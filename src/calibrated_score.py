#!/usr/bin/env python3
"""
Final quality score: an equal-weight sum of GT-free terms, with GT used only to
calibrate the direction of each term (and to drop terms whose direction is not
reliable).

For candidate i in group g (a 3D volume, or a FIB-SEM image) and term t:

    z_it = (x_it - median_g x_t) / std_g x_t          within-group standardisation
    Q_i  = (1 / |T*|) * sum_{t in T*} s_t * z_it       equal weights

Calibration on the GT groups (the only step that reads GT):
    rho_gt = Spearman(x_t, y) within group g, with
             y = true Dice (CryoET, placenta), or
             y = 1 for the proofread slot, else 0 (FIB-SEM: the task is to find it)
    s_t    = sign(mean_g rho_gt) if that direction is reliable, else 0
             reliable: >= 5 groups -> one-sided binomial sign test p < 0.05
                       <  5 groups -> every group has the same sign
    T*     = {t : s_t != 0}   (falls back to agreement with s = +1 if empty)

So the weights stay equal (1/|T*|). GT decides only each term's sign and
whether it is used. Scoring needs no GT and runs on any volume or image.

Honest evaluation: calibration is refit inside grouped cross-validation, and
each held-out group is scored with signs that never saw its GT.
  CryoET, placenta : leave one GT volume out
  FIB-SEM          : leave one acquisition batch out (near-duplicate images
                     share a batch, so image-level folds would leak)

Inputs (written by gtfree_qa.py / fibsem_submission.py):
  results/gtfree/<ds>/eval_terms_with_dice.csv     (3D, after `gtfree_qa.py evaluate`)
  results/gtfree/fibsem/terms_fibsem.csv + data/fibsem/key.csv + data/fibsem/data.csv

Usage:
  python src/calibrated_score.py --dataset cryoet
  python src/calibrated_score.py --dataset placenta
  python src/calibrated_score.py --dataset fibsem
  # held-back test set: terms for the new data.csv, then apply the saved signs (no key.csv needed)
  python src/fibsem_submission.py --data <test>/data.csv --root <test> --out results/gtfree/fibsem_test
  python src/calibrated_score.py --dataset fibsem --apply results/gtfree/fibsem_test/terms_fibsem.csv
Output: results/calibrated/<ds>/{calibration.json, cv_per_group.csv,
        scores_<ds>.csv, submission_<ds>_rankings.csv}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TERMS = {
    "cryoet": ["agreement", "edge", "app_self", "physics"],
    "placenta": ["agreement", "edge", "app_self", "physics"],
    "fibsem": ["agreement", "fg_frac", "lone_frac", "lone_blob_share", "lone_blobs_mpx",
               "boundary_density", "roughness", "frag_mpx", "holes_mpx"],
}


# ----------------------------------------------------------------------------- data
def load(ds, gtfree_dir, fibsem_root):
    if ds in ("cryoet", "placenta"):
        df = pd.read_csv(Path(gtfree_dir) / ds / "eval_terms_with_dice.csv")
        df = df.rename(columns={"volume": "group", "label": "file", "true_dice": "y"})
        return df, None
    df = pd.read_csv(Path(gtfree_dir) / "fibsem" / "terms_fibsem.csv").rename(columns={"image_id": "group"})
    key = pd.read_csv(Path(fibsem_root) / "key.csv").melt(id_vars="image_id", var_name="slot", value_name="role")
    key = key.rename(columns={"image_id": "group"})
    df = df.merge(key, on=["group", "slot"], how="left")
    df["y"] = np.where(df.role.isna(), np.nan, (df.role == "proofread").astype(float))
    data = pd.read_csv(Path(fibsem_root) / "data.csv").set_index("image_id")
    folds = df.group.map(data.image.str.extract(r"(batch_\d+)")[0])
    return df, folds


def standardize(x):
    x = np.asarray(x, float)
    sd = x.std()
    return (x - np.median(x)) / (sd if sd > 1e-12 else 1.0)


def add_z(df, terms):
    for t in terms:
        df[f"z_{t}"] = df.groupby("group")[t].transform(standardize)
    return df


# ----------------------------------------------------------------------------- calibration
def calibrate(df, terms):
    """Sign per term from within-group Spearman with the target, on GT groups only."""
    gt = df[df.y.notna()]
    info = {}
    for t in terms:
        rhos = [stats.spearmanr(g[t], g.y)[0] for _, g in gt.groupby("group")
                if g[t].std() > 0 and g.y.std() > 0]
        rhos = np.asarray([r for r in rhos if np.isfinite(r)])
        n = len(rhos)
        mean = float(rhos.mean()) if n else 0.0
        same = int((np.sign(rhos) == np.sign(mean)).sum()) if n else 0
        if n >= 5:
            p = stats.binomtest(same, n, 0.5, alternative="greater").pvalue
            reliable = p < 0.05
        else:
            p, reliable = float("nan"), n > 0 and same == n
        sign = int(np.sign(mean)) if reliable and mean != 0 else 0
        info[t] = {"sign": sign, "mean_rho": round(mean, 4), "groups": n, "same_sign": same,
                   "sign_test_p": None if np.isnan(p) else float(p)}
    if not any(v["sign"] for v in info.values()):
        info["agreement"]["sign"] = 1  # documented fallback
    return info


def score(df, info):
    used = [t for t, v in info.items() if v["sign"]]
    return sum(info[t]["sign"] * df[f"z_{t}"] for t in used) / len(used)


# ----------------------------------------------------------------------------- metrics
def group_metrics(ds, s, y):
    s, y = np.asarray(s, float), np.asarray(y, float)
    order = np.argsort(-s, kind="stable")
    if ds == "fibsem":  # find the proofread slot
        rank = int(np.where(y[order] == 1)[0][0]) + 1
        return {"proofread_top1": float(rank == 1), "proofread_rank": rank, "mrr": 1.0 / rank}
    pick = order[0]
    rho = stats.spearmanr(s, y)[0] if np.ptp(s) > 1e-12 and np.ptp(y) > 1e-12 else np.nan
    disc = 1 / np.log2(np.arange(2, len(y) + 2))
    gain = y - y.min()
    ideal = np.sort(gain)[::-1] @ disc
    return {"spearman": rho, "top1": float(y[pick] >= y.max() - 1e-12), "regret": float(y.max() - y[pick]),
            "ndcg": float(gain[order] @ disc / ideal) if ideal > 0 else np.nan}


def evaluate(ds, df, terms, folds):
    """Grouped CV: calibrate without the held-out fold, score it, collect metrics."""
    gt = df[df.y.notna()].copy()
    fold_of = (folds.loc[gt.index] if folds is not None else gt.group)
    rows, signs = [], {}
    for f in sorted(fold_of.unique()):
        test = fold_of == f
        info = calibrate(gt[~test], terms)
        signs[str(f)] = {t: v["sign"] for t, v in info.items()}
        te = gt[test].assign(Q=score(gt[test], info))
        for grp, g in te.groupby("group"):
            rows.append({"fold": f, "group": grp, **group_metrics(ds, g.Q, g.y)})
    return pd.DataFrame(rows), signs


def reference(ds, df, cols_signs):
    """Uncalibrated references (no GT): fixed pre-declared directions."""
    gt = df[df.y.notna()]
    out = {}
    for name, cs in cols_signs.items():
        q = sum(s * gt[f"z_{c}"] for c, s in cs.items()) / len(cs)
        m = [group_metrics(ds, q[g.index], g.y) for _, g in gt.groupby("group")]
        out[name] = pd.DataFrame(m).mean().round(3).to_dict()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=TERMS)
    p.add_argument("--gtfree-dir", default="results/gtfree")
    p.add_argument("--fibsem-root", default="data/fibsem")
    p.add_argument("--out", default="results/calibrated")
    p.add_argument("--apply", default=None, metavar="TERMS_CSV",
                   help="score a NEW set (e.g. the held-back FIB-SEM test images) with the signs saved in "
                        "<out>/<ds>/calibration.json; reads no GT. TERMS_CSV: terms_fibsem.csv written by "
                        "fibsem_submission.py for the new data.csv (3D: eval_terms_with_dice.csv or terms.csv)")
    a = p.parse_args()
    ds, terms = a.dataset, TERMS[a.dataset]
    out = Path(a.out) / ds
    out.mkdir(parents=True, exist_ok=True)
    if a.apply:
        info = json.load(open(out / "calibration.json"))["calibration"]
        df = pd.read_csv(a.apply).rename(columns={"image_id": "group", "volume": "group", "label": "file"})
        df = add_z(df, terms)
        df["Q"] = score(df, info)
        df["rank_in_group"] = df.groupby("group").Q.rank(ascending=False, method="first").astype(int)
        df = df.sort_values(["group", "rank_in_group"], kind="stable")
        dst = out / f"submission_{ds}_rankings_applied.csv"
        df[["file"]].to_csv(dst, index=False)
        used = {t: v["sign"] for t, v in info.items() if v["sign"]}
        print(f"Scored {df.group.nunique()} groups with saved signs {used} -> {dst}")
        return
    df, folds = load(ds, a.gtfree_dir, a.fibsem_root)
    df = add_z(df, terms)

    cv, fold_signs = evaluate(ds, df, terms, folds)
    final = calibrate(df, terms)                       # calibrated on all GT groups
    df["Q"] = score(df, final)
    df["rank_in_group"] = df.groupby("group").Q.rank(ascending=False, method="first").astype(int)
    df = df.sort_values(["group", "rank_in_group"], kind="stable")
    df[["file"]].to_csv(out / f"submission_{ds}_rankings.csv", index=False)
    df[["group", "file", "Q", "rank_in_group", "y"] + terms].to_csv(out / f"scores_{ds}.csv", index=False)
    cv.to_csv(out / "cv_per_group.csv", index=False)

    refs = {"agreement only (no GT)": {"agreement": 1}}
    if ds != "fibsem":
        refs["agreement+image, all +1 (no GT)"] = {t: 1 for t in terms}
    ref = reference(ds, df, refs)
    summary = {"dataset": ds, "terms": terms, "calibration": final, "cv_fold_signs": fold_signs,
               "cv_mean": cv.drop(columns=["fold", "group"]).mean().round(4).to_dict(),
               "references_on_gt_groups": ref, "gt_groups": int(df[df.y.notna()].group.nunique()),
               "scored_groups": int(df.group.nunique())}
    json.dump(summary, open(out / "calibration.json", "w"), indent=1)

    pd.set_option("display.width", 200)
    print(f"== {ds}: calibrated equal-weight score ({summary['gt_groups']} GT groups, {summary['scored_groups']} scored)")
    print(pd.DataFrame(final).T[["sign", "mean_rho", "groups", "same_sign", "sign_test_p"]].to_string())
    print("\nSigns per CV fold:")
    print(pd.DataFrame(fold_signs).T.to_string())
    print("\nHeld-out (grouped CV) mean:", summary["cv_mean"])
    for k, v in ref.items():
        print(f"Reference {k}: {v}")
    print(f"-> {out}/submission_{ds}_rankings.csv")


if __name__ == "__main__":
    main()
