#!/usr/bin/env python3
"""
Final sweep, 3D (CryoET, placenta): compare every ranking method on identical folds and
select the best one; outcome-level risk metric; review queue; submission.

Inputs (from fs_features3d.py and fs_unet.py): out/<ds>/features.csv,
out/<ds>/unet/scores_lovo.csv, out/<ds>/unet/scores_final.csv.

Protocol (same for every method): leave-one-GT-volume-out. A method's score for the
held-out volume may use GT only of the OTHER GT volumes (unsupervised methods use none).
Metric: correlation of the score with true Dice inside each held-out volume (Spearman,
Pearson, Kendall), top-1, regret, NDCG; averaged over the GT volumes.
`ref_agreement` (mean Dice to the other candidates) is reported as a reference only and is
excluded from selection, following the organisers' remark on consensus methods.

Usage:  python fs_eval3d.py --dataset cryoet
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from xgboost import XGBRanker, XGBRegressor

import fs_common as C

warnings.filterwarnings("ignore")

LABEL = ["fg_frac", "shift_dice_z", "shift_dice_y", "shift_dice_x", "obj_per_mvox", "small_obj_share",
         "small_fg_share", "largest_obj_share", "log_median_obj_size", "obj_size_cv", "shape_score", "shape_deficit",
         "surface_ratio", "erode2_survival", "cavities_per_mvox", "cavity_mass", "fill_gain_z", "roughness"]
IMAGE = ["edge_local_opt", "edge_cut_affinity", "boundary_grad", "edge_peak", "contrast_shell", "contrast_local",
         "fisher_global", "fg_homogeneity", "app_llr_sum", "app_llr_mean", "misfit_fg", "misfit_shell", "otsu_dice_band"]
UNET = ["unet_est_dice"]   # U-Net error model (fs_unet.py): held-out estimate on GT volumes
# Features from the aman-ml-results branch (src/feature_extraction.py, computed on all 576 predictions,
# GT-free, on deterministically sampled slices). Prefixed aman_. inter_prediction_disagreement is
# agreement-based and only used as the reference.
AMAN_LABEL = ["aman_foreground_fraction", "aman_std_slice_foreground_fraction", "aman_slice_foreground_fraction_cv",
              "aman_adjacent_slice_iou_mean", "aman_sampled_slice_component_count_mean",
              "aman_sampled_slice_component_count_std", "aman_median_component_size_mean",
              "aman_largest_component_size_mean", "aman_regional_occupancy_std"]
AMAN_IMAGE = ["aman_boundary_gradient_mean", "aman_boundary_gradient_ratio_mean", "aman_foreground_intensity_mean",
              "aman_foreground_intensity_std_mean", "aman_abs_foreground_background_contrast_mean"]
LABEL = LABEL + AMAN_LABEL
IMAGE = IMAGE + AMAN_IMAGE
# Aman's precomputed scores (risk: higher = worse, so negated to a quality). Those that include
# prediction disagreement are reference-only, like agreement.
AMAN_SCORES = {"aman_isolation_forest_risk": ("Aman: Isolation Forest (risk inverted)", "unsupervised"),
               "aman_robust_feature_risk": ("Aman: robust feature anomaly (risk inverted)", "unsupervised"),
               "aman_combined_review_risk": ("REFERENCE: Aman combined review risk (includes disagreement)", "reference"),
               "aman_spatial_combined_review_risk": ("REFERENCE: Aman spatial combined risk (includes disagreement)", "reference")}
REF = "ref_agreement"
OTHER = {"cryoet": "placenta", "placenta": "cryoet"}


def load_aman(out, ds):
    a = Path(out).parent / "aman"
    f = pd.read_csv(a / "prediction_features.csv").query("dataset == @ds")
    f = f.rename(columns={c: f"aman_{c}" for c in f.columns if c not in ("dataset", "sample_id", "prediction_file")})
    f["aman_abs_foreground_background_contrast_mean"] = f.aman_foreground_background_contrast_mean.abs()
    u = pd.read_csv(a / f"unsupervised_assessment_{ds}.csv")[
        ["prediction_file", "isolation_forest_risk", "robust_feature_risk", "combined_review_risk"]]
    sp = pd.read_csv(a / f"spatial_assessment_{ds}.csv")[["prediction_file", "combined_review_risk"]].rename(
        columns={"combined_review_risk": "spatial_combined_review_risk"})
    u = u.merge(sp, on="prediction_file").rename(columns=lambda c: c if c == "prediction_file" else f"aman_{c}")
    f = f.merge(u, on="prediction_file", how="left")
    return f.rename(columns={"sample_id": "volume", "prediction_file": "label"}).drop(columns=["dataset"])


def load(out, ds):
    """All candidates (from Aman's table), with this sweep's features where computed.

    A feature column is used only if it exists for every candidate, so rankings can be
    produced for all volumes (placenta: this sweep's features exist only for the GT volumes,
    so placenta methods use Aman's features).
    """
    base = load_aman(out, ds)
    mine = pd.read_csv(out / ds / "features.csv")
    f = base.merge(mine.drop(columns=["volume"]), on="label", how="left")
    u = out / ds / "unet"
    if (u / "scores_lovo.csv").exists() and (u / "scores_final.csv").exists():
        lo = pd.read_csv(u / "scores_lovo.csv")[["label", "unet_est_dice"]]
        fi = pd.read_csv(u / "scores_final.csv")[["label", "unet_est_dice"]]
        fi = fi[~fi.label.isin(lo.label)]            # GT volumes: held-out (LOVO) estimate only
        f = f.merge(pd.concat([lo, fi]), on="label", how="left")
    feats = [c for c in LABEL + IMAGE + UNET if c in f.columns and f[c].notna().all()]
    if not f[REF].notna().all():   # agreement reference: fall back to Aman's disagreement
        f[REF] = -f["aman_inter_prediction_disagreement"]
    for c in feats + [REF] + list(AMAN_SCORES):
        f[c] = f[c].fillna(f[c].median())
        f[f"z_{c}"] = f.groupby("volume")[c].transform(lambda x: C.within_z(x.values))
    f["dataset"] = ds
    return f, feats


def rel_target(d):
    return d.true_dice - d.groupby("volume").true_dice.transform("mean")


def mean_rho(d, col):
    return np.nanmean([stats.spearmanr(g[col], g.true_dice)[0] for _, g in d.groupby("volume")])


# ----------------------------------------------------------------------------- methods
# Each method: fn(train_gt_df, test_df, feats) -> score for test rows (higher = better).
def m_quality(subset):
    def fn(tr, te, feats):
        fs = [f for f in C.PRIOR_SIGNS if f in subset and f in te]
        return C.quality_metric(te, "volume", fs)
    return fn


def m_feature(col, sign=+1):
    return lambda tr, te, feats: sign * te[f"z_{col}"].values


def m_best_single(tr, te, feats):
    best = max(feats, key=lambda c: abs(mean_rho(tr, f"z_{c}")))
    return np.sign(mean_rho(tr, f"z_{best}")) * te[f"z_{best}"].values


def m_calibrated(min_rho=0.3):
    """Equal-weight sum of features whose sign is consistent (and |rho| >= min_rho) on the training volumes."""
    def fn(tr, te, feats):
        keep = []
        for c in feats:
            r = [stats.spearmanr(g[f"z_{c}"], g.true_dice)[0] for _, g in tr.groupby("volume")]
            r = np.nan_to_num(r)
            if abs(np.mean(r)) >= min_rho and (np.all(np.sign(r) == np.sign(np.mean(r)))):
                keep.append((c, np.sign(np.mean(r))))
        if not keep:
            return np.zeros(len(te))
        return np.mean([s * te[f"z_{c}"].values for c, s in keep], axis=0)
    return fn


def m_ridge(alpha):
    def fn(tr, te, feats):
        X = [f"z_{c}" for c in feats]
        return Ridge(alpha=alpha).fit(tr[X], rel_target(tr)).predict(te[X])
    return fn


def m_xgb_rank(tr, te, feats):
    X = [f"z_{c}" for c in feats]
    tr = tr.sort_values("volume")
    # integer relevance per volume from true-Dice rank (0 = worst)
    rel = tr.groupby("volume").true_dice.rank(method="first").astype(int) - 1
    m = XGBRanker(objective="rank:pairwise", n_estimators=200, max_depth=2, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8, random_state=0, n_jobs=4)
    m.fit(tr[X], rel, group=tr.groupby("volume", sort=True).size().values)
    return m.predict(te[X])


def m_xgb_reg(tr, te, feats):
    X = [f"z_{c}" for c in feats]
    m = XGBRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                     random_state=0, n_jobs=4)
    return m.fit(tr[X], rel_target(tr)).predict(te[X])


def build_methods(feats):
    lab = [c for c in feats if c in LABEL]
    img = [c for c in feats if c in IMAGE]
    li = lab + img
    has_unet = "unet_est_dice" in feats
    M = {  # name: (fn, feature list, family, GT use)
        "Quality metric, all prior-signed features": (m_quality(LABEL + IMAGE), li, "unsupervised", "none"),
        "Quality metric, image-label features": (m_quality(IMAGE), li, "unsupervised", "none"),
        "Quality metric, label-shape features": (m_quality(LABEL), li, "unsupervised", "none"),
        "Best single feature (chosen on training volumes)": (m_best_single, li, "sign-calibrated", "training folds"),
        "Calibrated equal-weight sum (|rho|>=0.3)": (m_calibrated(0.3), li, "sign-calibrated", "training folds"),
        "Calibrated equal-weight sum (|rho|>=0.5)": (m_calibrated(0.5), li, "sign-calibrated", "training folds"),
    }
    for a in (1.0, 10.0, 100.0):
        M[f"Ridge (alpha={a:g}), label+image"] = (m_ridge(a), li, "supervised", "training folds")
    M["XGBoost ranker, label+image"] = (m_xgb_rank, li, "supervised", "training folds")
    M["XGBoost regressor, label+image"] = (m_xgb_reg, li, "supervised", "training folds")
    if has_unet:
        M["U-Net error model (estimated Dice)"] = (m_feature("unet_est_dice"), li, "supervised", "training folds")
        M["Calibrated equal-weight sum (|rho|>=0.3), + U-Net"] = (m_calibrated(0.3), li + UNET, "supervised", "training folds")
        for a in (10.0, 100.0):
            M[f"Ridge (alpha={a:g}), label+image+U-Net"] = (m_ridge(a), li + UNET, "supervised", "training folds")
        M["XGBoost ranker, label+image+U-Net"] = (m_xgb_rank, li + UNET, "supervised", "training folds")
    return M


# ----------------------------------------------------------------------------- evaluation
def slugify(name):
    import re
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:90]


def lovo(df_gt, method, feats, pool=None):
    """Leave-one-GT-volume-out scores. pool: extra training rows (other dataset's GT) if given."""
    fn = method
    out = pd.Series(np.nan, index=df_gt.index)
    for v in df_gt.volume.unique():
        te = df_gt[df_gt.volume == v]
        tr = df_gt[df_gt.volume != v]
        if pool is not None:
            tr = pd.concat([tr, pool])
        out[te.index] = fn(tr, te, feats)
    return out


def evaluate(df_gt, score):
    rows = []
    for v, g in df_gt.assign(s=score).groupby("volume"):
        rows.append({"volume": v, **C.rank_metrics(g.s.values, g.true_dice.values)})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["cryoet", "placenta"])
    p.add_argument("--out", default="out")
    p.add_argument("--select", default="", help="use this method (exact name) instead of the best-scoring one")
    a = p.parse_args()
    out = Path(a.out)
    ds = a.dataset
    t0 = time.time()
    df, feats = load(out, ds)
    gt = df[df.true_dice.notna()].copy()
    pool = None
    if (out / OTHER[ds] / "features.csv").exists():
        o, ofeats = load(out, OTHER[ds])
        pool = o[o.true_dice.notna()]
    M = build_methods(feats)
    per_vol, summary, oof = [], [], {}
    variants = [(n, m, None) for n, m in M.items()]
    if pool is not None:  # cross-dataset training: add the other dataset's GT volumes to every training fold
        variants += [(n + " [+ other dataset GT in training]", m, pool) for n, m in M.items() if m[2] != "unsupervised"
                     and all(f"z_{c}" in pool.columns for c in m[1])]
    for name, (fn, fs, fam, gtuse), pl in variants:
        s = lovo(gt, fn, fs, pl)
        oof[name] = s
        e = evaluate(gt, s)
        per_vol.append(e.assign(method=name))
        summary.append({"method": name, "family": fam, "gt_use": gtuse if pl is None else "training folds (+other dataset)",
                        **e[["spearman", "pearson", "kendall", "top1", "regret", "ndcg"]].mean().to_dict(),
                        "spearman_min": e.spearman.min()})
    # single features (prior sign) and the agreement reference, for the feature table
    feat_rows = []
    for c in feats + [REF]:
        e = evaluate(gt, gt[f"z_{c}"])
        feat_rows.append({"feature": c, "group": "label" if c in LABEL else "image" if c in IMAGE else
                          "unet" if c in UNET else "reference (agreement)", "prior_sign": C.PRIOR_SIGNS.get(c, 0),
                          **{f"rho_{v}": r for v, r in zip(e.volume, e.spearman)}, "mean_rho": e.spearman.mean(),
                          "sign_consistent": bool(np.all(np.sign(e.spearman) == np.sign(e.spearman.mean())))})
    for col, (mname, fam) in AMAN_SCORES.items():
        e = evaluate(gt, -gt[f"z_{col}"])
        summary.append({"method": mname, "family": fam, "gt_use": "none (precomputed, aman-ml-results)",
                        **e[["spearman", "pearson", "kendall", "top1", "regret", "ndcg"]].mean().to_dict(),
                        "spearman_min": e.spearman.min()})
        per_vol.append(e.assign(method=mname))
    e = evaluate(gt, gt[f"z_{REF}"])
    summary.append({"method": "REFERENCE: agreement (mean Dice to other candidates) - not selectable", "family": "reference",
                    "gt_use": "none", **e[["spearman", "pearson", "kendall", "top1", "regret", "ndcg"]].mean().to_dict(),
                    "spearman_min": e.spearman.min()})
    per_vol.append(e.assign(method="REFERENCE: agreement"))
    S = pd.DataFrame(summary).sort_values(["spearman", "regret"], ascending=[False, True])
    sel = S[S.family != "reference"].iloc[0]
    if a.select:                         # user-chosen method instead of the best-scoring one
        sel = S[S.method == a.select].iloc[0]
    best_unsup = S[S.family == "unsupervised"].iloc[0]
    print(S.round(3).to_string(index=False))
    print(f"\nSELECTED for {ds}: {sel.method} (mean Spearman {sel.spearman:.3f})")

    # ---- final scores for every volume with the selected method (train on all GT volumes)
    name = sel.method
    aman_sel = {v[0]: k for k, v in AMAN_SCORES.items()}.get(name)
    use_pool = name.endswith("[+ other dataset GT in training]")
    base_name = name.replace(" [+ other dataset GT in training]", "")
    if aman_sel:                         # precomputed, unsupervised: same score in and out of fold
        df["score_selected"] = -df[aman_sel]
        df.loc[gt.index, "score_selected_lovo"] = -df.loc[gt.index, aman_sel]
    else:
        fn, fs, fam, _ = M[base_name]
        tr = pd.concat([gt, pool]) if use_pool else gt
        df["score_selected"] = fn(tr, df, fs)
        df.loc[gt.index, "score_selected_lovo"] = oof[name]
    bfn, bfs, _, _ = M[best_unsup.method]
    df["score_best_unsupervised"] = bfn(gt, df, bfs)

    # ---- rankings of EVERY method for every volume (supervised ones refit on all GT volumes)
    rk_dir = out / ds / "rankings"
    rk_dir.mkdir(exist_ok=True)
    allscores = df[["volume", "label"]].copy()
    index_rows = []
    for name, (fn, fs, fam, gtuse), pl in variants:
        sc = fn(pd.concat([gt, pl]) if pl is not None else gt, df, fs)
        slug = slugify(name)
        allscores[slug] = sc
        r = df[["volume", "label"]].assign(score=sc).sort_values(["volume", "score"], ascending=[True, False])
        r[["label"]].rename(columns={"label": "file"}).to_csv(rk_dir / f"{slug}.csv", index=False)
        index_rows.append({"file": f"{slug}.csv", "method": name, "family": fam,
                           "lovo_mean_spearman": float(S.set_index("method").loc[name, "spearman"])})
    for col, (mname, fam) in AMAN_SCORES.items():
        slug = slugify(mname)
        allscores[slug] = -df[col]
        r = df[["volume", "label"]].assign(score=-df[col]).sort_values(["volume", "score"], ascending=[True, False])
        r[["label"]].rename(columns={"label": "file"}).to_csv(rk_dir / f"{slug}.csv", index=False)
        index_rows.append({"file": f"{slug}.csv", "method": mname, "family": fam,
                           "lovo_mean_spearman": float(S.set_index("method").loc[mname, "spearman"])})
    allscores["ref_agreement"] = df[REF]
    r = df[["volume", "label"]].assign(score=df[REF]).sort_values(["volume", "score"], ascending=[True, False])
    r[["label"]].rename(columns={"label": "file"}).to_csv(rk_dir / "reference_agreement.csv", index=False)
    index_rows.append({"file": "reference_agreement.csv", "method": "REFERENCE: agreement", "family": "reference",
                       "lovo_mean_spearman": float(S[S.family == "reference"].spearman.iloc[0])})
    allscores.to_csv(rk_dir / "all_method_scores.csv", index=False)
    pd.DataFrame(index_rows).sort_values("lovo_mean_spearman", ascending=False).to_csv(rk_dir / "INDEX.csv", index=False)

    # ---- outcome-level risk: estimated absolute Dice -> risk = 1 - Dhat
    risk_rows = []
    absfeats = [c for c in feats if c != "unet_est_dice"]
    cands = {}
    if "unet_est_dice" in df:
        cands["U-Net estimated Dice"] = lambda tr, te: te.unet_est_dice.values
    for alpha in (10.0, 100.0):
        def ridge_abs(tr, te, alpha=alpha, fs=absfeats + (["unet_est_dice"] if "unet_est_dice" in df else [])):
            mu, sd = tr[fs].mean(), tr[fs].std().replace(0, 1)
            return Ridge(alpha=alpha).fit((tr[fs] - mu) / sd, tr.true_dice).predict((te[fs] - mu) / sd)
        cands[f"Ridge absolute Dice (alpha={alpha:g})"] = ridge_abs
    abs_oof = {}
    for rn, rf in cands.items():
        s = pd.Series(np.nan, index=gt.index)
        for v in gt.volume.unique():
            s[gt.volume == v] = rf(gt[gt.volume != v], gt[gt.volume == v])
        abs_oof[rn] = s
        risk = 1 - s
        thr = gt.true_dice.median()
        bad = gt.true_dice < thr
        risk_rows.append({"estimator": rn, "spearman_risk_vs_error": stats.spearmanr(risk, 1 - gt.true_dice)[0],
                          "pearson_risk_vs_error": stats.pearsonr(risk, 1 - gt.true_dice)[0],
                          "mae_dice": float(np.mean(np.abs(s - gt.true_dice))),
                          "auroc_flag_below_median_dice": C.auroc(risk.values, bad.values),
                          "median_dice_threshold": float(thr), "n_candidates": len(gt)})
    RK = pd.DataFrame(risk_rows).sort_values("spearman_risk_vs_error", ascending=False)
    best_risk = RK.iloc[0].estimator
    tr_abs = gt
    df["dice_hat"] = np.clip(cands[best_risk](tr_abs, df), 0, 1)
    df.loc[gt.index, "dice_hat_lovo"] = abs_oof[best_risk]
    df["risk"] = 1 - df.dice_hat
    # ---- review queue: per volume, pick = top of selected method; risk of the pick + ambiguity
    q = []
    for v, g in df.groupby("volume"):
        g = g.sort_values("score_selected", ascending=False)
        z = C.within_z(g.score_selected.values)
        q.append({"volume": v, "selected_label": g.label.iloc[0], "pick_risk": float(g.risk.iloc[0]),
                  "pick_dice_hat": float(g.dice_hat.iloc[0]), "margin_top2_z": float(z[0] - z[1]) if len(z) > 1 else np.nan,
                  "has_gt": bool(g.true_dice.notna().any()),
                  "pick_true_dice": float(g.true_dice.iloc[0]) if g.true_dice.notna().any() else np.nan,
                  "best_true_dice": float(g.true_dice.max()) if g.true_dice.notna().any() else np.nan})
    Q = pd.DataFrame(q)
    # priority = risk of the pick (rank) + low margin between the top two (rank), equal weight
    Q["review_priority_score"] = Q.pick_risk.rank(pct=True) + (-Q.margin_top2_z).rank(pct=True)
    Q = Q.sort_values("review_priority_score", ascending=False)
    Q.insert(0, "review_priority", range(1, len(Q) + 1))
    # ---- write
    d = out / ds
    S.to_csv(d / "method_comparison.csv", index=False)
    pd.concat(per_vol).to_csv(d / "method_per_volume.csv", index=False)
    pd.DataFrame(feat_rows).sort_values("mean_rho", ascending=False).to_csv(d / "feature_correlations.csv", index=False)
    RK.to_csv(d / "risk_validation.csv", index=False)
    Q.to_csv(d / "review_queue.csv", index=False)
    keep = ["volume", "label", "score_selected", "score_selected_lovo", "score_best_unsupervised", "dice_hat",
            "dice_hat_lovo", "risk", "true_dice", REF] + feats
    df[keep].to_csv(d / "candidate_scores.csv", index=False)
    sub = df.sort_values(["volume", "score_selected"], ascending=[True, False])
    sub[["label"]].rename(columns={"label": "file"}).to_csv(d / f"submission_{ds}_rankings.csv", index=False)
    Q[["volume", "selected_label"]].rename(columns={"selected_label": "label"}).to_csv(d / "picks.csv", index=False)
    # all GT candidates too, for map validation with the final setting
    C.dump({"selected_method": sel.method, "selected_family": sel.family, "selected_metrics": sel.to_dict(),
            "best_unsupervised": best_unsup.to_dict(), "risk_estimator": best_risk, "gt_volumes": sorted(gt.volume.unique()),
            "n_volumes": int(df.volume.nunique()), "n_candidates": len(df), "features": feats,
            "methods_compared": len(S)}, d / "summary.json")
    C.dump(C.environment({"step": "eval3d", "dataset": ds, "wall_s": time.time() - t0}), d / "env_eval.json")
    print(RK.round(3).to_string(index=False))
    print(Q.head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
