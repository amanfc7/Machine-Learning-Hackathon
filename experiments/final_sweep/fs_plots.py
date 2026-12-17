#!/usr/bin/env python3
"""
Figures for the final report (static PNGs). Reads out/<dataset>/..., writes out/figures/.

Colour roles (validated reference palette): method family is categorical, slots 1-3 only
(unsupervised = blue, sign-calibrated = orange, supervised = aqua), reference = grey.
Risk maps: single-hue sequential ramp. Correlations: diverging ramp with neutral midpoint.

Usage:  python fs_plots.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402
import pandas as pd                                 # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle     # noqa: E402

OUT = Path("out")
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
FAM = {"unsupervised": "#257de0", "sign-calibrated": "#f47230", "supervised": "#00b894", "reference": "#9c9c9c"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
RISK = LinearSegmentedColormap.from_list("risk", ["#fff5ee", "#f9b48a", "#e7591c", "#8c2a04"])
DIV = LinearSegmentedColormap.from_list("div", ["#c2410c", "#f2f2f2", "#1d5fb4"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "white"})


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("wrote", FIG / name)


def family_of(method, fam):
    return "reference" if method.startswith("REFERENCE") else fam


# ----------------------------------------------------------------------------- 3D
def plot_methods_3d(ds):
    S = pd.read_csv(OUT / ds / "method_comparison.csv")
    pv = pd.read_csv(OUT / ds / "method_per_volume.csv")
    S = S.head(18) if len(S) > 18 else S
    if not S.family.eq("reference").any():
        S = pd.concat([S, pd.read_csv(OUT / ds / "method_comparison.csv").query("family == 'reference'")])
    S = S.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.36 * len(S) + 1.2))
    y = np.arange(len(S))
    cols = [FAM[family_of(m, f)] for m, f in zip(S.method, S.family)]
    ax.barh(y, S.spearman, color=cols, height=0.62)
    for i, m in enumerate(S.method):
        key = "REFERENCE: agreement" if m.startswith("REFERENCE") else m
        v = pv[pv.method == key].spearman
        ax.scatter(v, np.full(len(v), i), s=12, color=TEXT, zorder=3, linewidths=0)
        ax.text(max(S.spearman.max(), v.max() if len(v) else 0) + 0.03, i, f"{S.spearman.iloc[i]:.2f}", va="center",
                fontsize=8, color=TEXT)
    ax.set_yticks(y, [m if len(m) < 70 else m[:67] + "..." for m in S.method], fontsize=8)
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel("Spearman correlation with true Dice inside each held-out GT volume (bar = mean, dots = volumes)")
    ax.set_title(f"{ds}: ranking methods, leave-one-GT-volume-out", loc="left", color=TEXT)
    ax.legend(handles=[Patch(color=c, label=k) for k, c in FAM.items()], loc="lower right", fontsize=8, frameon=False)
    ax.set_xlim(min(-0.2, pv.spearman.min() - 0.05), 1.12)
    save(fig, f"{ds}_method_comparison.png")


def plot_scatter_3d(ds):
    c = pd.read_csv(OUT / ds / "candidate_scores.csv")
    g = c[c.true_dice.notna()]
    summ = json.load(open(OUT / ds / "summary.json"))
    vols = sorted(g.volume.unique())
    fig, axes = plt.subplots(1, len(vols), figsize=(3.1 * len(vols), 3.2), squeeze=False)
    for ax, v in zip(axes[0], vols):
        d = g[g.volume == v]
        ax.scatter(d.score_selected_lovo, d.true_dice, s=40, color=FAM["supervised"] if summ["selected_family"] == "supervised"
                   else FAM[summ["selected_family"]], edgecolor="white", linewidth=1.5, zorder=3)
        top = d.loc[d.score_selected_lovo.idxmax()]
        ax.scatter([top.score_selected_lovo], [top.true_dice], s=110, facecolor="none", edgecolor=TEXT, lw=1.2, zorder=4)
        from scipy.stats import spearmanr
        ax.set_title(f"{v}  rho={spearmanr(d.score_selected_lovo, d.true_dice)[0]:.2f}", fontsize=9, loc="left")
        ax.set_xlabel("held-out quality score")
    axes[0][0].set_ylabel("true Dice")
    fig.suptitle(f"{ds}: selected method ({summ['selected_method']}) vs true Dice; circled = top-1 pick",
                 x=0.01, ha="left", fontsize=10)
    save(fig, f"{ds}_score_vs_true_dice.png")


def plot_features_3d(ds):
    F = pd.read_csv(OUT / ds / "feature_correlations.csv")
    cols = [c for c in F.columns if c.startswith("rho_")]
    F = F.sort_values("mean_rho")
    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 4, 0.26 * len(F) + 1.3))
    im = ax.imshow(F[cols].values, cmap=DIV, vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(range(len(F)), [f"{f}  [{g}]" for f, g in zip(F.feature, F.group)], fontsize=8)
    ax.set_xticks(range(len(cols)), [c[4:] for c in cols], rotation=45, ha="right", fontsize=8)
    for i in range(len(F)):
        for j, c in enumerate(cols):
            ax.text(j, i, f"{F[c].iloc[i]:.2f}", ha="center", va="center", fontsize=6.5, color=TEXT)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="Spearman with true Dice (within volume)")
    ax.set_title(f"{ds}: each GT-free feature vs true Dice, per GT volume", loc="left")
    save(fig, f"{ds}_feature_correlations.png")


def plot_risk_3d(ds):
    c = pd.read_csv(OUT / ds / "candidate_scores.csv")
    g = c[c.true_dice.notna()]
    rk = pd.read_csv(OUT / ds / "risk_validation.csv").iloc[0]
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.scatter(1 - g.dice_hat_lovo, 1 - g.true_dice, s=30, color=FAM["supervised"], edgecolor="white", lw=1)
    lim = [0, max((1 - g.true_dice).max(), (1 - g.dice_hat_lovo).max()) * 1.05]
    ax.plot(lim, lim, color=TEXT2, lw=1, ls="--")
    ax.set_xlabel("predicted risk = 1 - estimated Dice (held out)")
    ax.set_ylabel("true error = 1 - true Dice")
    ax.set_title(f"{ds}: outcome risk ({rk.estimator})\nSpearman {rk.spearman_risk_vs_error:.2f}, "
                 f"AUROC(flag below-median) {rk.auroc_flag_below_median_dice:.2f}", loc="left", fontsize=9)
    save(fig, f"{ds}_risk_calibration.png")


def plot_maps_validation(ds):
    rows = []
    for f, src in ((OUT / ds / "map_validation_gtfree.csv", "GT-free"), (OUT / ds / "unet" / "map_validation_unet.csv", "U-Net")):
        if f.exists():
            rows.append(pd.read_csv(f))
    if not rows:
        return
    M = pd.concat(rows)
    order = [m for m in ["edge", "appearance", "morphology", "combined", "unet"] if m in M["map"].unique()]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, metric in zip(axes, ["auroc", "ap"]):
        b = M[M.region == "band"]
        data = [b[b["map"] == m][metric].dropna().values for m in order]
        bp = ax.boxplot(data, labels=order, patch_artist=True, widths=0.55, medianprops=dict(color=TEXT))
        for patch, m in zip(bp["boxes"], order):
            patch.set_facecolor(FAM["supervised"] if m == "unet" else FAM["unsupervised"])
            patch.set_edgecolor("white")
        if metric == "ap":
            ax.scatter(range(1, len(order) + 1), [b[b["map"] == m].error_prevalence.mean() for m in order], marker="_",
                       s=300, color=TEXT, label="chance (error prevalence)")
            ax.legend(fontsize=8, frameon=False)
        ax.set_ylabel(metric.upper() + " within 3 voxels of the label boundary")
    fig.suptitle(f"{ds}: risk maps vs true error voxels, every candidate of every GT volume (blue GT-free, aqua U-Net)",
                 x=0.01, ha="left", fontsize=10)
    save(fig, f"{ds}_riskmap_validation.png")


def overlay(ax, img, lab=None, gt=None, heat=None, rois=(), title="", ds2=1):
    ax.imshow(img, cmap="gray")
    if heat is not None:
        h = np.ma.masked_less(heat.astype(float) / 255, 0.08)
        ax.imshow(h, cmap=RISK, vmin=0, vmax=1, alpha=0.75)
    if lab is not None:
        ax.contour(lab.astype(float), levels=[0.5], colors=["#257de0"], linewidths=0.6)
    if gt is not None:
        ax.contour(gt.astype(float), levels=[0.5], colors=["#00b894"], linewidths=0.6, linestyles="--")
    for r in rois:
        (y0, x0), (y1, x1) = r["start"][-2:], r["end"][-2:]
        ax.add_patch(Rectangle((x0 / ds2, y0 / ds2), (x1 - x0) / ds2, (y1 - y0) / ds2, fill=False, ec="#f2a600", lw=1.3))
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)


def plot_examples_3d(ds):
    c = pd.read_csv(OUT / ds / "candidate_scores.csv")
    g = c[c.true_dice.notna()]
    for v, d in g.groupby("volume"):
        pick = d.loc[d.score_selected_lovo.idxmax()]
        worst = d.loc[d.true_dice.idxmin()]
        fig, axes = plt.subplots(2, 4, figsize=(14, 7.4))
        for row, (who, r) in enumerate((("selected", pick), ("worst", worst))):
            stem = Path(r.label).stem
            p = np.load(OUT / ds / "previews" / f"{stem}.npz")
            u = OUT / ds / "unet" / "previews" / f"{stem}.npz"
            rois = json.loads(str(p["rois"]))
            rois = [x for x in rois if x["start"][0] <= int(p["z"]) < x["end"][0]]
            err = p["label"] != p["gt"]
            overlay(axes[row, 0], p["image"].astype(float), p["label"], p["gt"],
                    title=f"{who}: {r.label}  true Dice {r.true_dice:.3f}\nblue = label, green dashed = GT, z={int(p['z'])}")
            overlay(axes[row, 1], p["image"].astype(float), heat=(err * 255).astype(np.uint8), title="true error (label != GT)")
            overlay(axes[row, 2], p["image"].astype(float), p["label"], heat=p["map_combined"], rois=rois,
                    title="GT-free combined risk map + top ROIs")
            if u.exists():
                pu = np.load(u)
                overlay(axes[row, 3], p["image"].astype(float), p["label"], heat=pu["map_unet"], title="U-Net error probability")
            else:
                overlay(axes[row, 3], p["image"].astype(float), p["label"], heat=p["map_edge"], title="edge risk map")
        save(fig, f"{ds}_example_{v}.png")


def plot_queue_3d(ds):
    Q = pd.read_csv(OUT / ds / "review_queue.csv")
    fig, ax = plt.subplots(figsize=(10, 3.2))
    x = np.arange(len(Q))
    ax.bar(x, Q.pick_risk, color=[FAM["supervised"] if h else "#9cc7f2" for h in Q.has_gt], width=0.7)
    ax.set_xticks(x, Q.volume, rotation=90, fontsize=7)
    ax.set_ylabel("risk of the selected label\n(1 - estimated Dice)")
    ax.set_title(f"{ds}: expert review queue (left = review first; order = risk + low top-2 margin)", loc="left")
    ax.legend(handles=[Patch(color=FAM["supervised"], label="GT volume"), Patch(color="#9cc7f2", label="no GT")],
              frameon=False, fontsize=8)
    save(fig, f"{ds}_review_queue.png")


def plot_picks_3d(ds):
    Q = pd.read_csv(OUT / ds / "review_queue.csv").head(3)
    d = OUT / ds / "previews_picks"
    if not d.exists():
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), squeeze=False)
    for ax, r in zip(axes[0], Q.itertuples()):
        f = d / f"{Path(r.selected_label).stem}.npz"
        if not f.exists():
            continue
        p = np.load(f)
        rois = [x for x in json.loads(str(p["rois"])) if x["start"][0] <= int(p["z"]) < x["end"][0]]
        overlay(ax, p["image"].astype(float), p["label"], heat=p["map_combined"], rois=rois,
                title=f"priority {r.review_priority}: {r.selected_label}\nrisk {r.pick_risk:.2f}, z={int(p['z'])}")
    fig.suptitle(f"{ds}: top of the review queue, GT-free risk map with top review ROIs (yellow)", x=0.01, ha="left")
    save(fig, f"{ds}_review_top3.png")


# ----------------------------------------------------------------------------- FIB-SEM
def plot_fibsem():
    d = OUT / "fibsem"
    if not (d / "summary.json").exists():
        return
    s = json.load(open(d / "summary.json"))
    R = pd.read_csv(d / "method_comparison.csv")
    h = s["head_to_head"]
    # 1. XGBoost per feature set vs quality metric
    X = R[R.method.str.startswith("XGBoost")]
    Q = R[R.method.str.startswith("Quality")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    names = list(X.method) + list(Q.method)
    vals = list(X.top1_mean_over_repeats) + list(Q.top1_mean_over_repeats)
    sds = list(X.top1_sd_over_repeats) + [0]
    ax.barh(range(len(names)), vals, xerr=sds, color=[FAM["supervised"]] * len(X) + [FAM["unsupervised"]], height=0.6,
            error_kw=dict(ecolor=TEXT, lw=1))
    ax.axvline(0.25, color=TEXT2, ls="--", lw=1)
    ax.text(0.255, len(names) - 0.6, "chance 25%", fontsize=8, color=TEXT2)
    for i, v in enumerate(vals):
        ax.text(v + 0.02, i, f"{v:.1%}", va="center", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("proofread label ranked first (held out, scene-grouped CV; error bar = SD over 3 CV repeats)")
    ax.set_title("FIB-SEM: XGBoost (by feature set) vs. top-1 of the unsupervised quality metric", loc="left", fontsize=10)
    save(fig, "fibsem_xgb_vs_quality_metric.png")
    # 2. rank of the proofread label
    sc = pd.read_csv(d / "slot_scores.csv")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    w = 0.38
    for k, (col, name, colr) in enumerate((("p_xgb", f"XGBoost [{h['best_feature_set']}]", FAM["supervised"]),
                                            ("quality_metric", "Quality metric", FAM["unsupervised"]))):
        r = sc.assign(s=sc[col]).groupby("image_id").s.rank(ascending=False, method="first")[sc.is_proof == 1]
        cnt = r.value_counts().reindex([1, 2, 3, 4], fill_value=0) / r.size
        ax.bar(np.arange(1, 5) + (k - 0.5) * w, cnt.values, width=w - 0.03, color=colr, label=name)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("rank given to the proofread label")
    ax.set_ylabel("share of images")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fibsem_proofread_rank_distribution.png")
    # 3. feature importance
    imp = pd.read_csv(d / "xgb_feature_importance.csv").head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.barh(range(len(imp)), imp.mean_abs_shap, color=FAM["supervised"], height=0.6)
    ax.set_yticks(range(len(imp)), imp.feature, fontsize=8)
    ax.set_xlabel("mean |SHAP| (log-odds), final model")
    ax.set_title("FIB-SEM: top-20 XGBoost features", loc="left")
    save(fig, "fibsem_feature_importance.png")
    # 4. risk-coverage
    cov = pd.read_csv(d / "risk_coverage.csv")
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    ax.plot(cov.reviewed_share, cov.errors_caught_share, color=FAM["supervised"], lw=2, label="review by risk")
    ax.plot([0, 1], [0, 1], color=TEXT2, ls="--", lw=1, label="random order")
    ax.set_xlabel("share of images reviewed (highest risk first)")
    ax.set_ylabel("share of wrong top-1 picks caught")
    ax.set_title(f"FIB-SEM image-level risk: AUROC {s['image_risk']['auroc_risk_vs_wrong_pick']:.2f}", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fibsem_risk_coverage.png")
    # 5. pixel risk maps
    P = pd.read_csv(d / "pixel_risk_validation.csv")
    P = P[P.pixels == "model slots, boundary band"].sort_values("auroc")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    cols = [FAM["supervised"] if m.startswith("pixel") else FAM["reference"] if "agreement" in m else FAM["unsupervised"] for m in P["map"]]
    ax.barh(range(len(P)), P.auroc, color=cols, height=0.6)
    for i, v in enumerate(P.auroc):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_yticks(range(len(P)), P["map"], fontsize=8)
    ax.set_xlim(0.4, 1.0)
    ax.axvline(0.5, color=TEXT2, ls="--", lw=1)
    ax.set_xlabel("pixel AUROC vs. true error (label != proofread), pixels within 3 px of a class boundary")
    ax.set_title("FIB-SEM: risk maps of the model labels", loc="left", fontsize=10)
    save(fig, "fibsem_riskmap_validation.png")
    # 6. examples
    files = sorted((d / "previews").glob("*_selected.npz"))[:6]
    if files:
        fig, axes = plt.subplots(len(files), 4, figsize=(15, 3.3 * len(files)), squeeze=False)
        for row, f in zip(axes, files):
            p = np.load(f)
            iid = f.name.split("_selected")[0]
            rois = json.loads(str(p["rois"]))
            err = (p["label"] != p["proof"])
            row[0].imshow(p["image"].astype(float), cmap="gray"); row[0].set_title(f"{iid} SEM image", fontsize=8, loc="left")
            row[1].imshow(p["label"], cmap="tab10", interpolation="nearest", vmin=0, vmax=9)
            row[1].set_title(f"selected slot {p['slot']} (XGBoost top-1)", fontsize=8, loc="left")
            overlay(row[2], p["image"].astype(float), heat=(err * 255).astype(np.uint8),
                    title=f"true error vs proofread ({err.mean():.1%} of pixels)")
            overlay(row[3], p["image"].astype(float), heat=p["map_pixel_xgb"], rois=rois, ds2=2,
                    title="pixel XGBoost risk map + top-3 review ROIs")
            for ax in row:
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        save(fig, "fibsem_examples.png")


def main():
    for ds in ("cryoet", "placenta"):
        if (OUT / ds / "method_comparison.csv").exists():
            for fn in (plot_methods_3d, plot_scatter_3d, plot_features_3d, plot_risk_3d, plot_maps_validation,
                       plot_examples_3d, plot_queue_3d, plot_picks_3d):
                try:
                    fn(ds)
                except Exception as e:      # one failing figure must not stop the rest
                    print(f"FAILED {fn.__name__}({ds}): {e!r}")
    try:
        plot_fibsem()
    except Exception as e:
        print(f"FAILED plot_fibsem: {e!r}")


if __name__ == "__main__":
    main()
