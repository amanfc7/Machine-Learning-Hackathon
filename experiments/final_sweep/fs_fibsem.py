#!/usr/bin/env python3
"""
Final sweep, FIB-SEM (2D): identify the proofread label among the 4 slots of each image.

  features  per image (parallel): for every slot, label-only features, image-label features
            (per class and area-weighted over classes) and agreement features (kept as a
            separate group); GT-free risk maps for every slot, validated against the
            proofread label; sampled pixels for the pixel-level risk classifier; thumbnails
            for scene grouping. key.csv is read only to attach targets for validation.
  classify  XGBoost (only classifier considered), nested scene-grouped CV, repeated with 3
            shuffles, per feature set; compared with the top-1 pick of the unsupervised
            quality metric (fs_common.quality_metric). Image-level risk, pixel-level XGBoost
            risk map, review regions, figures data.

Usage (remote):
  python fs_fibsem.py features --root ~/hackathon/data/fibsem --workers 30
  python fs_fibsem.py classify --root ~/hackathon/data/fibsem --jobs 40
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from joblib import Parallel, delayed
from scipy import ndimage as ndi
from scipy import stats
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

import fs_common as C

SLOTS = ["A", "B", "C", "D"]
SMALL = 50                    # px: components / holes below this are speckle
CFG = dict(smooth=1.0, small=SMALL, shape_min=10 ** 12, shape_floor=0.0, roi=(128, 128), band_r=5)
CLASS_MORPH = ["fg_frac", "obj_per_mvox", "small_fg_share", "largest_obj_share", "surface_ratio",
               "roughness", "cavities_per_mvox", "shape_score"]
CLASS_IMAGE = ["edge_local_opt", "edge_cut_affinity", "boundary_grad", "edge_peak", "contrast_shell",
               "contrast_local", "fisher_global", "fg_homogeneity", "misfit_fg", "misfit_shell",
               "otsu_dice_band", "app_llr_mean"]
PIXEL_FEATS = ["map_edge", "map_appearance", "map_morphology", "map_combined", "grad", "intensity",
               "local_std", "dist_boundary", "class_id"]
PIXEL_AGREE = ["dissent"]
N_REPEATS = 3                # repeated nested CV (different fold shuffles)
EXAMPLE_EVERY = 14            # previews for every 14th image (12 images)


def read(root, rel):
    return np.squeeze(tifffile.imread(Path(root) / rel))


def class_boundary(lab):
    b = np.zeros(lab.shape, bool)
    for ax in (0, 1):
        lo, hi = C.face_views(2, ax)
        d = lab[lo] != lab[hi]
        b[lo] |= d
        b[hi] |= d
    return b


def macro_dice(a, b, classes):
    ds = [C.dice(a == c, b == c) for c in classes if c != 0 and ((a == c).any() or (b == c).any())]
    return float(np.mean(ds)) if ds else 1.0


# ----------------------------------------------------------------------------- per-slot features
def slot_features(ctx, lab, others, classes):
    f = {}
    st = ndi.generate_binary_structure(2, 1)
    mpx = lab.size / 1e6
    # ---- label-only, whole label
    f["boundary_density"] = float(class_boundary(lab).mean())
    rough = frag = holes = 0
    fg = max(int(np.count_nonzero(lab)), 1)
    for c in classes:
        if c == 0:
            continue
        mc = lab == c
        if not mc.any():
            continue
        rough += np.count_nonzero(mc ^ ndi.binary_closing(ndi.binary_opening(mc, st), st))
        cl, cn = ndi.label(mc, st)
        frag += int((np.bincount(cl.ravel())[1:] < SMALL).sum()) if cn else 0
        hl, hn = ndi.label(ndi.binary_fill_holes(mc) & ~mc, st)
        holes += int((np.bincount(hl.ravel())[1:] < SMALL).sum()) if hn else 0
    f.update({"roughness": rough / fg, "frag_mpx": frag / mpx, "holes_mpx": holes / mpx,
              "n_classes": int(sum((lab == c).any() for c in classes if c != 0))})
    # ---- per class: morphology + image support; area-weighted aggregate of image terms
    agg, wsum = {k: 0.0 for k in CLASS_IMAGE}, 0.0
    comps = {}
    for c in classes:
        mc = lab == c
        mf, comp = C.morphology_features(mc, SMALL, CFG["shape_min"], CFG["shape_floor"])
        comps[c] = comp
        for k in CLASS_MORPH:
            f[f"c{c}_{k}"] = mf.get(k, np.nan)
        imf = C.image_label_features(ctx, mc, st, band_r=CFG["band_r"]) if mc.any() else {}
        for k in CLASS_IMAGE:
            f[f"c{c}_{k}"] = imf.get(k, np.nan)
        if imf and c != 0:
            w = float(mc.mean())
            for k in CLASS_IMAGE:
                agg[k] += w * imf[k]
            wsum += w
    for k in CLASS_IMAGE:
        f[k] = agg[k] / wsum if wsum else np.nan
    f["small_fg_share"] = float(np.nansum([f[f"c{c}_small_fg_share"] * f[f"c{c}_fg_frac"] for c in classes if c != 0])
                                / max(np.nansum([f[f"c{c}_fg_frac"] for c in classes if c != 0]), 1e-9))
    # ---- agreement group (uses the other slots; separate group)
    f["agree_macro_dice"] = float(np.mean([macro_dice(lab, o, classes) for o in others]))
    rest = np.logical_and.reduce([o == others[0] for o in others[1:]])
    lone = rest & (lab != others[0])
    ll, ln = ndi.label(lone, st)
    sz = np.bincount(ll.ravel())[1:] if ln else np.zeros(0, int)
    f["agree_lone_frac"] = float(lone.mean())
    f["agree_lone_blob_share"] = float(sz[sz >= SMALL].sum() / max(sz.sum(), 1))
    f["agree_lone_blobs_mpx"] = float((sz >= SMALL).sum() / mpx)
    return f, comps


def slot_maps(ctx, lab, comps, classes):
    """GT-free risk maps of a multi-class label: per class (incl. background), max over classes."""
    out = None
    for c in classes:
        mc = lab == c
        if not mc.any() or mc.all():
            continue
        m = C.risk_maps(ctx, mc, comps.get(c), SMALL, CFG["shape_min"], CFG["shape_floor"])
        out = m if out is None else {k: np.maximum(out[k], m[k]) for k in m}
    if out is None:
        z = np.zeros(lab.shape, np.float32)
        out = {k: z for k in ("edge", "appearance", "morphology", "combined")}
    return out


def pixel_stack(ctx, lab, maps, others):
    """Per-pixel features for the pixel-level risk classifier (all GT-free)."""
    sm = ctx.smoothed
    mu = ndi.uniform_filter(sm, 7)
    st = {"map_edge": maps["edge"], "map_appearance": maps["appearance"], "map_morphology": maps["morphology"],
          "map_combined": maps["combined"], "grad": ctx.grad / ctx.noise, "intensity": sm,
          "local_std": np.sqrt(np.maximum(ndi.uniform_filter(sm * sm, 7) - mu * mu, 0)),
          "dist_boundary": np.minimum(ndi.distance_transform_edt(~class_boundary(lab)), 50).astype(np.float32),
          "class_id": lab.astype(np.float32),
          "dissent": np.mean([o != lab for o in others], axis=0).astype(np.float32)}
    return st


def features_job(job):
    root, row, key, classes, idx, out = job
    t0 = time.time()
    img = C.normalize(read(root, row["image"]))
    labs = [read(root, row[f"label_{s}"]).astype(np.int16) for s in SLOTS]
    ctx = C.ImageContext(img, CFG["smooth"])
    proof = [s for s in SLOTS if key[s] == "proofread"][0] if key is not None else None
    P = labs[SLOTS.index(proof)] if proof else None
    rows, mrows, rrows, pix = [], [], [], []
    rng = np.random.default_rng(idx)
    for k, s in enumerate(SLOTS):
        others = [labs[j] for j in range(4) if j != k]
        f, comps = slot_features(ctx, labs[k], others, classes)
        path = Path(row[f"label_{s}"])
        r = {"image_id": row["image_id"], "slot": s, "file": f"{path.parent.name}/{path.name}", "batch": path.parts[2]
             if len(path.parts) > 2 else "", **f}
        maps = slot_maps(ctx, labs[k], comps, classes)
        b = class_boundary(labs[k])
        rois = C.propose_rois(maps["combined"], 3, CFG["roi"])
        r["mean_risk"] = float(maps["combined"].mean())
        if P is not None:                                     # validation only
            r["is_proof"] = int(s == proof)
            r["source"] = key[s]
            r["dice_vs_proofread"] = macro_dice(labs[k], P, classes)
            err = labs[k] != P
            r["error_frac"] = float(err.mean())
            if s != proof and err.any():
                mv, rv = C.map_validation(maps, err, None, rois, seed=k,
                                          band=ndi.binary_dilation(b, iterations=3))
                mrows += [{"image_id": row["image_id"], "slot": s, **x} for x in mv]
                rrows.append({"image_id": row["image_id"], "slot": s, **rv})
            # sampled pixels: half within 3 px of a class boundary, half uniform
            st = pixel_stack(ctx, labs[k], maps, others)
            band = ndi.binary_dilation(b, iterations=3).ravel()
            ib = np.flatnonzero(band)
            ii = np.concatenate([rng.choice(ib, min(1500, ib.size), replace=False) if ib.size else np.zeros(0, int),
                                 rng.choice(err.size, 1500, replace=False)])
            pix.append(pd.DataFrame({**{n: st[n].ravel()[ii] for n in PIXEL_FEATS + PIXEL_AGREE},
                                     "err": err.ravel()[ii].astype(np.int8), "in_band": band[ii].astype(np.int8),
                                     "image_id": row["image_id"], "slot": s, "is_proof": int(s == proof)}))
        if idx % EXAMPLE_EVERY == 0:
            np.savez_compressed(out / "previews" / f"{row['image_id']}_{s}.npz", image=img[::2, ::2].astype(np.float16),
                                label=labs[k][::2, ::2], proof=P[::2, ::2] if P is not None else 0, rois=json.dumps(rois),
                                **{f"map_{n}": (mp[::2, ::2] * 255).astype(np.uint8) for n, mp in maps.items()})
        rows.append(r)
    H, W = img.shape[0] // 16 * 16, img.shape[1] // 16 * 16
    thumb = img[:H, :W].reshape(H // 16, 16, W // 16, 16).mean((1, 3)).astype(np.float32)
    print(f"  {row['image_id']} {time.time() - t0:.0f}s", flush=True)
    return rows, mrows, rrows, (pd.concat(pix) if pix else None), (row["image_id"], thumb)


def cmd_features(a):
    root, out = Path(a.root).expanduser(), Path(a.out) / "fibsem"
    (out / "previews").mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(root / "data.csv")
    if a.limit:
        data = data.iloc[: a.limit]
    key = pd.read_csv(root / "key.csv").set_index("image_id") if (root / "key.csv").exists() else None
    classes = sorted(set().union(*[np.unique(read(root, data.iloc[i][f"label_{s}"])).tolist()
                                   for i in range(len(data)) for s in SLOTS]))
    print(f"{len(data)} images, classes {classes}, {a.workers} workers", flush=True)
    t0 = time.time()
    jobs = [(root, r._asdict() if hasattr(r, "_asdict") else r, key.loc[r["image_id"]].to_dict() if key is not None else None,
             classes, i, out) for i, r in enumerate(data.to_dict("records"))]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(features_job, jobs, chunksize=1))
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(out / "features.csv", index=False)
    pd.DataFrame([r for x in res for r in x[1]]).to_csv(out / "map_validation_gtfree.csv", index=False)
    pd.DataFrame([r for x in res for r in x[2]]).to_csv(out / "roi_validation_gtfree.csv", index=False)
    pix = [x[3] for x in res if x[3] is not None]
    if pix:
        pd.concat(pix).to_parquet(out / "pixel_samples.parquet")
    np.savez_compressed(out / "thumbs.npz", **{i: t for i, t in (x[4] for x in res)})
    C.dump(C.environment({"step": "fibsem_features", "workers": a.workers, "classes": classes, "config": CFG,
                          "wall_s": time.time() - t0}), out / "env_features.json")
    print(f"done in {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- classification
GRID = [dict(max_depth=d, n_estimators=n, learning_rate=lr, min_child_weight=w)
        for d, n, lr, w in product([2, 3, 4], [200, 500], [0.05, 0.1], [1, 3])]   # 24 configurations


def xgb(**hp):
    return XGBClassifier(subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=3.0,
                         eval_metric="logloss", random_state=0, n_jobs=1, tree_method="hist", **hp)


def top1_acc(df, score):
    d = df.assign(s=score)
    pick = d.loc[d.groupby("image_id").s.idxmax()]
    return float(pick.is_proof.mean())


def proof_ranks(df, score):
    d = df.assign(s=score)
    d["rank"] = d.groupby("image_id").s.rank(ascending=False, method="first")
    return d[d.is_proof == 1].set_index("image_id")["rank"]


def add_rel(df, cols):
    out = {}
    for c in cols:
        g = df.groupby("image_id")[c]
        out[f"rel_{c}"] = (df[c] - g.transform("mean")) / g.transform("std").replace(0, 1).fillna(1)
    return pd.concat([df, pd.DataFrame(out, index=df.index)], axis=1)


def inner_score(df, X, y, groups, hp, seed):
    cv = StratifiedGroupKFold(4, shuffle=True, random_state=seed)
    p = np.zeros(len(df))
    for tr, te in cv.split(X, y, groups):
        p[te] = xgb(**hp).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return top1_acc(df, p)


def nested_cv(df, feats, groups, seed, jobs):
    """Outer 5-fold scene-grouped CV; hyperparameters chosen by inner 4-fold grouped CV (top-1)."""
    X, y = df[feats].values.astype(np.float32), df.is_proof.values
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    p, chosen = np.zeros(len(df)), []
    for tr, te in outer.split(X, y, groups):
        dtr = df.iloc[tr]
        sc = Parallel(n_jobs=jobs)(delayed(inner_score)(dtr, X[tr], y[tr], groups[tr], hp, seed) for hp in GRID)
        best = GRID[int(np.argmax(sc))]
        chosen.append(best)
        p[te] = xgb(**best).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p, chosen


def scene_groups(thumbs, ids, thr=0.8):
    X = np.stack([thumbs[i].ravel() for i in ids])
    X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)
    return dict(zip(ids, connected_components(X @ X.T / X.shape[1] > thr)[1]))


def bootstrap_ci(correct_by_image, groups_by_image, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    g = pd.Series(groups_by_image)
    ug = g.unique()
    vals = []
    for _ in range(n):
        pick = rng.choice(ug, ug.size, replace=True)
        idx = np.concatenate([g.index[g == u].values for u in pick])
        vals.append(correct_by_image.loc[idx].mean())
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def cmd_classify(a):
    root, out = Path(a.root).expanduser(), Path(a.out) / "fibsem"
    t0 = time.time()
    df = pd.read_csv(out / "features.csv")
    thumbs = np.load(out / "thumbs.npz")
    ids = sorted(df.image_id.unique())
    grp = scene_groups(thumbs, ids)
    df["scene"] = df.image_id.map(grp)
    groups = df.scene.values
    label_feats = ["boundary_density", "roughness", "frag_mpx", "holes_mpx", "n_classes", "small_fg_share"] + \
        [c for c in df.columns if c.startswith("c") and c.split("_", 1)[-1] in CLASS_MORPH]
    image_feats = CLASS_IMAGE + [c for c in df.columns if c.startswith("c") and c.split("_", 1)[-1] in CLASS_IMAGE]
    agree_feats = [c for c in df.columns if c.startswith("agree_")]
    base = label_feats + image_feats + agree_feats
    df = add_rel(df, base)
    rel = lambda fs: fs + [f"rel_{c}" for c in fs]
    FSETS = {"label_only": rel(label_feats), "image_label": rel(label_feats + image_feats),
             "label_agreement": rel(label_feats + agree_feats), "all": rel(label_feats + image_feats + agree_feats)}
    res, oof = [], {}
    for name, feats in FSETS.items():
        accs, ps, chosen_all = [], [], []
        for seed in range(N_REPEATS):
            p, chosen = nested_cv(df, feats, groups, seed, a.jobs)
            accs.append(top1_acc(df, p))
            ps.append(p)
            chosen_all += chosen
        pm = np.mean(ps, axis=0)            # average over repeats: one OOF probability per slot
        oof[name] = pm
        r = proof_ranks(df, pm)
        res.append({"method": f"XGBoost [{name}]", "features": len(feats), "top1_mean_over_repeats": float(np.mean(accs)),
                    "top1_sd_over_repeats": float(np.std(accs)), "top1_avg_prob": top1_acc(df, pm),
                    "mean_rank": float(r.mean()), "mrr": float((1 / r).mean()),
                    "chosen_hp_mode": json.dumps(pd.Series([json.dumps(c, sort_keys=True) for c in chosen_all]).mode()[0])})
        print(f"  {name}: top-1 {np.mean(accs):.3f} +- {np.std(accs):.3f} ({time.time() - t0:.0f}s)", flush=True)
    # ---- unsupervised quality metric (no training, no GT)
    df["quality_metric"] = C.quality_metric(df, "image_id")
    r = proof_ranks(df, df.quality_metric.values)
    res.append({"method": "Quality metric (unsupervised)", "features": len([f for f in C.PRIOR_SIGNS if f in df]),
                "top1_mean_over_repeats": top1_acc(df, df.quality_metric.values), "top1_sd_over_repeats": 0.0,
                "top1_avg_prob": top1_acc(df, df.quality_metric.values), "mean_rank": float(r.mean()), "mrr": float((1 / r).mean())})
    for f in C.PRIOR_SIGNS:     # single-feature reference rows
        if f in df:
            s = C.PRIOR_SIGNS[f] * df[f].fillna(df[f].median()).values
            res.append({"method": f"single feature: {f}", "features": 1, "top1_mean_over_repeats": top1_acc(df, s),
                        "top1_sd_over_repeats": 0.0, "top1_avg_prob": top1_acc(df, s), "mean_rank": float(proof_ranks(df, s).mean()),
                        "mrr": float((1 / proof_ranks(df, s)).mean())})
    R = pd.DataFrame(res)
    best_set = max(FSETS, key=lambda n: R.set_index("method").loc[f"XGBoost [{n}]", "top1_mean_over_repeats"])
    df["p_xgb"] = oof[best_set]
    for n in FSETS:
        df[f"p_xgb_{n}"] = oof[n]
    # ---- head-to-head: best XGBoost vs quality metric, per image
    pick = lambda s: df.assign(s=s).loc[lambda d: d.groupby("image_id").s.idxmax()].set_index("image_id")
    px, pq = pick(df.p_xgb.values), pick(df.quality_metric.values)
    cx, cq = px.is_proof.astype(float), pq.is_proof.astype(float).loc[px.index]
    gimg = px.scene
    b01, b10 = int(((cx == 0) & (cq == 1)).sum()), int(((cx == 1) & (cq == 0)).sum())
    h2h = {"best_feature_set": best_set, "images": len(px), "scene_groups": int(df.scene.nunique()),
           "xgb_top1": float(cx.mean()), "xgb_top1_ci95": bootstrap_ci(cx, gimg),
           "qm_top1": float(cq.mean()), "qm_top1_ci95": bootstrap_ci(cq, gimg),
           "both_correct": int(((cx == 1) & (cq == 1)).sum()), "xgb_only": b10, "qm_only": b01,
           "mcnemar_exact_p": float(stats.binomtest(min(b01, b10), b01 + b10, 0.5).pvalue) if b01 + b10 else 1.0,
           "chance": 0.25}
    # quality-score correlation with true macro Dice vs the proofread label (non-proofread slots + proofread=1)
    cors = []
    for name, col in (("xgb", "p_xgb"), ("quality_metric", "quality_metric")):
        rr = [C.rank_metrics(g[col].values, g.dice_vs_proofread.values) for _, g in df.groupby("image_id")]
        cors.append({"score": name, **{k: float(np.nanmean([x[k] for x in rr])) for k in ("spearman", "pearson", "kendall")}})
    # ---- image-level risk: 1 - normalised probability of the pick
    pn = df.p_xgb / df.groupby("image_id").p_xgb.transform("sum")
    df["p_norm"] = pn
    img = df.loc[df.groupby("image_id").p_norm.idxmax()].set_index("image_id")
    img["risk"] = 1 - img.p_norm
    img["pick_wrong"] = 1 - img.is_proof
    img["second_gap"] = img.p_norm - df.groupby("image_id").p_norm.apply(lambda s: np.sort(s.values)[-2])
    order = img.sort_values("risk", ascending=False)
    cov = [{"reviewed_share": k / len(order), "errors_caught_share": float(order.pick_wrong.iloc[:k].sum() / max(order.pick_wrong.sum(), 1)),
            "accuracy_after_review": float((order.pick_wrong.iloc[k:] == 0).sum() + k) / len(order)} for k in range(len(order) + 1)]
    risk = {"auroc_risk_vs_wrong_pick": C.auroc(img.risk.values, img.pick_wrong.values.astype(bool)),
            "wrong_picks": int(img.pick_wrong.sum()),
            "errors_caught_reviewing_top10pct": float(order.pick_wrong.iloc[:int(np.ceil(0.1 * len(order)))].sum() / max(order.pick_wrong.sum(), 1)),
            "errors_caught_reviewing_top25pct": float(order.pick_wrong.iloc[:int(np.ceil(0.25 * len(order)))].sum() / max(order.pick_wrong.sum(), 1))}
    # ---- pixel-level risk: XGBoost on sampled pixels vs GT-free combined map, scene-grouped CV
    pix = pd.read_parquet(out / "pixel_samples.parquet")
    pix["scene"] = pix.image_id.map(grp)
    prow = []
    for pname, pf in (("pixel XGBoost [GT-free maps + local image]", PIXEL_FEATS),
                      ("pixel XGBoost [+ slot dissent]", PIXEL_FEATS + PIXEL_AGREE)):
        pp = np.zeros(len(pix))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(pix, pix.err, pix.scene):
            m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                              tree_method="hist", n_jobs=a.jobs, random_state=0)
            pp[te] = m.fit(pix.iloc[tr][pf].values, pix.iloc[tr].err.values).predict_proba(pix.iloc[te][pf].values)[:, 1]
        pix[f"p_{len(pf)}"] = pp
        for sub, msk in (("model slots, all sampled", pix.is_proof == 0),
                         ("model slots, boundary band", (pix.is_proof == 0) & (pix.in_band == 1))):
            prow.append({"map": pname, "pixels": sub, "auroc": C.auroc(pp[msk], pix.err[msk].values.astype(bool)),
                         "ap": C.average_precision(pp[msk], pix.err[msk].values.astype(bool)), "prevalence": float(pix.err[msk].mean())})
    for mp in ("map_edge", "map_appearance", "map_morphology", "map_combined", "dissent"):
        for sub, msk in (("model slots, all sampled", pix.is_proof == 0),
                         ("model slots, boundary band", (pix.is_proof == 0) & (pix.in_band == 1))):
            prow.append({"map": f"GT-free {mp}" if mp != "dissent" else "slot dissent (agreement)", "pixels": sub,
                         "auroc": C.auroc(pix[mp][msk].values, pix.err[msk].values.astype(bool)),
                         "ap": C.average_precision(pix[mp][msk].values, pix.err[msk].values.astype(bool)),
                         "prevalence": float(pix.err[msk].mean())})
    pixel_final = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                                tree_method="hist", n_jobs=a.jobs, random_state=0).fit(pix[PIXEL_FEATS].values, pix.err.values)
    pixel_final.save_model(out / "pixel_risk_xgb.json")
    # ---- final slot classifier on all images (hyperparameters by grouped CV on all), importances
    X, y = df[FSETS[best_set]].values.astype(np.float32), df.is_proof.values
    sc = Parallel(n_jobs=a.jobs)(delayed(inner_score)(df, X, y, groups, hp, 0) for hp in GRID)
    hp = GRID[int(np.argmax(sc))]
    final = xgb(**hp).fit(X, y)
    final.save_model(out / "xgb_proofread_final.json")
    contrib = final.get_booster().predict(__import__("xgboost").DMatrix(X), pred_contribs=True)
    gain = final.get_booster().get_score(importance_type="gain")      # keys f0, f1, ... (trained on arrays)
    imp = pd.DataFrame({"feature": FSETS[best_set], "mean_abs_shap": np.abs(contrib[:, :-1]).mean(0),
                        "gain": [gain.get(f"f{i}", 0.0) for i in range(len(FSETS[best_set]))]}
                       ).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(out / "xgb_feature_importance.csv", index=False)
    # ---- review regions: pixel-risk map of the selected slot for the preview images
    data = pd.read_csv(root / "data.csv").set_index("image_id")
    regions = []
    for i, iid in enumerate(ids):
        if i % EXAMPLE_EVERY:
            continue
        s = img.loc[iid, "slot"]
        im = C.normalize(read(root, data.loc[iid, "image"]))
        labs = {t: read(root, data.loc[iid, f"label_{t}"]).astype(np.int16) for t in SLOTS}
        ctx = C.ImageContext(im, CFG["smooth"])
        classes = sorted(set(np.unique(labs[s]).tolist()))
        _, comps = slot_features(ctx, labs[s], [labs[t] for t in SLOTS if t != s], classes)
        maps = slot_maps(ctx, labs[s], comps, classes)
        st = pixel_stack(ctx, labs[s], maps, [labs[t] for t in SLOTS if t != s])
        pm = pixel_final.predict_proba(np.stack([st[n].ravel() for n in PIXEL_FEATS], 1))[:, 1].reshape(im.shape)
        rois = C.propose_rois(pm.astype(np.float32), 3, CFG["roi"])
        np.savez_compressed(out / "previews" / f"{iid}_selected.npz", image=im[::2, ::2].astype(np.float16),
                            label=labs[s][::2, ::2], proof=labs[df[(df.image_id == iid) & (df.is_proof == 1)].slot.iloc[0]][::2, ::2],
                            map_pixel_xgb=(pm[::2, ::2] * 255).astype(np.uint8), map_combined=(maps["combined"][::2, ::2] * 255).astype(np.uint8),
                            rois=json.dumps(rois), slot=s)
        regions.append({"image_id": iid, "selected_slot": s, "risk": float(img.loc[iid, "risk"]), "rois": json.dumps(rois)})
    # ---- write
    R.to_csv(out / "method_comparison.csv", index=False)
    df.to_csv(out / "slot_scores.csv", index=False)
    img.reset_index()[["image_id", "slot", "source", "p_norm", "risk", "second_gap", "pick_wrong", "scene"]].sort_values(
        "risk", ascending=False).to_csv(out / "review_queue.csv", index=False)
    pd.DataFrame(cov).to_csv(out / "risk_coverage.csv", index=False)
    pd.DataFrame(prow).to_csv(out / "pixel_risk_validation.csv", index=False)
    pd.DataFrame(cors).to_csv(out / "score_vs_true_dice.csv", index=False)
    pd.DataFrame(regions).to_csv(out / "review_regions_examples.csv", index=False)
    # rankings of every method (XGBoost: held-out OOF probabilities; quality metric / single features: GT-free)
    rk = out / "rankings"
    rk.mkdir(exist_ok=True)
    meth_cols = {f"xgb_{n}_oof": f"p_xgb_{n}" for n in FSETS}
    meth_cols["quality_metric_unsupervised"] = "quality_metric"
    for f in C.PRIOR_SIGNS:
        if f in df:
            df[f"single_{f}"] = C.PRIOR_SIGNS[f] * df[f].fillna(df[f].median())
            meth_cols[f"single_feature_{f}"] = f"single_{f}"
    df["ref_agreement_score"] = df["agree_macro_dice"]
    meth_cols["reference_agreement"] = "ref_agreement_score"
    for slug, col in meth_cols.items():
        df.sort_values(["image_id", col], ascending=[True, False])[["file"]].to_csv(rk / f"{slug}.csv", index=False)
    df[["image_id", "slot", "file", "is_proof"] + list(meth_cols.values())].rename(
        columns={v: k for k, v in meth_cols.items()}).to_csv(rk / "all_method_scores.csv", index=False)
    rank_sub = df.assign(s=df.p_xgb).sort_values(["image_id", "s"], ascending=[True, False])
    rank_sub[["file"]].to_csv(out / "submission_fibsem_rankings_xgb_oof.csv", index=False)
    C.dump({"final_features": FSETS[best_set], "base_features": base}, out / "final_model_features.json")
    C.dump({"head_to_head": h2h, "image_risk": risk, "final_hyperparameters": hp, "grid_size": len(GRID),
            "feature_sets": {k: len(v) for k, v in FSETS.items()}, "score_vs_true_dice": cors}, out / "summary.json")
    C.dump(C.environment({"step": "fibsem_classify", "jobs": a.jobs, "wall_s": time.time() - t0,
                          "cv": "outer StratifiedGroupKFold(5) by scene x 3 shuffles; inner StratifiedGroupKFold(4) grid search"}),
           out / "env_classify.json")
    print(json.dumps(h2h, indent=1), json.dumps(risk, indent=1), sep="\n")
    print(R.head(8).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def cmd_apply(a):
    """Rank a new image set (no key.csv) with the final model: run `features` on it first."""
    out = Path(a.out) / "fibsem"
    df = pd.read_csv(out / "features.csv")
    meta = json.load(open(Path(a.model_dir) / "final_model_features.json"))
    df = add_rel(df, meta["base_features"])
    m = XGBClassifier()
    m.load_model(Path(a.model_dir) / "xgb_proofread_final.json")
    df["p_proofread"] = m.predict_proba(df[meta["final_features"]].values.astype(np.float32))[:, 1]
    df = df.sort_values(["image_id", "p_proofread"], ascending=[True, False])
    df[["file"]].to_csv(out / "submission_fibsem_rankings_applied.csv", index=False)
    df[["image_id", "slot", "file", "p_proofread"]].to_csv(out / "scores_applied.csv", index=False)
    print(f"ranked {df.image_id.nunique()} images -> {out / 'submission_fibsem_rankings_applied.csv'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["features", "classify", "apply"])
    p.add_argument("--model-dir", default="out/fibsem", help="apply: folder with xgb_proofread_final.json")
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="out")
    p.add_argument("--workers", type=int, default=30)
    p.add_argument("--jobs", type=int, default=40)
    p.add_argument("--limit", type=int, default=0, help="features: first N images only (debug)")
    a = p.parse_args()
    {"features": cmd_features, "classify": cmd_classify, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
