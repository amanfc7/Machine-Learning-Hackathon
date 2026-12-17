#!/usr/bin/env python3
"""
Ground-truth-free quality assessment for the 3D datasets: candidate ranking,
error maps and an expert-review triage queue.

Adapted from the CRF-QA branch (Machine-Learning-Hackathon, src/crfqa): the
contrast-sensitive edge term in local-optimality form, the physics priors, the
edge-residual map, the ROI proposals, the triage risk score and the NDCG
metric. Two changes:

* Agreement is the mean Dice against the other candidates (this repo's
  baseline), not CRF-QA's cross-entropy against a weighted soft consensus.
* The appearance term comes in two variants. `app_cons` is CRF-QA's: the
  intensity models are fitted on voxels where the OTHER candidates agree, so it
  is not image-only. `app_self` fits them on the candidate itself, so the
  image-only score uses nothing but the image and the one candidate.

Every term is a quality (higher = better). Within each volume the terms are
standardised (median-centred, divided by their std over candidates) and
combined with FIXED equal weights. Nothing is fitted to ground truth.

Two steps keep the ground truth out of the method:
  score     reads images and candidates only (never sample_groundtruth/) and
            writes terms, one submission per method, error maps and triage.
  evaluate  reads the ground truth to validate what `score` wrote. Nothing it
            computes feeds back.

Usage:
  python src/gtfree_qa.py score    --root data/cryoet   --preset cryoet   --workers 8
  python src/gtfree_qa.py score    --root data/placenta --preset placenta --workers 3
(the GPU server has a 32 GB memory limit; a 512^3 placenta worker peaks at several GB)
  python src/gtfree_qa.py evaluate --root data/cryoet   --preset cryoet
Output: results/gtfree/<dataset>/
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from scipy import stats

# Settings per dataset, taken from the CRF-QA configs (chosen from physics and
# the execution plan there, not tuned on ground truth).
PRESETS = {
    "cryoet": dict(smooth=(0.5, 1.0, 1.0), axis_w=(0.5, 1.0, 1.0), moves="in_plane", physics="vesicles",
                   fragment_max=20, merged_min=16000, spher_min=200, spher_floor=0.55, roi=(64, 64, 64)),
    "placenta": dict(smooth=(1.0, 1.0, 1.0), axis_w=(1.0, 1.0, 1.0), moves="3d", physics="tissue",
                     small_component=64, roi=(64, 64, 64)),
}

# Fixed, pre-declared combinations (equal weights). None is chosen by ground truth.
METHODS = {
    "agreement": ["agreement"],
    "edge": ["edge"],
    "appearance": ["app_self"],
    "physics": ["physics"],
    "image_only": ["edge", "app_self", "physics"],               # image + one candidate only
    "image_only_crfqa": ["edge", "app_cons", "physics"],         # CRF-QA's "image-only" (uses consensus cores)
    "agreement+image": ["agreement", "edge", "app_self", "physics"],
}
TERMS = ["agreement", "edge", "app_self", "app_cons", "physics"]


# ----------------------------------------------------------------------------- data
def normalize(img):
    img = img.astype(np.float32)
    lo, hi = np.percentile(img[::4, ::4, ::4], (1, 99))
    img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    return ((img - img.mean()) / (img.std() + 1e-6)).astype(np.float32)


def list_volumes(root):
    return sorted({p.name.split("_pred_")[0] for p in (root / "segmentations").glob("*_pred_*.tif*")})


def load_candidates(root, vol):
    paths = sorted((root / "segmentations").glob(f"{vol}_pred_*.tif*"))
    return [p.name for p in paths], np.stack([tifffile.imread(p) > 0 for p in paths])


def dice(a, b):
    s = np.count_nonzero(a) + np.count_nonzero(b)
    return 2.0 * np.count_nonzero(a & b) / s if s else 1.0


def face_views(ndim, axis):
    lo, hi = [slice(None)] * ndim, [slice(None)] * ndim
    lo[axis], hi[axis] = slice(None, -1), slice(1, None)
    return tuple(lo), tuple(hi)


# ----------------------------------------------------------------------------- edge term
class Contrast:
    """Smoothed image and per-face Potts affinities exp(-g^2 / 2 sigma^2)."""

    def __init__(self, img, cfg):
        self.smoothed = ndi.gaussian_filter(img, cfg["smooth"]).astype(np.float32)
        self.gradient = ndi.gaussian_gradient_magnitude(img, cfg["smooth"]).astype(np.float32)
        # Median gradient is dominated by noise in these images: a robust noise scale.
        self.sigma = max(float(np.median(self.gradient[::2, ::4, ::4])), 1e-3)
        self.axis_w = cfg["axis_w"]
        self.aff = []
        for ax in range(3):
            lo, hi = face_views(3, ax)
            g = np.maximum(self.gradient[lo], self.gradient[hi]) / self.sigma
            self.aff.append(np.exp(-0.5 * g * g).astype(np.float32))

    def mean_cut_affinity(self, m):
        tot = cnt = 0.0
        for ax, w in enumerate(self.axis_w):
            lo, hi = face_views(3, ax)
            cut = m[lo] != m[hi]
            tot += w * float(np.sum(self.aff[ax], where=cut, dtype=np.float64))
            cnt += w * np.count_nonzero(cut)
        return tot / cnt if cnt else 1.0

    def residual_map(self, m):
        """Per-voxel Potts penalty of the label cuts at that voxel."""
        r = np.zeros(m.shape, np.float32)
        for ax, w in enumerate(self.axis_w):
            lo, hi = face_views(3, ax)
            c = (m[lo] != m[hi]).astype(np.float32) * self.aff[ax] * np.float32(w)
            r[lo] += c
            r[hi] += c
        return r


def move_structure(mode):
    if mode == "3d":
        return ndi.generate_binary_structure(3, 1)
    s = np.zeros((3, 3, 3), bool)
    s[1] = ndi.generate_binary_structure(2, 1)   # in-plane only (missing wedge in z)
    return s


def edge_quality(m, contrast, structure):
    """-(E(y) - min(E(erode y), E(dilate y))): positive when the boundary is a local optimum."""
    cur = contrast.mean_cut_affinity(m)
    ero = contrast.mean_cut_affinity(ndi.binary_erosion(m, structure))
    dil = contrast.mean_cut_affinity(ndi.binary_dilation(m, structure))
    return -(cur - min(ero, dil))


# ----------------------------------------------------------------------------- appearance term
def fit_gmm(values, k=2, iters=15):
    v = np.asarray(values, np.float64).ravel()
    if v.size > 200_000:
        v = v[:: int(np.ceil(v.size / 200_000))]
    if v.size < 32:
        v = np.array([-1.0, 1.0])
    mu = np.quantile(v, np.linspace(0.25, 0.75, k))
    var = np.full(k, max(v.var(), 0.05 ** 2))
    w = np.full(k, 1.0 / k)
    for _ in range(iters):
        lp = np.log(w + 1e-12) - 0.5 * np.log(2 * np.pi * var) - 0.5 * (v[:, None] - mu) ** 2 / var
        r = np.exp(lp - np.logaddexp.reduce(lp, axis=1)[:, None])
        n = r.sum(0) + 1e-12
        w, mu = n / n.sum(), (r * v[:, None]).sum(0) / n
        var = np.maximum((r * (v[:, None] - mu) ** 2).sum(0) / n, 0.05 ** 2)
    return w, mu, var


def gmm_nll(x, g):
    w, mu, var = g
    lp = [np.float32(np.log(w[i] + 1e-12) - 0.5 * np.log(2 * np.pi * var[i]))
          - np.float32(0.5 / var[i]) * (x - np.float32(mu[i])) ** 2 for i in range(len(w))]
    return -np.logaddexp.reduce(np.stack(lp), axis=0)


def llr_sum_on_mask(smoothed, fg_vals, bg_vals, m):
    """Sum over the candidate's foreground of log p(x|fg) - log p(x|bg).

    Rewards including voxels that look like foreground and penalises including
    ones that look like background, so it balances recall and precision. The
    normaliser is irrelevant: terms are standardised within each volume.
    """
    g_fg, g_bg = fit_gmm(fg_vals), fit_gmm(bg_vals)
    x = smoothed[m]
    return float(np.sum(gmm_nll(x, g_bg) - gmm_nll(x, g_fg), dtype=np.float64))


def app_self(smoothed, m):
    """Intensity models fitted on this candidate only: its foreground vs. its far background."""
    far_bg = ~ndi.binary_dilation(m, iterations=2)
    return llr_sum_on_mask(smoothed, smoothed[m], smoothed[::2, ::2, ::2][far_bg[::2, ::2, ::2]], m)


def app_cons(smoothed, preds, k):
    """CRF-QA's appearance term: models fitted on cores where >80% of the OTHER candidates agree."""
    p = np.delete(preds, k, axis=0).mean(0, dtype=np.float32)
    fg, bg = smoothed[p >= 0.8], smoothed[::2, ::2, ::2][p[::2, ::2, ::2] <= 0.2]
    if fg.size < 32:
        fg = smoothed[p >= 0.5]
    return llr_sum_on_mask(smoothed, fg, bg, preds[k])


# ----------------------------------------------------------------------------- physics priors
def physics_vesicles(m, cfg):
    """Noise fragments + merged blobs + non-spherical vesicles (CRF-QA). Returns a quality."""
    lab, n = ndi.label(m, ndi.generate_binary_structure(3, 1))
    if n == 0:
        return -3.0
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:].astype(np.float64)
    surf = np.zeros(n + 1)
    for ax in range(3):
        lo, hi = face_views(3, ax)
        a, b = lab[lo], lab[hi]
        ch = a != b
        surf += np.bincount(a[ch & (a > 0)], minlength=n + 1) + np.bincount(b[ch & (b > 0)], minlength=n + 1)
        for face in (0, -1):
            idx = [slice(None)] * 3
            idx[ax] = face
            bd = lab[tuple(idx)]
            surf += np.bincount(bd[bd > 0], minlength=n + 1)
    spher = np.minimum(np.pi ** (1 / 3) * (6 * sizes) ** (2 / 3) / np.maximum(surf[1:], 1), 1)
    tot = sizes.sum()
    frag = sizes[sizes < cfg["fragment_max"]].sum() / tot
    merged = sizes[sizes > cfg["merged_min"]].sum() / tot
    v = sizes >= cfg["spher_min"]
    deficit = (np.maximum(0, cfg["spher_floor"] - spher[v]) * sizes[v]).sum() / sizes[v].sum() if v.any() else 1.0
    return -float(frag + merged + deficit)


def physics_tissue(m, cfg):
    """Small islands + small enclosed cavities per megavoxel (CRF-QA). Returns a quality."""
    st, small, mvox = ndi.generate_binary_structure(3, 1), cfg["small_component"], m.size / 1e6
    lab, n = ndi.label(m, st)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:] if n else np.zeros(0, int)
    del lab
    holes, nh = ndi.label(~m, st)
    hsizes = np.bincount(holes.ravel(), minlength=nh + 1)[1:] if nh else np.zeros(0, int)
    border = np.unique(np.concatenate([holes[tuple(slice(None) if a != ax else f for a in range(3))].ravel()
                                       for ax in range(3) for f in (0, -1)]))
    del holes
    enclosed = np.ones(nh, bool)
    enclosed[border[border > 0] - 1] = False
    islands, cavities = int((sizes < small).sum()), int(((hsizes < small) & enclosed).sum())
    frag_mass = sizes[sizes < small].sum() / max(sizes.sum(), 1)
    return -float(np.log1p(islands / mvox) + np.log1p(cavities / mvox) + frag_mass)


# ----------------------------------------------------------------------------- ranking
def standardize(x):
    x = np.asarray(x, np.float64)
    sd = x.std()
    return (x - np.median(x)) / (sd if sd > 1e-12 else 1.0)


def method_scores(df_vol, terms):
    return np.mean([standardize(df_vol[t]) for t in terms], axis=0)


def unit(a, pct=99.5):
    s = float(np.percentile(a[::2, ::2, ::2], pct))
    return np.clip(a / max(s, 1e-6), 0, 1)


def propose_rois(heat, count, window, ds=4):
    """Top-k disjoint windows by mean heatmap value, via a 3D integral image (CRF-QA)."""
    pad = tuple((-n) % ds for n in heat.shape)
    c = np.pad(heat, tuple((0, p) for p in pad), mode="edge")
    c = c.reshape(c.shape[0] // ds, ds, c.shape[1] // ds, ds, c.shape[2] // ds, ds).mean((1, 3, 5), dtype=np.float64)
    wc = tuple(min(max(1, int(np.ceil(w / ds))), e) for w, e in zip(window, c.shape))
    I = np.pad(c, ((1, 0), (1, 0), (1, 0)))
    for ax in range(3):
        I = I.cumsum(ax)
    z, y, x = wc
    s = (I[z:, y:, x:] - I[:-z, y:, x:] - I[z:, :-y, x:] - I[z:, y:, :-x]
         + I[:-z, :-y, x:] + I[:-z, y:, :-x] + I[z:, :-y, :-x] - I[:-z, :-y, :-x]) / np.prod(wc)
    rois = []
    for _ in range(count):
        f = int(np.argmax(s))
        if not np.isfinite(s.flat[f]):
            break
        corner = np.unravel_index(f, s.shape)
        start = [int(v) * ds for v in corner]
        rois.append({"start": start, "end": [min(a + w, e) for a, w, e in zip(start, window, heat.shape)],
                     "mean_heat": float(s.flat[f])})
        lo = [max(0, v - w + 1) for v, w in zip(corner, wc)]
        hi = [v + w for v, w in zip(corner, wc)]
        s[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = -np.inf
    return rois


# ----------------------------------------------------------------------------- score step (no GT)
def score_volume(job):
    root, vol, cfg, map_method, out = job
    t0 = time.time()
    names, preds = load_candidates(root, vol)
    img_path = next((root / "image").glob(f"{vol}.tif"), None) or next((root / "image").glob(f"{vol}.tiff"), None)
    if img_path is None:
        raise FileNotFoundError(f"{vol}: no image in {root / 'image'}")
    img = normalize(tifffile.imread(img_path))
    if img.shape != preds.shape[1:]:
        raise ValueError(f"{vol}: image {img.shape} vs labels {preds.shape[1:]}")
    contrast = Contrast(img, cfg)
    del img
    structure = move_structure(cfg["moves"])
    phys = physics_vesicles if cfg["physics"] == "vesicles" else physics_tissue
    sizes = preds.reshape(len(preds), -1).sum(1)
    rows = []
    for k, (name, m) in enumerate(zip(names, preds)):
        others = [dice(m, preds[j]) for j in range(len(preds)) if j != k]
        rows.append({"volume": vol, "label": name, "fg_frac": sizes[k] / m.size,
                     "agreement": float(np.mean(others)),
                     "edge": edge_quality(m, contrast, structure),
                     "app_self": app_self(contrast.smoothed, m),
                     "app_cons": app_cons(contrast.smoothed, preds, k),
                     "physics": phys(m, cfg)})
    df = pd.DataFrame(rows)

    # Error maps for the candidate the chosen method would hand to the expert.
    sel = int(np.argmax(method_scores(df, METHODS[map_method])))
    m = preds[sel]
    edge_map = unit(contrast.residual_map(m))
    disagree = np.zeros(m.shape, np.float32)  # share of the other candidates that disagree (accumulated: low memory)
    for j in range(len(preds)):
        if j != sel:
            disagree += preds[j] != m
    disagree /= max(len(preds) - 1, 1)
    heat = 0.5 * edge_map + 0.5 * disagree
    rois = propose_rois(heat, 3, cfg["roi"])
    q = lambda a: np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)
    np.savez_compressed(out / "maps" / f"{vol}.npz", edge=q(edge_map), disagreement=q(disagree), heatmap=q(heat))
    info = {"volume": vol, "selected": names[sel], "rois": rois}
    print(f"  {vol}: {len(names)} candidates, {time.time() - t0:.0f}s", flush=True)
    return df, info


def triage(df, methods_terms):
    """Risk = Var_k E + Min_k E on dataset-wide robust z-scores (CRF-QA); E = -mean quality z."""
    z = df[methods_terms].astype(float)
    mad = 1.4826 * (z - z.median()).abs().median()
    z = (z - z.median()) / mad.where(mad > 1e-12, 1.0)
    energy = -z.mean(1)
    g = energy.groupby(df.volume)
    t = pd.DataFrame({"energy_variance": g.var(ddof=0), "minimum_energy": g.min()})
    t["risk"] = t.energy_variance / max(t.energy_variance.std(), 1e-12) + t.minimum_energy / max(t.minimum_energy.std(), 1e-12)
    return t.sort_values("risk", ascending=False)


def cmd_score(a):
    root, cfg, ds = Path(a.root), PRESETS[a.preset], Path(a.root).name
    out = Path(a.out) / ds
    (out / "maps").mkdir(parents=True, exist_ok=True)
    (out / "submissions").mkdir(exist_ok=True)
    vols = a.volumes or list_volumes(root)[: a.limit or None]
    print(f"{ds}: scoring {len(vols)} volumes with {a.workers} workers (ground truth not read)")
    jobs = [(root, v, cfg, a.map_method, out) for v in vols]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(score_volume, jobs))
    df = pd.concat([r[0] for r in res], ignore_index=True)
    info = {r[1]["volume"]: r[1] for r in res}
    for meth, terms in METHODS.items():
        df[f"score_{meth}"] = np.concatenate([method_scores(g, terms) for _, g in df.groupby("volume", sort=False)])
        sub = df.assign(s=df[f"score_{meth}"]).sort_values(["volume", "s"], ascending=[True, False], kind="stable")
        sub[["label"]].rename(columns={"label": "file"}).to_csv(out / "submissions" / f"submission_{ds}_rankings_{meth}.csv", index=False)
    df.to_csv(out / "terms.csv", index=False)
    t = triage(df, METHODS[a.map_method])
    t["selected_candidate"] = [info[v]["selected"] for v in t.index]
    def roi_text(r):
        (z0, y0, x0), (z1, y1, x1) = r["start"], r["end"]
        return f"z{z0}-{z1} y{y0}-{y1} x{x0}-{x1}"
    for i in range(3):
        t[f"roi_{i + 1}"] = [roi_text(info[v]["rois"][i]) if i < len(info[v]["rois"]) else "" for v in t.index]
    t.insert(0, "review_priority", range(1, len(t) + 1))
    t.to_csv(out / "triage_queue.csv")
    json.dump(info, open(out / "selection_and_rois.json", "w"), indent=1)
    print(f"wrote {out}/terms.csv, submissions/ ({len(METHODS)} methods), maps/, triage_queue.csv")


# ----------------------------------------------------------------------------- evaluate step (GT, validation only)
def ranking_metrics(score, true):
    score, true = np.asarray(score, float), np.asarray(true, float)
    order = np.argsort(-score, kind="stable")
    pick = order[0]
    rho = stats.spearmanr(score, true)[0] if np.ptp(score) > 1e-12 and np.ptp(true) > 1e-12 else np.nan
    tau = stats.kendalltau(score, true)[0] if np.ptp(score) > 1e-12 and np.ptp(true) > 1e-12 else np.nan
    disc = 1 / np.log2(np.arange(2, len(true) + 2))
    gain = true - true.min()
    ideal = np.sort(gain)[::-1] @ disc
    return {"spearman": rho, "kendall": tau, "top1": float(true[pick] >= true.max() - 1e-12),
            "regret": float(true.max() - true[pick]), "ndcg": float(gain[order] @ disc / ideal) if ideal > 0 else np.nan}


def auroc(score, label):
    if label.all() or not label.any():
        return np.nan
    r = stats.rankdata(score)
    n1 = label.sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(label) - n1)))


def cmd_evaluate(a):
    root, ds = Path(a.root), Path(a.root).name
    out = Path(a.out) / ds
    df = pd.read_csv(out / "terms.csv")
    info = json.load(open(out / "selection_and_rois.json"))
    tri = pd.read_csv(out / "triage_queue.csv", index_col="volume")
    rng = np.random.default_rng(0)
    rank_rows, loc_rows, df["true_dice"] = [], [], np.nan
    for gtp in sorted((root / "sample_groundtruth").glob("*_gt.tif*")):
        vol = gtp.name.split("_gt")[0]
        if vol not in info:
            continue
        gt = tifffile.imread(gtp) > 0
        names, preds = load_candidates(root, vol)
        true = {n: dice(p, gt) for n, p in zip(names, preds)}
        idx = df.volume == vol
        df.loc[idx, "true_dice"] = df.loc[idx, "label"].map(true)
        g = df[idx]
        for meth in METHODS:
            rank_rows.append({"volume": vol, "method": meth, **ranking_metrics(g[f"score_{meth}"], g.true_dice)})
        # Error localisation for the selected candidate. "band" = within 3 voxels of any
        # candidate's boundary (GT-free region); outside it nearly every voxel is easy background.
        sel = preds[names.index(info[vol]["selected"])]
        err = sel != gt
        bnd = np.zeros(gt.shape, bool)
        for p in preds:
            bnd |= p ^ ndi.binary_erosion(p)
        band = ndi.binary_dilation(bnd, iterations=3)
        maps = np.load(out / "maps" / f"{vol}.npz")
        cover = np.zeros(gt.shape, bool)
        for r in info[vol]["rois"]:
            cover[tuple(slice(s, e) for s, e in zip(r["start"], r["end"]))] = True
        for region, msk in (("all", np.ones(gt.shape, bool)), ("band", band)):
            ii = np.flatnonzero(msk.ravel())
            ii = rng.choice(ii, min(2_000_000, ii.size), replace=False)
            for name in ("edge", "disagreement", "heatmap"):
                loc_rows.append({"volume": vol, "region": region, "map": name,
                                 "auroc": auroc(maps[name].ravel()[ii].astype(float), err.ravel()[ii]),
                                 "error_rate": float(err.ravel()[ii].mean())})
        loc_rows.append({"volume": vol, "region": "rois", "map": "heatmap",
                         "roi_error_capture": float((err & cover).sum() / max(err.sum(), 1)),
                         "roi_volume_fraction": float(cover.mean())})
        print(f"  {vol}: evaluated", flush=True)
    rk, loc = pd.DataFrame(rank_rows), pd.DataFrame(loc_rows)
    rk.to_csv(out / "eval_ranking_per_volume.csv", index=False)
    loc.to_csv(out / "eval_localization.csv", index=False)
    df.to_csv(out / "eval_terms_with_dice.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\n== {ds}: ranking on {rk.volume.nunique()} GT volumes (validation only; nothing was fitted)")
    print(rk.groupby("method", sort=False)[["spearman", "kendall", "top1", "regret", "ndcg"]].mean().round(3))
    print("\n== Error localisation, selected candidate (AUROC of map vs. true error voxels)")
    print(loc[loc.region != "rois"].pivot_table(index="map", columns="region", values="auroc").round(3))
    r = loc[loc.region == "rois"]
    print(f"Top-3 ROIs: {r.roi_error_capture.mean():.1%} of error voxels in {r.roi_volume_fraction.mean():.1%} of the volume")
    best = df.groupby("volume").true_dice.max().dropna()
    print("\n== Triage: review position of GT volumes (of", len(tri), ")")
    print(pd.DataFrame({"review_priority": tri.loc[best.index, "review_priority"], "best_dice": best.round(3)}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["score", "evaluate"])
    p.add_argument("--root", required=True)
    p.add_argument("--preset", required=True, choices=PRESETS)
    p.add_argument("--out", default="results/gtfree")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="score only the first N volumes (debug)")
    p.add_argument("--volumes", nargs="*", help="score only these volumes (debug)")
    p.add_argument("--map-method", default="agreement+image", choices=METHODS,
                   help="method whose top candidate gets error maps and drives triage")
    a = p.parse_args()
    (cmd_score if a.cmd == "score" else cmd_evaluate)(a)


if __name__ == "__main__":
    main()
