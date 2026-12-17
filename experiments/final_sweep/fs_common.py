"""
Shared code for the final experiment sweep (experiments/final_sweep).

Everything here works on 2D and 3D arrays alike (FIB-SEM images and the
CryoET / placenta volumes), so all three problems use the same feature and
risk-map definitions. Nothing in this module reads ground truth; GT is only
passed in by the evaluation functions (`map_validation`, `rank_metrics`).
"""
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
from scipy import ndimage as ndi
from scipy import stats


# ----------------------------------------------------------------------------- environment
def environment(extra=None):
    """Describe the machine and software the experiment ran on (written into every result)."""
    def read(p):
        try:
            return open(p).read().strip()
        except OSError:
            return None
    env = {"host": platform.node(), "platform": platform.platform(), "python": sys.version.split()[0],
           "cpus_available": len(os.sched_getaffinity(0)), "cgroup_memory_limit_gb":
           (int(read("/sys/fs/cgroup/memory.max")) / 2 ** 30 if (read("/sys/fs/cgroup/memory.max") or "max").isdigit() else None),
           "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    try:
        env["cpu_model"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    try:
        env["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        env["gpu"] = None
    vers = {}
    for mod in ("numpy", "scipy", "pandas", "sklearn", "skimage", "xgboost", "torch", "tifffile", "matplotlib"):
        try:
            vers[mod] = __import__(mod).__version__
        except Exception:
            pass
    env["packages"] = vers
    if extra:
        env.update(extra)
    return env


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# ----------------------------------------------------------------------------- basics
def normalize(img):
    """Robust 1-99 percentile clip, then zero mean / unit std."""
    img = np.squeeze(img).astype(np.float32)
    sub = img[tuple(slice(None, None, 4) for _ in img.shape)]
    lo, hi = np.percentile(sub, (1, 99))
    img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    return ((img - img.mean()) / (img.std() + 1e-6)).astype(np.float32)


def dice(a, b):
    s = np.count_nonzero(a) + np.count_nonzero(b)
    return 2.0 * np.count_nonzero(a & b) / s if s else 1.0


def face_views(ndim, axis):
    lo, hi = [slice(None)] * ndim, [slice(None)] * ndim
    lo[axis], hi[axis] = slice(None, -1), slice(1, None)
    return tuple(lo), tuple(hi)


def boundary(m):
    """Foreground voxels with a face neighbour in the background (inner boundary)."""
    return m & ~ndi.binary_erosion(m, border_value=1)


def subsample(a, n=200_000, seed=0):
    a = np.asarray(a).ravel()
    if a.size <= n:
        return a
    return a[np.random.default_rng(seed).choice(a.size, n, replace=False)]


# ----------------------------------------------------------------------------- image context
class ImageContext:
    """Smoothed image, gradient magnitude, robust noise scale and per-axis Potts affinities.

    smooth: Gaussian sigma per axis (CryoET uses less smoothing along z: missing wedge).
    axis_w: weight of label cuts per axis in the edge terms (z down-weighted for CryoET).
    """

    def __init__(self, img, smooth, axis_w=None):
        self.ndim = img.ndim
        self.smoothed = ndi.gaussian_filter(img, smooth).astype(np.float32)
        self.grad = ndi.gaussian_gradient_magnitude(img, smooth).astype(np.float32)
        sub = self.grad[tuple(slice(None, None, 2) for _ in img.shape)]
        self.noise = max(float(np.median(sub)), 1e-3)   # median gradient ~ noise level
        self.axis_w = axis_w or (1.0,) * img.ndim

    def face_affinity(self, ax, cut):
        """Potts affinity exp(-g^2 / 2 sigma^2) of the faces where `cut` is True (computed on demand)."""
        lo, hi = face_views(self.ndim, ax)
        g = np.maximum(self.grad[lo][cut], self.grad[hi][cut]) / self.noise
        return np.exp(-0.5 * g * g)

    def mean_cut_affinity(self, m):
        """Mean Potts affinity over the label's cut faces (high = boundary lies on flat image)."""
        tot = cnt = 0.0
        for ax, w in enumerate(self.axis_w):
            lo, hi = face_views(self.ndim, ax)
            cut = m[lo] != m[hi]
            tot += w * float(self.face_affinity(ax, cut).sum(dtype=np.float64))
            cnt += w * np.count_nonzero(cut)
        return tot / cnt if cnt else 1.0

    def residual_map(self, m):
        """Per-voxel Potts penalty of the label cuts touching that voxel (edge risk map)."""
        r = np.zeros(m.shape, np.float32)
        for ax, w in enumerate(self.axis_w):
            lo, hi = face_views(self.ndim, ax)
            cut = m[lo] != m[hi]
            c = np.zeros(cut.shape, np.float32)
            c[cut] = self.face_affinity(ax, cut) * w
            r[lo] += c
            r[hi] += c
        return r


def move_structure(ndim, in_plane=False):
    if ndim == 3 and in_plane:   # erode/dilate in-plane only (missing wedge along z)
        s = np.zeros((3, 3, 3), bool)
        s[1] = ndi.generate_binary_structure(2, 1)
        return s
    return ndi.generate_binary_structure(ndim, 1)


# ----------------------------------------------------------------------------- intensity models
def fit_gmm(values, k=2, iters=15):
    v = subsample(np.asarray(values, np.float64), 200_000)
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


def gmm_logpdf(x, g):
    w, mu, var = g
    lp = [np.float32(np.log(w[i] + 1e-12) - 0.5 * np.log(2 * np.pi * var[i]))
          - np.float32(0.5 / var[i]) * (x - np.float32(mu[i])) ** 2 for i in range(len(w))]
    return np.logaddexp.reduce(np.stack(lp), axis=0)


def label_intensity_models(sm, m):
    """Foreground model from the label's eroded core, background model from far background.

    Fitted on the candidate itself (never on other candidates or GT), so the
    resulting log-likelihood ratio says how well the image supports this label.
    """
    core = ndi.binary_erosion(m, iterations=1)
    if np.count_nonzero(core) < 64:
        core = m
    far = ~ndi.binary_dilation(m, iterations=3)
    step = tuple(slice(None, None, 2) for _ in m.shape)
    return fit_gmm(sm[core]), fit_gmm(sm[step][far[step]])


# ----------------------------------------------------------------------------- features
def component_stats(m, conn=1):
    """Sizes, face-surface counts and isoperimetric shape score (1 = sphere / disk) per component."""
    nd = m.ndim
    lab, n = ndi.label(m, ndi.generate_binary_structure(nd, conn))
    if n == 0:
        return lab, np.zeros(0), np.zeros(0)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:].astype(np.float64)
    surf = np.zeros(n + 1)
    for ax in range(nd):
        lo, hi = face_views(nd, ax)
        a, b = lab[lo], lab[hi]
        ch = a != b
        surf += np.bincount(a[ch & (a > 0)], minlength=n + 1) + np.bincount(b[ch & (b > 0)], minlength=n + 1)
        for face in (0, -1):
            idx = [slice(None)] * nd
            idx[ax] = face
            bd = lab[tuple(idx)]
            surf += np.bincount(bd[bd > 0], minlength=n + 1)
    surf = np.maximum(surf[1:], 1)
    if nd == 3:
        iso = np.pi ** (1 / 3) * (6 * sizes) ** (2 / 3) / surf
    else:   # face counts overestimate the perimeter of a disk by 4/pi
        iso = (4 / np.pi) * 2 * np.sqrt(np.pi * sizes) / surf
    return lab, sizes, np.minimum(iso, 1.0)


def morphology_features(m, small, shape_min, shape_floor):
    """Label-only shape features (no image, no other candidates)."""
    nd, fg = m.ndim, int(np.count_nonzero(m))
    f = {"fg_frac": fg / m.size}
    for ax, name in zip(range(nd), "zyx"[-nd:]):
        lo, hi = face_views(nd, ax)
        f[f"shift_dice_{name}"] = dice(m[lo], m[hi])
    if fg == 0:
        return f, None
    lab, sizes, iso = component_stats(m)
    mvox = m.size / 1e6
    sm_ = sizes < small
    big = sizes >= shape_min
    f.update({"obj_per_mvox": len(sizes) / mvox,
              "small_obj_share": float(sm_.mean()),
              "small_fg_share": float(sizes[sm_].sum() / fg),
              "largest_obj_share": float(sizes.max() / fg),
              "log_median_obj_size": float(np.log1p(np.median(sizes))),
              "obj_size_cv": float(sizes.std() / sizes.mean()),
              "shape_score": float((iso[big] * sizes[big]).sum() / sizes[big].sum()) if big.any() else 0.0,
              "shape_deficit": float((np.maximum(0, shape_floor - iso[big]) * sizes[big]).sum() / sizes[big].sum())
              if big.any() else 1.0})
    e1 = ndi.binary_erosion(m, border_value=1)
    f["surface_ratio"] = (fg - np.count_nonzero(e1)) / fg
    f["erode2_survival"] = np.count_nonzero(ndi.binary_erosion(e1, border_value=1)) / fg
    del e1
    # enclosed holes (cavities) in the foreground, counted and as mass
    st = ndi.generate_binary_structure(nd, 1)
    filled = ndi.binary_fill_holes(m, st)
    holes = filled & ~m
    hl, hn = ndi.label(holes, st)
    hs = np.bincount(hl.ravel())[1:] if hn else np.zeros(0)
    f["cavities_per_mvox"] = float((hs < small).sum() / mvox) if hn else 0.0
    f["cavity_mass"] = float(holes.sum() / fg)
    if nd == 3:   # slice-wise hole filling: closed rings in each z slice
        f["fill_gain_z"] = sum(int(np.count_nonzero(ndi.binary_fill_holes(s))) for s in m) / fg
    # smoothness: voxels changed by an opening + closing
    smo = ndi.binary_closing(ndi.binary_opening(m, st), st)
    f["roughness"] = float(np.count_nonzero(smo ^ m) / fg)
    return f, (lab, sizes, iso)


def image_label_features(ctx, m, structure, band_r=5):
    """Image-vs-label features: does the image support this label? (no other candidates, no GT)."""
    sm, grad, noise = ctx.smoothed, ctx.grad, ctx.noise
    fg = int(np.count_nonzero(m))
    if fg == 0 or fg == m.size:
        return {}
    f = {}
    # 1. edge local optimality (CRF-QA form): boundary energy vs. eroded / dilated boundary
    cur = ctx.mean_cut_affinity(m)
    ero = ctx.mean_cut_affinity(ndi.binary_erosion(m, structure))
    dil = ctx.mean_cut_affinity(ndi.binary_dilation(m, structure))
    f["edge_local_opt"] = -(cur - min(ero, dil))
    f["edge_cut_affinity"] = -cur                               # mean flatness under the boundary (negated)
    # 2. gradient on the boundary vs shells 2 voxels inside / outside
    b = boundary(m)
    e1 = ndi.binary_erosion(m, iterations=1)
    inner = e1 & ~ndi.binary_erosion(m, iterations=3)
    d1 = ndi.binary_dilation(m, iterations=1)
    d3 = ndi.binary_dilation(m, iterations=3)
    outer = d3 & ~d1
    gb = float(grad[b].mean())
    f["boundary_grad"] = float(np.log(gb / noise + 1e-6))
    shell = np.concatenate([grad[inner], grad[outer]]) if inner.any() else grad[outer]
    f["edge_peak"] = (gb - float(shell.mean())) / noise if shell.size else 0.0
    # 3. intensity contrast
    xi, xo = sm[m], sm[outer]
    sd = np.sqrt(0.5 * (xi.var() + xo.var())) + 1e-6
    f["contrast_shell"] = float(abs(xi.mean() - xo.mean()) / sd)
    xin = sm[inner] if inner.any() else xi
    f["contrast_local"] = float(abs(xin.mean() - xo.mean()) / (np.sqrt(0.5 * (xin.var() + xo.var())) + 1e-6))
    step = tuple(slice(None, None, 2) for _ in m.shape)
    xb = sm[step][~m[step]]
    f["fisher_global"] = float((xi.mean() - xb.mean()) ** 2 / (xi.var() + xb.var() + 1e-6))
    f["fg_homogeneity"] = -float(xi.std())
    # 4. label-fitted appearance model (log-likelihood ratio fg vs bg)
    g_fg, g_bg = label_intensity_models(sm, m)
    llr_in = gmm_logpdf(xi, g_fg) - gmm_logpdf(xi, g_bg)
    llr_out = gmm_logpdf(xo, g_fg) - gmm_logpdf(xo, g_bg)
    f["app_llr_sum"] = float(llr_in.sum(dtype=np.float64))
    f["app_llr_mean"] = float(llr_in.mean())
    f["misfit_fg"] = -float((llr_in < 0).mean())               # fg voxels that look like background
    f["misfit_shell"] = -float((llr_out > 0).mean())           # bg shell voxels that look like foreground
    # 5. agreement with an image-implied segmentation (Otsu threshold in a band around the label)
    band = ndi.binary_dilation(m, iterations=band_r) | m
    vals = sm[band]
    t = otsu(vals)
    bright = xi.mean() > xo.mean()
    imp = (sm > t) if bright else (sm < t)
    f["otsu_dice_band"] = dice(m & band, imp & band)
    return f


def otsu(v, bins=256):
    v = subsample(v, 500_000)
    hist, edges = np.histogram(v, bins)
    c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * c) / np.maximum(w0, 1)
    m1 = (np.sum(hist * c) - np.cumsum(hist * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


# ----------------------------------------------------------------------------- quality metric
# A-priori direction of each GT-free feature ("+1: higher means a better label"), fixed from
# what the feature measures, never from ground truth. The unsupervised quality metric of all
# three problems is the mean of these signed features, z-scored within each image / volume.
PRIOR_SIGNS = {
    # image supports the label
    "edge_local_opt": +1, "edge_cut_affinity": +1, "boundary_grad": +1, "edge_peak": +1,
    "contrast_shell": +1, "contrast_local": +1, "misfit_fg": +1, "misfit_shell": +1,
    "otsu_dice_band": +1, "app_llr_mean": +1,
    # label is clean / plausible
    "small_fg_share": -1, "roughness": -1, "cavities_per_mvox": -1, "shape_deficit": -1,
    # features from the aman-ml-results branch (3D)
    "aman_boundary_gradient_ratio_mean": +1, "aman_abs_foreground_background_contrast_mean": +1,
    "aman_adjacent_slice_iou_mean": +1, "aman_slice_foreground_fraction_cv": -1,
    "aman_sampled_slice_component_count_std": -1,
}


def within_z(x):
    x = np.asarray(x, np.float64)
    sd = np.nanstd(x)
    return np.nan_to_num((x - np.nanmean(x)) / (sd if sd > 1e-12 else 1.0))


def quality_metric(df, group_col, feats=None):
    """Unsupervised quality score: mean of prior-signed features, z-scored within each group."""
    feats = [f for f in (feats or PRIOR_SIGNS) if f in df.columns]
    out = np.zeros(len(df))
    for _, idx in df.groupby(group_col, sort=False).indices.items():
        out[idx] = np.mean([PRIOR_SIGNS[f] * within_z(df[f].values[idx]) for f in feats], axis=0)
    return out


# ----------------------------------------------------------------------------- risk maps
def unit(a, pct=99.5):
    sub = a[tuple(slice(None, None, 2) for _ in a.shape)]
    s = float(np.percentile(sub, pct))
    return np.clip(a / max(s, 1e-6), 0, 1).astype(np.float32)


def risk_maps(ctx, m, comp, small, shape_min, shape_floor, band_r=3, smooth=1.0):
    """GT-free spatial risk maps for one candidate label (2D or 3D).

    edge        boundary placed where the image is flat: Potts penalty of each label cut,
                exp(-g^2 / 2 sigma_noise^2), accumulated on the voxels of the cut.
    appearance  voxels whose intensity contradicts their label under the label's own
                intensity models: P(other class | x) for foreground voxels and for
                background voxels within `band_r` voxels of the label.
    morphology  voxels of implausible objects: fragments < `small` voxels, objects whose
                shape score is below `shape_floor`, and small enclosed cavities.
    combined    mean of the three (each scaled to [0, 1]), Gaussian-smoothed.
    """
    sm = ctx.smoothed
    edge = ctx.residual_map(m)
    g_fg, g_bg = label_intensity_models(sm, m)
    llr = gmm_logpdf(sm, g_fg) - gmm_logpdf(sm, g_bg)
    p_fg = 1.0 / (1.0 + np.exp(-np.clip(llr, -30, 30)))
    del llr
    near = ndi.binary_dilation(m, iterations=band_r)
    app = np.where(m, 1.0 - p_fg, np.where(near, p_fg, 0.0)).astype(np.float32)
    del p_fg, near
    morph = np.zeros(m.shape, np.float32)
    if comp is not None and len(comp[1]):
        lab, sizes, iso = comp
        bad = (sizes < small) | ((sizes >= shape_min) & (iso < shape_floor))
        bad_ids = np.flatnonzero(bad) + 1
        if bad_ids.size:
            morph[np.isin(lab, bad_ids)] = 1.0
    st = ndi.generate_binary_structure(m.ndim, 1)
    holes = ndi.binary_fill_holes(m, st) & ~m
    if holes.any():
        hl, hn = ndi.label(holes, st)
        hs = np.bincount(hl.ravel())[1:]
        morph[np.isin(hl, np.flatnonzero(hs < small) + 1)] = 1.0
    maps = {"edge": unit(ndi.gaussian_filter(edge, smooth)),
            "appearance": unit(ndi.gaussian_filter(app, smooth)),
            "morphology": np.clip(ndi.gaussian_filter(morph, smooth) * 2, 0, 1).astype(np.float32)}
    maps["combined"] = unit(ndi.gaussian_filter((maps["edge"] + maps["appearance"] + maps["morphology"]) / 3, smooth))
    return maps


def propose_rois(heat, count, window, ds=4):
    """Top-`count` non-overlapping windows with the highest mean risk (2D or 3D)."""
    nd = heat.ndim
    pad = tuple((-n) % ds for n in heat.shape)
    c = np.pad(heat, tuple((0, p) for p in pad), mode="edge")
    shp = []
    for n in c.shape:
        shp += [n // ds, ds]
    c = c.reshape(shp).mean(axis=tuple(range(1, 2 * nd, 2)), dtype=np.float64)
    wc = tuple(min(max(1, int(np.ceil(w / ds))), e) for w, e in zip(window, c.shape))
    s = c
    for ax, w in enumerate(wc):   # separable box sum: s[i] = mean of c[i : i + w] along each axis
        cs = np.concatenate([np.zeros_like(np.take(s, [0], axis=ax)), np.cumsum(s, axis=ax)], axis=ax)
        s = (np.take(cs, range(w, cs.shape[ax]), axis=ax) - np.take(cs, range(0, cs.shape[ax] - w), axis=ax)) / w
    rois = []
    for _ in range(count):
        f = int(np.argmax(s))
        if not np.isfinite(s.flat[f]):
            break
        corner = np.unravel_index(f, s.shape)
        start = [int(v) * ds for v in corner]
        rois.append({"start": start, "end": [min(a + w, e) for a, w, e in zip(start, window, heat.shape)],
                     "mean_risk": float(s.flat[f])})
        lo = [max(0, v - w + 1) for v, w in zip(corner, wc)]
        hi = [v + w for v, w in zip(corner, wc)]
        s[tuple(slice(a, b) for a, b in zip(lo, hi))] = -np.inf
    return rois


# ----------------------------------------------------------------------------- evaluation (GT)
def auroc(score, label):
    label = np.asarray(label, bool)
    if label.all() or not label.any():
        return np.nan
    r = stats.rankdata(score)
    n1 = label.sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(label) - n1)))


def average_precision(score, label):
    label = np.asarray(label, bool)
    if not label.any():
        return np.nan
    o = np.argsort(-np.asarray(score, float), kind="stable")
    l = label[o]
    tp = np.cumsum(l)
    prec = tp / np.arange(1, len(l) + 1)
    return float(prec[l].mean())


def map_validation(maps, err, cand, rois, n=1_000_000, seed=0, band=None):
    """AUROC / AP of each risk map against the true error voxels of one candidate.

    region 'all': every voxel; 'band': within 3 voxels of the candidate's boundary
    (defined without GT; most errors of degraded copies sit there).
    Also the share of error voxels captured by the top-3 ROIs.
    """
    rng = np.random.default_rng(seed)
    if band is None:
        band = ndi.binary_dilation(boundary(cand) | boundary(~cand), iterations=3)
    rows = []
    for region, msk in (("all", None), ("band", band)):
        idx = np.arange(err.size) if msk is None else np.flatnonzero(msk.ravel())
        if idx.size > n:
            idx = rng.choice(idx, n, replace=False)
        e = err.ravel()[idx]
        for name, mp in maps.items():
            s = mp.ravel()[idx].astype(np.float32)
            rows.append({"region": region, "map": name, "auroc": auroc(s, e), "ap": average_precision(s, e),
                         "error_prevalence": float(e.mean())})
    cover = np.zeros(err.shape, bool)
    for r in rois:
        cover[tuple(slice(s, e) for s, e in zip(r["start"], r["end"]))] = True
    roi = {"roi_error_capture": float((err & cover).sum() / max(err.sum(), 1)),
           "roi_volume_fraction": float(cover.mean()),
           "band_error_share": float((err & band).sum() / max(err.sum(), 1)), "band_fraction": float(band.mean())}
    return rows, roi


def rank_metrics(score, true):
    """Within-group agreement between a quality score and true Dice."""
    score, true = np.asarray(score, float), np.asarray(true, float)
    ok = np.ptp(score) > 1e-12 and np.ptp(true) > 1e-12
    order = np.argsort(-score, kind="stable")
    disc = 1 / np.log2(np.arange(2, len(true) + 2))
    gain = true - true.min()
    ideal = np.sort(gain)[::-1] @ disc
    return {"spearman": stats.spearmanr(score, true)[0] if ok else np.nan,
            "pearson": stats.pearsonr(score, true)[0] if ok else np.nan,
            "kendall": stats.kendalltau(score, true)[0] if ok else np.nan,
            "top1": float(true[order[0]] >= true.max() - 1e-12),
            "regret": float(true.max() - true[order[0]]),
            "ndcg": float(gain[order] @ disc / ideal) if ideal > 0 else np.nan}
