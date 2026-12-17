#!/usr/bin/env python3
"""
Learned error model for FIB-SEM (2D, multi-class), same idea as error_model.py.

A U-Net sees the SEM image plus one candidate label map (one-hot, 5 classes) and
predicts per pixel the probability that the label is wrong there.
  - training target: candidate != proofread label (key.csv says which slot is proofread;
    the organizers' Q&A allows supervised training on it as long as inference needs no GT)
  - the proofread label itself is also shown (target all zero) so the model learns what
    a correct label looks like
At inference the model sees only the image and the candidate. Per candidate:
  est_quality = 1 - sum(p) / (2 * labelled pixels)   (higher = better, used for ranking)

Differences to the 3D model: one image channel instead of z-1, z, z+1; the label is
one-hot (classes 0-4) instead of binary; only horizontal flips (the scene has a fixed
up/down layout); crops are centred near places where the four slots disagree.

Evaluation is grouped cross-validation over *scenes*: many images are near-duplicates of
each other (also across batches), so images are clustered by downsampled image
correlation (> --group-corr) and whole clusters are held out together.

Usage:
    python src/error_model_fibsem.py --root data/fibsem --folds 5 --steps 3000      # cross-validation
    python src/error_model_fibsem.py --root data/fibsem --final --steps 3000        # train on all, save model
    python src/error_model_fibsem.py --root data/fibsem --predict DATA_CSV          # rank a new set (no key needed)
    python src/error_model_fibsem.py --root data/fibsem --maps-for picks.csv        # error maps (held-out fold model per image)
Outputs in results/error_model/fibsem/
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from error_model import UNet, normalize  # noqa: E402
from evaluate_dice_ranking import SLOTS, dice, read_image  # noqa: E402

N_CLASSES = 5


# ----------------------------------------------------------------------------- data
def load_set(root, data_csv, key_csv=None):
    d = pd.read_csv(data_csv)
    key = pd.read_csv(key_csv).set_index("image_id") if key_csv else None
    items = []
    for r in d.itertuples():
        img = normalize(read_image(root / r.image)[None])[0]
        labs = {s: read_image(root / getattr(r, f"label_{s}")).astype(np.uint8) for s in SLOTS}
        it = {"id": r.image_id, "img": img, "labs": labs, "files": {s: getattr(r, f"label_{s}") for s in SLOTS}}
        if key is not None:
            roles = key.loc[r.image_id]
            it["roles"] = {s: roles[s] for s in SLOTS}
            it["gt"] = labs[next(s for s in SLOTS if roles[s] == "proofread")]
        items.append(it)
    return items


def scene_groups(items, thr):
    """Cluster near-duplicate images: correlation of 16x block-mean thumbnails > thr."""
    X = []
    for it in items:
        H, W = it["img"].shape
        t = it["img"][:H // 16 * 16, :W // 16 * 16].reshape(H // 16, 16, W // 16, 16).mean((1, 3)).ravel()
        X.append((t - t.mean()) / (t.std() + 1e-6))
    X = np.array(X)
    C = X @ X.T / X.shape[1]
    return connected_components(C > thr)[1]


def make_input(img, lab):
    onehot = np.eye(N_CLASSES, dtype=np.float32)[np.clip(lab, 0, N_CLASSES - 1)].transpose(2, 0, 1)
    return np.concatenate([img[None], onehot], 0)


class Sampler:
    def __init__(self, items, crop, rng, p_gt=0.15, p_hot=0.8):
        self.items, self.crop, self.rng, self.p_gt, self.p_hot = items, crop, rng, p_gt, p_hot
        # crop centres near places where the slots disagree (training images only)
        self.hot = []
        for it in items:
            L = np.stack(list(it["labs"].values()))
            dis = (L != L[0]).any(0)
            idx = np.argwhere(dis[::2, ::2]) * 2
            self.hot.append(idx[rng.choice(len(idx), min(len(idx), 50000), replace=False)] if len(idx) else idx)

    def sample(self, batch):
        X, Y, c = [], [], self.crop
        for _ in range(batch):
            k = self.rng.integers(len(self.items))
            it = self.items[k]
            H, W = it["img"].shape
            models = [s for s in SLOTS if it["roles"][s] != "proofread"]
            lab = it["gt"] if self.rng.random() < self.p_gt else it["labs"][models[self.rng.integers(len(models))]]
            if self.rng.random() < self.p_hot and len(self.hot[k]):
                y, x = self.hot[k][self.rng.integers(len(self.hot[k]))]
                y = int(np.clip(y - c // 2 + self.rng.integers(-c // 4, c // 4 + 1), 0, H - c))
                x = int(np.clip(x - c // 2 + self.rng.integers(-c // 4, c // 4 + 1), 0, W - c))
            else:
                y, x = self.rng.integers(H - c + 1), self.rng.integers(W - c + 1)
            inp = make_input(it["img"][y:y + c, x:x + c], lab[y:y + c, x:x + c])
            tgt = (lab != it["gt"])[y:y + c, x:x + c]
            if self.rng.random() < 0.5:  # horizontal flip only: keep the up/down layout
                inp, tgt = inp[:, :, ::-1], tgt[:, ::-1]
            X.append(np.ascontiguousarray(inp))
            Y.append(np.ascontiguousarray(tgt))
        return torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y)[:, None].astype(np.float32))


def train(items, a, seed, dev):
    torch.manual_seed(seed)
    sampler = Sampler(items, a.crop, np.random.default_rng(seed))
    model = UNet(cin=1 + N_CLASSES, base=a.base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps)
    pw = torch.tensor(a.pos_weight, device=dev)
    model.train()
    t0, run = time.time(), 0.0
    for step in range(1, a.steps + 1):
        x, y = sampler.sample(a.batch)
        x, y = x.to(dev), y.to(dev)
        logit = model(x)
        prob = torch.sigmoid(logit)
        loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pw) + \
            1 - (2 * (prob * y).sum() + 1) / (prob.sum() + y.sum() + 1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 250 == 0 or step == a.steps:
            print(f"    step {step}/{a.steps}  loss {run:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return model


@torch.no_grad()
def predict(model, img, lab, dev):
    model.eval()
    x = torch.from_numpy(make_input(img, lab)[None]).to(dev)
    H, W = img.shape
    ph, pw = (-H) % 8, (-W) % 8
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    return torch.sigmoid(model(x))[0, 0, :H, :W].float().cpu().numpy()


def score_item(model, it, dev):
    out = {}
    for s in SLOTS:
        lab = it["labs"][s]
        pm = predict(model, it["img"], lab, dev)
        out[s] = (pm, 1.0 - pm.sum() / (2.0 * max(int(np.count_nonzero(lab)), 1)))
    return out


# ----------------------------------------------------------------------------- evaluation
def rank_stats(est, true):
    est, true = np.asarray(est), np.asarray(true)
    rho = spearmanr(est, true)[0] if np.ptp(est) > 0 and np.ptp(true) > 0 else np.nan
    best = np.flatnonzero(est == est.max())            # ties: split the credit
    top1 = float(np.mean(true[best] == true.max()))
    return rho, top1, true.max() - true[best].mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/fibsem")
    p.add_argument("--data", default=None, help="data.csv (default: <root>/data.csv)")
    p.add_argument("--key", default=None, help="key.csv (default: <root>/key.csv)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--group-corr", type=float, default=0.8, help="thumbnail correlation that links two images to one scene")
    p.add_argument("--final", action="store_true", help="train on all images and save unet_final.pt")
    p.add_argument("--predict", default=None, help="data.csv of a new set: rank it with unet_final.pt (no key needed)")
    p.add_argument("--maps-for", default=None, help="CSV (image_id, slot): write error maps for these candidates")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--pos-weight", type=float, default=2.0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="results/error_model/fibsem")
    a = p.parse_args()
    root = Path(a.root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    print(f"Device: {dev}", flush=True)

    if a.predict:  # no ground truth involved
        items = load_set(root, a.predict)
        model = UNet(cin=1 + N_CLASSES, base=a.base).to(dev)
        model.load_state_dict(torch.load(out / "unet_final.pt", map_location=dev))
        rows = []
        for it in items:
            for s, (_, est) in score_item(model, it, dev).items():
                rows.append({"image_id": it["id"], "slot": s, "file": it["files"][s], "est_quality": est})
        r = pd.DataFrame(rows).sort_values(["image_id", "est_quality"], ascending=[True, False])
        r.to_csv(out / "scores_predict.csv", index=False)
        r[["file"]].to_csv(out / "submission_fibsem_rankings.csv", index=False)
        print(f"Ranked {len(items)} images -> {out / 'submission_fibsem_rankings.csv'}")
        return

    items = load_set(root, a.data or root / "data.csv", a.key or root / "key.csv")
    print(f"Loaded {len(items)} images", flush=True)
    if a.maps_for:  # error maps of chosen candidates; an image's own fold model if it was held out in CV
        picks = pd.read_csv(a.maps_for)
        fold_of = pd.read_csv(out / "scores_cv.csv").drop_duplicates("image_id").set_index("image_id")["fold"] \
            if (out / "scores_cv.csv").is_file() else pd.Series(dtype=int)
        by_id = {it["id"]: it for it in items}
        map_dir = out / "errormaps_review"
        map_dir.mkdir(exist_ok=True)
        cache = {}
        for r in picks.itertuples():
            name = f"unet_fold{int(fold_of[r.image_id])}.pt" if r.image_id in fold_of.index else "unet_final.pt"
            if name not in cache:
                m = UNet(cin=1 + N_CLASSES, base=a.base).to(dev)
                m.load_state_dict(torch.load(out / name, map_location=dev))
                cache[name] = m
            it = by_id[r.image_id]
            pm = predict(cache[name], it["img"], it["labs"][r.slot], dev)
            tifffile.imwrite(map_dir / f"errormap_{r.image_id}_{r.slot}.tif",
                             np.round(pm * 255).astype(np.uint8), compression="zlib")
        print(f"MAPS_DONE: {len(picks)} maps -> {map_dir}")
        return
    if a.final:
        model = train(items, a, seed=123, dev=dev)
        torch.save(model.state_dict(), out / "unet_final.pt")
        print(f"FINAL_DONE -> {out / 'unet_final.pt'}")
        return

    groups = scene_groups(items, a.group_corr)
    print(f"{groups.max() + 1} scene groups (largest {np.bincount(groups).max()} images)", flush=True)
    rows, maps_auc = [], []
    for fold, (tr, te) in enumerate(GroupKFold(a.folds).split(items, groups=groups)):
        print(f"\n== Fold {fold + 1}/{a.folds}: train {len(tr)} images, test {len(te)}", flush=True)
        model = train([items[i] for i in tr], a, seed=fold, dev=dev)
        torch.save(model.state_dict(), out / f"unet_fold{fold}.pt")
        for i in te:
            it = items[i]
            sc = score_item(model, it, dev)
            # boundary band: within 3 px of any candidate's class boundary (GT-free region)
            band = np.zeros(it["img"].shape, bool)
            for lab in it["labs"].values():
                edge = np.zeros_like(band)
                edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
                edge[1:, :] |= lab[1:, :] != lab[:-1, :]
                band |= edge
            band = binary_dilation(band, iterations=3)
            for s in SLOTS:
                pm, est = sc[s]
                err = it["labs"][s] != it["gt"]
                rows.append({"image_id": it["id"], "fold": fold, "slot": s, "role": it["roles"][s],
                             "est_quality": est, "true_dice": dice(it["labs"][s], it["gt"])})
                if err.any() and (~err).any() and err[band].any() and (~err[band]).any():
                    maps_auc.append({"image_id": it["id"], "slot": s,
                                     "auroc_all": roc_auc_score(err.ravel(), pm.ravel()),
                                     "auroc_band": roc_auc_score(err[band], pm[band]),
                                     "ap_band": average_precision_score(err[band], pm[band]),
                                     "error_rate_band": err[band].mean()})
        r = pd.DataFrame([x for x in rows if x["fold"] == fold])
        print(f"   fold proofread-picked rate: {np.mean([rank_stats(g.est_quality, g.true_dice)[1] for _, g in r.groupby('image_id')]):.3f}", flush=True)

    r = pd.DataFrame(rows)
    r.to_csv(out / "scores_cv.csv", index=False)
    m = pd.DataFrame(maps_auc)
    m.to_csv(out / "maps_cv.csv", index=False)
    all4 = np.array([rank_stats(g.est_quality, g.true_dice) for _, g in r.groupby("image_id")])
    mod = np.array([rank_stats(g.est_quality, g.true_dice) for _, g in r[r.role != "proofread"].groupby("image_id")])
    prank = [int((g.est_quality > g[g.role == "proofread"].est_quality.iloc[0]).sum()) + 1 for _, g in r.groupby("image_id")]
    print("\n== FIB-SEM error model, grouped cross-validation (held-out scenes)")
    print(f"all 4 slots : Spearman {np.nanmean(all4[:, 0]):.3f} | proofread ranked 1st {all4[:, 1].mean():.3f} (chance 0.25) | regret {all4[:, 2].mean():.4f}")
    print(f"models only : Spearman {np.nanmean(mod[:, 0]):.3f} | top-1 {mod[:, 1].mean():.3f} | regret {mod[:, 2].mean():.4f}")
    print(f"rank of proofread among 4: {np.bincount(prank, minlength=5)[1:].tolist()}")
    print(f"error maps (median over images): AUROC all {m.auroc_all.median():.3f} | AUROC band {m.auroc_band.median():.3f} | "
          f"AP band {m.ap_band.median():.3f} (band error rate {m.error_rate_band.median():.3f})")
    print("Reference, agreement baseline: all 4 proofread-picked 0.272, models-only Spearman 0.891 / top-1 0.817")
    print("CV_DONE")


if __name__ == "__main__":
    main()
