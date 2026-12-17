#!/usr/bin/env python3
"""
Learned error model for 3D segmentation quality (no ground truth at inference).

A small 2.5D U-Net looks at image slices z-1, z, z+1 plus one candidate label's
slice z, and predicts per pixel the probability that the label is wrong there.
  - training target: candidate != ground truth (only GT volumes are used)
  - the GT itself is also shown as a candidate (target all zero), so the model
    learns what a correct label looks like
Applied to a whole volume, the error map gives
  - an estimated Dice per candidate: 1 - sum(p) / (2 * labelled voxels), used for ranking
  - the spatial map of likely errors

Evaluation is leave-one-volume-out: train on the other GT volumes, score the
held-out volume's candidates, compare with true Dice (Spearman, top-1, regret)
and the error map with the true errors (voxel AUROC).

Usage:
    python src/error_model.py --root data/cryoet --holdout CryoET008 --steps 1500   # one fold
    python src/error_model.py --root data/cryoet --holdout all --steps 1500         # all folds
    python src/error_model.py --root data/cryoet --holdout final --steps 3000       # submission: train on all GT, score all volumes
Outputs in results/error_model/<root name>/
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


# ----------------------------------------------------------------------------- data
def normalize(img):
    img = img.astype(np.float32)
    lo, hi = np.percentile(img[::4, ::4, ::4], (1, 99))
    img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    return ((img - img.mean()) / (img.std() + 1e-6)).astype(np.float32)


def load_volume(root, vol):
    img = normalize(tifffile.imread(next((root / "image").glob(f"{vol}.tif*"))))
    gt = tifffile.imread(next((root / "sample_groundtruth").glob(f"{vol}_gt.tif*"))) > 0
    preds = {q.name: tifffile.imread(q) > 0 for q in sorted((root / "segmentations").glob(f"{vol}_pred_*.tif*"))}
    return {"vol": vol, "img": img, "gt": gt, "preds": preds}


def stack_input(img, lab, z):
    """Channels: image z-1, z, z+1 (edge-clamped) and the candidate label at z."""
    zs = [max(z - 1, 0), z, min(z + 1, img.shape[0] - 1)]
    return np.concatenate([img[zs], lab[z][None].astype(np.float32)], axis=0)


class CropSampler:
    def __init__(self, vols, crop, rng, p_gt=0.15, p_fg=0.8):
        self.vols, self.crop, self.rng, self.p_gt, self.p_fg = vols, crop, rng, p_gt, p_fg
        # foreground coordinates (union of all labels) to centre crops near structures
        self.fg = []
        for v in vols:
            u = v["gt"].copy()
            for m in v["preds"].values():
                u |= m
            idx = np.argwhere(u[:, ::2, ::2]) * [1, 2, 2]
            self.fg.append(idx[self.rng.choice(len(idx), min(len(idx), 200000), replace=False)])

    def sample(self, batch):
        X, Y = [], []
        c = self.crop
        for _ in range(batch):
            k = self.rng.integers(len(self.vols))
            v = self.vols[k]
            Z, H, W = v["img"].shape
            if self.rng.random() < self.p_gt:
                lab = v["gt"]
            else:
                lab = v["preds"][list(v["preds"])[self.rng.integers(len(v["preds"]))]]
            if self.rng.random() < self.p_fg and len(self.fg[k]):
                z, y, x = self.fg[k][self.rng.integers(len(self.fg[k]))]
                y = int(np.clip(y - c // 2 + self.rng.integers(-c // 4, c // 4 + 1), 0, H - c))
                x = int(np.clip(x - c // 2 + self.rng.integers(-c // 4, c // 4 + 1), 0, W - c))
            else:
                z, y, x = self.rng.integers(Z), self.rng.integers(H - c + 1), self.rng.integers(W - c + 1)
            inp = stack_input(v["img"], lab, z)[:, y:y + c, x:x + c]
            tgt = (lab[z] != v["gt"][z])[y:y + c, x:x + c]
            # augmentation: flips and 90-degree rotations
            r = self.rng.integers(4)
            inp, tgt = np.rot90(inp, r, axes=(1, 2)), np.rot90(tgt, r)
            if self.rng.random() < 0.5:
                inp, tgt = inp[:, :, ::-1], tgt[:, ::-1]
            X.append(np.ascontiguousarray(inp))
            Y.append(np.ascontiguousarray(tgt))
        return torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y)[:, None].astype(np.float32))


# ----------------------------------------------------------------------------- model
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin=4, base=16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.d0, self.d1, self.d2, self.d3 = block(cin, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])
        self.u2, self.u1, self.u0 = block(c[3] + c[2], c[2]), block(c[2] + c[1], c[1]), block(c[1] + c[0], c[0])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        x0 = self.d0(x)
        x1 = self.d1(F.max_pool2d(x0, 2))
        x2 = self.d2(F.max_pool2d(x1, 2))
        x3 = self.d3(F.max_pool2d(x2, 2))
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        y = self.u2(up(x3, x2))
        y = self.u1(up(y, x1))
        y = self.u0(up(y, x0))
        return self.out(y)


def train(vols, args, seed, dev):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sampler = CropSampler(vols, args.crop, rng)
    model = UNet(base=args.base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps)
    pos_weight = torch.tensor(args.pos_weight, device=dev)
    model.train()
    t0, run = time.time(), 0.0
    for step in range(1, args.steps + 1):
        x, y = sampler.sample(args.batch)
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        logit = model(x)
        prob = torch.sigmoid(logit)
        bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
        soft_dice = 1 - (2 * (prob * y).sum() + 1) / (prob.sum() + y.sum() + 1)
        loss = bce + soft_dice
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 100 == 0 or step == args.steps:
            print(f"    step {step}/{args.steps}  loss {run:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return model


@torch.no_grad()
def predict_volume(model, img, lab, dev, batch=8):
    model.eval()
    out = np.empty(lab.shape, np.float16)
    for z0 in range(0, lab.shape[0], batch):
        zs = range(z0, min(z0 + batch, lab.shape[0]))
        x = torch.from_numpy(np.stack([stack_input(img, lab, z) for z in zs])).to(dev)
        out[z0:z0 + len(zs)] = torch.sigmoid(model(x))[:, 0].float().cpu().numpy().astype(np.float16)
    return out


def dice(a, b):
    s = np.count_nonzero(a) + np.count_nonzero(b)
    return 2.0 * np.count_nonzero(a & b) / s if s else 1.0


# ----------------------------------------------------------------------------- final
def run_final(root, data, a, dev, out_dir):
    """Train on ALL GT volumes, then score every volume in root/image (GT not used at scoring).

    Scores of GT volumes are in-sample here (the model saw their GT); for training the
    ranker use the leave-one-volume-out scores (scores_all.csv) for those volumes instead.
    """
    path = out_dir / "unet_final.pt"
    if a.eval_only:
        model = UNet(base=a.base).to(dev)
        model.load_state_dict(torch.load(path, map_location=dev))
    else:
        print(f"\n== Final model: train on {list(data)}", flush=True)
        model = train(list(data.values()), a, seed=123, dev=dev)
        torch.save(model.state_dict(), path)

    map_dir = out_dir / "errormaps_final"
    map_dir.mkdir(exist_ok=True)
    vols = sorted({q.name.split("_pred_")[0] for q in (root / "segmentations").glob("*_pred_*.tif*")})
    rows = []
    for i, vol in enumerate(vols):
        t0 = time.time()
        img = normalize(tifffile.imread(next((root / "image").glob(f"{vol}.tif*"))))
        gt = data[vol]["gt"] if vol in data else None
        maps = {}
        for q in sorted((root / "segmentations").glob(f"{vol}_pred_*.tif*")):
            lab = tifffile.imread(q) > 0
            pm = predict_volume(model, img, lab, dev, batch=16 if dev.type == "cuda" else 8)
            n_lab = max(int(np.count_nonzero(lab)), 1)
            est = 1.0 - float(pm.astype(np.float32).sum()) / (2.0 * n_lab)
            rows.append({"volume": vol, "candidate": q.name, "est_dice": est,
                         "pred_error_voxels": float(pm.astype(np.float32).sum()),
                         "has_gt": gt is not None, "in_training": vol in data,
                         "true_dice": dice(lab, gt) if gt is not None else np.nan})
            if a.save_maps == "all":
                maps[q.name] = pm
            elif a.save_maps == "best" and (not maps or est > max(r["est_dice"] for r in rows[:-1] if r["volume"] == vol)):
                maps = {q.name: pm}
        for name, pm in maps.items():
            # uint8 error probability (0-255), compressed, same shape as the volume
            tifffile.imwrite(map_dir / f"errormap_{name.split('.')[0]}.tif",
                             np.round(pm.astype(np.float32) * 255).astype(np.uint8), compression="zlib")
        r = [x for x in rows if x["volume"] == vol]
        best = max(r, key=lambda x: x["est_dice"])
        print(f"  [{i + 1}/{len(vols)}] {vol}: {len(r)} candidates, best {best['candidate']} "
              f"(est {best['est_dice']:.3f})  {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(out_dir / f"scores_final{a.tag}.csv", index=False)
    print(f"FINAL_DONE: {len(vols)} volumes, {len(rows)} candidates -> {out_dir / f'scores_final{a.tag}.csv'}", flush=True)


def run_maps(root, gt_vols, a, dev, out_dir):
    """Error maps for chosen candidates (CSV with columns volume, file), e.g. each volume's top pick.

    GT volumes use their leave-one-volume-out model (unet_holdout_<vol>.pt), so maps that are
    later validated on that GT were made by a model that never saw it; other volumes use
    unet_final.pt.
    """
    picks = pd.read_csv(a.maps_for)
    map_dir = out_dir / "errormaps_review"
    map_dir.mkdir(exist_ok=True)
    models = {}

    def get(name):
        if name not in models:
            m = UNet(base=a.base).to(dev)
            m.load_state_dict(torch.load(out_dir / name, map_location=dev))
            models.clear()
            models[name] = m
        return models[name]

    picks = picks.assign(model_file=[f"unet_holdout_{v}.pt" if v in gt_vols else "unet_final.pt" for v in picks.volume])
    for i, r in enumerate(picks.sort_values("model_file").itertuples()):
        t0 = time.time()
        img = normalize(tifffile.imread(next((root / "image").glob(f"{r.volume}.tif*"))))
        lab = tifffile.imread(root / "segmentations" / r.file) > 0
        pm = predict_volume(get(r.model_file), img, lab, dev, batch=16 if dev.type == "cuda" else 8)
        tifffile.imwrite(map_dir / f"errormap_{Path(r.file).stem}.tif",
                         np.round(pm.astype(np.float32) * 255).astype(np.uint8), compression="zlib")
        print(f"  [{i + 1}/{len(picks)}] {r.file} ({r.model_file})  {time.time() - t0:.0f}s", flush=True)
    print(f"MAPS_DONE: {len(picks)} maps -> {map_dir}", flush=True)


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--holdout", default="all", help="volume id, 'all' for leave-one-volume-out, 'final' (train on all GT volumes, score every volume), "
                        "or 'maps' (error maps for --maps-for with the saved models)")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--crop", type=int, default=128)
    p.add_argument("--base", type=int, default=16, help="U-Net width")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--pos-weight", type=float, default=5.0)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    p.add_argument("--device", default="auto", help="cuda, cpu or auto")
    p.add_argument("--out", default="results/error_model", help="output root")
    p.add_argument("--eval-only", action="store_true", help="load the saved model of each fold instead of training")
    p.add_argument("--blank-image", action="store_true",
                   help="ablation: replace the image channels by zeros (mean grey) at inference, keep the label")
    p.add_argument("--save-maps", choices=["none", "best", "all"], default="best",
                   help="final mode: save error maps (uint8 tif) of the best-scored candidate per volume, all, or none")
    p.add_argument("--maps-for", default=None,
                   help="with --holdout maps: CSV (volume, file) of candidates to write error maps for")
    p.add_argument("--tag", default="", help="suffix for output files, e.g. _blank")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    root = Path(a.root)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    print(f"Device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""), flush=True)
    out_dir = Path(a.out) / root.name
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_vols = sorted(g.name.split("_gt")[0] for g in (root / "sample_groundtruth").glob("*_gt.tif*"))
    print(f"Loading {len(gt_vols)} GT volumes ...", flush=True)
    data = {v: load_volume(root, v) for v in gt_vols}
    if a.holdout == "final":
        return run_final(root, data, a, dev, out_dir)
    if a.holdout == "maps":
        return run_maps(root, set(data), a, dev, out_dir)
    holdouts = gt_vols if a.holdout == "all" else [a.holdout]

    rows, summary = [], []
    for fold, ho in enumerate(holdouts):
        print(f"\n== Fold {fold + 1}/{len(holdouts)}: hold out {ho}, train on {[v for v in gt_vols if v != ho]}", flush=True)
        if a.eval_only:
            model = UNet(base=a.base).to(dev)
            model.load_state_dict(torch.load(out_dir / f"unet_holdout_{ho}.pt", map_location=dev))
        else:
            model = train([data[v] for v in gt_vols if v != ho], a, seed=fold, dev=dev)
            torch.save(model.state_dict(), out_dir / f"unet_holdout_{ho}.pt")

        v = data[ho]
        img_in = np.zeros_like(v["img"]) if a.blank_image else v["img"]
        cands = dict(v["preds"])
        cands["GROUND_TRUTH"] = v["gt"]
        aucs, scores = [], {}
        for name, lab in cands.items():
            pm = predict_volume(model, img_in, lab, dev, batch=16 if dev.type == "cuda" else 8).astype(np.float32)
            err = lab != v["gt"]
            n_lab = max(int(np.count_nonzero(lab)), 1)
            scores[name] = 1.0 - pm.sum() / (2.0 * n_lab)
            if name != "GROUND_TRUTH" and err.any():
                sub = np.random.default_rng(0).choice(err.size, min(err.size, 2_000_000), replace=False)
                aucs.append(roc_auc_score(err.ravel()[sub], pm.ravel()[sub]))
            rows.append({"volume": ho, "candidate": name, "est_dice": scores[name],
                         "true_dice": 1.0 if name == "GROUND_TRUTH" else dice(lab, v["gt"]),
                         "pred_error_voxels": float(pm.sum()), "true_error_voxels": int(err.sum())})
            if name == list(cands)[0]:
                np.save(out_dir / f"errormap_{ho}_{name.split('.')[0]}{a.tag}.npy", pm.astype(np.float16))
        r = pd.DataFrame([x for x in rows if x["volume"] == ho])
        pr = r[r.candidate != "GROUND_TRUTH"]
        rho = spearmanr(pr.est_dice, pr.true_dice)[0]
        pick = pr.est_dice.values.argmax()
        gt_rank = int((pr.est_dice > r[r.candidate == "GROUND_TRUTH"].est_dice.iloc[0]).sum()) + 1
        summary.append({"volume": ho, "spearman": rho,
                        "top1": float(pr.true_dice.values[pick] == pr.true_dice.max()),
                        "regret": pr.true_dice.max() - pr.true_dice.values[pick],
                        "GT_rank": gt_rank, "voxel_auroc": float(np.mean(aucs))})
        print(r.sort_values("true_dice", ascending=False)[["candidate", "true_dice", "est_dice"]].round(4).to_string(index=False))
        print("  ", {k: round(x, 3) if isinstance(x, float) else x for k, x in summary[-1].items()}, flush=True)

    pd.DataFrame(rows).to_csv(out_dir / f"scores_{a.holdout}{a.tag}.csv", index=False)
    s = pd.DataFrame(summary)
    print("\n== Summary (leave-one-volume-out)")
    print(s.round(3).to_string(index=False))
    print(f"Mean Spearman {s.spearman.mean():.3f} | top-1 {s.top1.mean():.2f} | regret {s.regret.mean():.4f} | "
          f"voxel AUROC {s.voxel_auroc.mean():.3f}")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
