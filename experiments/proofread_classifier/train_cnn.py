#!/usr/bin/env python3
"""
Experiment: classify whether a FIB-SEM label is the proofread one.
Step 3: fine-tune a ResNet-18 on (SEM image, one label, disagreement with the other labels).

Input, 7 channels at 512 x 768:
  0     SEM image (z-scored per image)
  1-5   one-hot of the label's class map (classes 0..4)
  6     share of the other 3 slots that disagree at each pixel
The slot letter is never an input (the proofread label is in slot A in 35% of
images, so it would be a shortcut).

Initialisations (--init):
  micronet  ResNet-18 pretrained on ImageNet then MicroNet microscopy images
            (NASA pretrained-microscopy-models, weights/resnet18_pretrained_imagenet-microscopynet_v1.0.pth.tar)
  imagenet  torchvision ImageNet weights
  scratch   random
For pretrained inits the first conv is widened: the SEM channel gets the sum
of the RGB filters, the label and disagreement channels get random filters
rescaled to the pretrained filter norm.

Training: BCE (pos_weight 3, since 1 of 4 slots is proofread), AdamW, cosine
schedule, horizontal flips + brightness/contrast jitter, mixed precision. The
epoch with the best validation AUROC is kept and evaluated once on test.

Metrics on test: per-label AUROC and accuracy at 0.5, and per image the
proofread top-1 (is the highest-scoring slot the proofread one; chance 0.25)
and the proofread rank among the 4 slots.

--mode pointwise (default): each label is classified on its own (BCE).
--mode listwise: the 4 labels of an image go through the shared encoder and a
softmax over their 4 scores is trained to pick the proofread one (cross-
entropy). This matches the task (pick 1 of 4) and lets the model compare the
slots. Batches then hold --batch // 4 images.

Usage: python train_cnn.py --init micronet --epochs 30 [--mode listwise]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import roc_auc_score

MICRONET = "weights/resnet18_pretrained_imagenet-microscopynet_v1.0.pth.tar"


def build_model(init):
    m = torchvision.models.resnet18()
    if init == "micronet":
        sd = torch.load(MICRONET, map_location="cpu", weights_only=True)
        m.load_state_dict(sd.get("state_dict", sd), strict=False)
    elif init == "imagenet":
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    w = m.conv1.weight.data  # (64, 3, 7, 7)
    conv = nn.Conv2d(7, 64, 7, 2, 3, bias=False)
    if init != "scratch":
        # SEM channel: sum of the RGB filters. Label/disagreement channels keep their own random
        # filters, rescaled to the pretrained filter norm. (Copying one shared filter to all one-hot
        # channels makes them cancel, since the one-hot channels sum to 1: the net then cannot see
        # the label at all. That was the first version, and it did not learn.)
        conv.weight.data[:, 0] = w.sum(1)
        extra = conv.weight.data[:, 1:]
        conv.weight.data[:, 1:] = extra * (w.mean(1).std() / extra.std())
    m.conv1 = conv
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


class Data(torch.utils.data.Dataset):
    def __init__(self, arrays, meta, train):
        self.sem, self.lab, self.dis = arrays
        self.meta, self.train = meta.reset_index(drop=True), train

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        r = self.meta.iloc[i]
        sem = torch.from_numpy(self.sem[r.idx].astype(np.float32) / 255)
        lab = torch.from_numpy(self.lab[r.idx, r.slot_idx].astype(np.int64)).clamp(0, 4)
        dis = torch.from_numpy(self.dis[r.idx, r.slot_idx].astype(np.float32) / 255)
        if self.train:
            sem = (sem - 0.5) * float(np.random.uniform(0.8, 1.2)) + 0.5 + float(np.random.uniform(-0.1, 0.1))
        sem = (sem - sem.mean()) / (sem.std() + 1e-6)
        x = torch.cat([sem[None], F.one_hot(lab, 5).permute(2, 0, 1).float(), dis[None]])
        if self.train and np.random.rand() < 0.5:
            x = x.flip(-1)
        return x, torch.tensor(float(r.is_proof))


class ImageData(torch.utils.data.Dataset):
    """Listwise: all 4 slots of one image, with the same augmentation; target = proofread slot index."""

    def __init__(self, arrays, meta, train):
        self.slots = Data(arrays, meta, False)
        self.meta, self.train = meta.reset_index(drop=True), train
        self.images = list(self.meta.groupby("idx", sort=True).indices.values())  # row positions, slot order

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        rows = sorted(self.images[i], key=lambda j: self.meta.slot_idx[j])
        xs = torch.stack([self.slots[j][0] for j in rows])            # (4, 7, H, W)
        if self.train:
            xs[:, 0] = xs[:, 0] * float(np.random.uniform(0.8, 1.2)) + float(np.random.uniform(-0.2, 0.2))
            if np.random.rand() < 0.5:
                xs = xs.flip(-1)
        target = int(np.argmax([self.meta.is_proof[j] for j in rows]))
        return xs, torch.tensor(target)


def forward(model, x, listwise):
    if listwise:
        b, k = x.shape[:2]
        return model(x.flatten(0, 1)).float().view(b, k)
    return model(x).float().squeeze(1)


@torch.no_grad()
def predict(model, loader, dev, listwise=False):
    """Pointwise: sigmoid per label. Listwise: softmax over the 4 slots, flattened in meta order."""
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            z = forward(model, x.to(dev), listwise)
        out.append((torch.softmax(z, 1).flatten() if listwise else torch.sigmoid(z)).cpu())
    return torch.cat(out).numpy()


def metrics(meta, p):
    m = meta.assign(p=p)
    ranks = [int((g.p > g.p[g.is_proof == 1].iloc[0]).sum()) + 1 for _, g in m.groupby("image_id")]
    return {"auroc": float(roc_auc_score(m.is_proof, m.p)), "acc@0.5": float(((m.p > 0.5) == m.is_proof).mean()),
            "proofread_top1": float(np.mean(np.array(ranks) == 1)), "proofread_mean_rank": float(np.mean(ranks)),
            "mrr": float(np.mean(1 / np.array(ranks))), "images": int(m.image_id.nunique())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="micronet", choices=["micronet", "imagenet", "scratch"])
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None, help="default 3e-4 pretrained, 1e-3 scratch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="pointwise", choices=["pointwise", "listwise"])
    a = ap.parse_args()
    lw = a.mode == "listwise"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(Path(a.cache) / "fibsem_inputs.npz")
    arrays = (z["sem"], z["labels"], z["disagree"])
    meta = pd.read_csv(Path(a.cache) / "meta.csv")
    parts = {s: meta[meta.split == s].sort_values(["idx", "slot_idx"]) for s in ("train", "val", "test")}
    DS, bs = (ImageData, max(1, a.batch // 4)) if lw else (Data, a.batch)
    mk = lambda s, tr: torch.utils.data.DataLoader(DS(arrays, parts[s], tr), batch_size=bs, shuffle=tr,
                                                   num_workers=4, pin_memory=True)
    tr_dl, va_dl, te_dl = mk("train", True), mk("val", False), mk("test", False)

    model = build_model(a.init).to(dev)
    lr = a.lr or (1e-3 if a.init == "scratch" else 3e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=a.epochs * len(tr_dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    loss_fn = nn.CrossEntropyLoss() if lw else nn.BCEWithLogitsLoss(pos_weight=torch.tensor(3.0, device=dev))
    run = Path(a.out) / f"resnet18_{a.init}_{a.mode}_seed{a.seed}"
    run.mkdir(parents=True, exist_ok=True)
    best, hist = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in tr_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                loss = loss_fn(forward(model, x, lw), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y)
        vm = metrics(parts["val"], predict(model, va_dl, dev, lw))
        hist.append({"epoch": ep, "train_loss": tot / len(tr_dl.dataset), **{f"val_{k}": v for k, v in vm.items()}})
        print(f"ep {ep:2d} loss {hist[-1]['train_loss']:.3f} val auroc {vm['auroc']:.3f} "
              f"top1 {vm['proofread_top1']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if vm["auroc"] > best:
            best = vm["auroc"]
            torch.save(model.state_dict(), run / "best.pt")
    model.load_state_dict(torch.load(run / "best.pt", map_location=dev, weights_only=True))
    pt = predict(model, te_dl, dev, lw)
    tm = metrics(parts["test"], pt)
    parts["test"].assign(p_proofread=pt).to_csv(run / "test_predictions.csv", index=False)
    pd.DataFrame(hist).to_csv(run / "history.csv", index=False)
    best_ep = int(pd.DataFrame(hist).val_auroc.idxmax()) + 1
    json.dump({"init": a.init, "mode": a.mode, "seed": a.seed, "lr": lr, "epochs": a.epochs, "best_epoch": best_ep,
               "test": tm}, open(run / "result.json", "w"), indent=1)
    print(f"TEST ({a.init}, {a.mode}, best epoch {best_ep}): {json.dumps({k: round(v, 3) for k, v in tm.items()})}")


if __name__ == "__main__":
    main()
