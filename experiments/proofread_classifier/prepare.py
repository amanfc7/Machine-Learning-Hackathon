#!/usr/bin/env python3
"""
Experiment: classify whether a FIB-SEM label is the proofread one.
Step 1: cache inputs and make a scene-grouped train/val/test split.

Per image (all 4 slots share the identical SEM image; checked by MD5):
  sem       uint8 (H/2, W/2)     SEM image, 1st-99th percentile rescaled
  labels    uint8 (4, H/2, W/2)  class map per slot (nearest-neighbour 2x subsample)
  disagree  uint8 (4, H/2, W/2)  number of OTHER slots whose class differs, at full
                                 resolution, then 2x2-averaged and scaled to 0..255
Split: images are grouped into scenes (connected components of thumbnail
correlation > 0.9, because near-duplicates cross batch boundaries), and scenes
are assigned to train / val / test (70 / 10 / 20 % of images, seed 0).

Usage: python prepare.py --root ~/hackathon/data/fibsem --out cache
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
import tifffile

SLOTS = "ABCD"


def read_label(p):
    a = np.squeeze(tifffile.imread(p))
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        raise ValueError(f"{p}: RGB label, expected class indices")
    return a.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="cache")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root, out = Path(a.root).expanduser(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(root / "data.csv")
    key = pd.read_csv(root / "key.csv").set_index("image_id")

    sems, labs, dis, thumbs = [], [], [], []
    for n, r in enumerate(data.itertuples(index=False), 1):
        im = np.squeeze(tifffile.imread(root / r.image)).astype(np.float32)
        im = im if im.ndim == 2 else im[..., 0]
        lo, hi = np.percentile(im, (1, 99))
        im = np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1)
        sems.append((im[::2, ::2] * 255).astype(np.uint8))
        t = im[::32, ::32]
        thumbs.append(((t - t.mean()) / (t.std() + 1e-6)).ravel())
        L = np.stack([read_label(root / getattr(r, f"label_{s}")) for s in SLOTS])
        labs.append(L[:, ::2, ::2])
        d = np.stack([(np.delete(L, k, 0) != L[k]).sum(0) for k in range(4)]).astype(np.float32)  # 0..3
        H, W = d.shape[1] // 2 * 2, d.shape[2] // 2 * 2
        d = d[:, :H, :W].reshape(4, H // 2, 2, W // 2, 2).mean((2, 4)) / 3.0
        dis.append((d * 255).astype(np.uint8))
        if n % 25 == 0:
            print(f"  {n}/{len(data)}", flush=True)
    np.savez(out / "fibsem_inputs.npz", sem=np.stack(sems), labels=np.stack(labs), disagree=np.stack(dis))

    th = np.stack(thumbs)
    C = th @ th.T / th.shape[1]
    _, scene = cg.connected_components(sp.csr_matrix(C > 0.9))
    rng = np.random.default_rng(a.seed)
    scenes = rng.permutation(np.unique(scene))
    split, count = {}, 0
    for s in scenes:  # fill test, then val, then train, by image count
        frac = count / len(data)
        split[s] = "test" if frac < 0.2 else ("val" if frac < 0.3 else "train")
        count += int((scene == s).sum())
    rows = []
    for i, r in enumerate(data.itertuples(index=False)):
        for k, s in enumerate(SLOTS):
            p = Path(getattr(r, f"label_{s}"))
            rows.append({"idx": i, "slot_idx": k, "image_id": r.image_id, "slot": s,
                         "file": f"{p.parent.name}/{p.name}", "scene": int(scene[i]),
                         "split": split[scene[i]], "is_proof": int(key.loc[r.image_id, s] == "proofread")})
    meta = pd.DataFrame(rows)
    meta.to_csv(out / "meta.csv", index=False)
    print(meta.groupby("split").agg(images=("image_id", "nunique"), scenes=("scene", "nunique"),
                                    proofread=("is_proof", "sum")).to_string())
    print(f"saved {out}/fibsem_inputs.npz and meta.csv")


if __name__ == "__main__":
    sys.exit(main())
