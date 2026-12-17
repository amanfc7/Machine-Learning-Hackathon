#!/usr/bin/env python3
"""
Final sweep, 3D: supervised error model (2.5D U-Net from src/error_model.py), run on the
same folds and validated with the same code as every other 3D method.

  lovo   leave-one-GT-volume-out: train on the other GT volumes; for every candidate of
         the held-out volume write the estimated Dice (1 - sum p_err / 2|label|) and
         validate its error map with fs_common.map_validation (same band, ROIs, sampling).
  final  train on all GT volumes; estimated Dice for every candidate of every volume
         (in-sample for GT volumes; the evaluation uses the lovo numbers there).
  maps   error maps + ROIs for chosen candidates (CSV volume,label) with the final model.

Usage (remote, GPU):
  python fs_unet.py lovo  --dataset cryoet --root ~/hackathon/data/cryoet
  python fs_unet.py final --dataset cryoet --root ~/hackathon/data/cryoet
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import tifffile
import torch

import error_model as EM
import fs_common as C
from fs_features3d import PRESETS, gt_path, list_volumes, load_candidates, preview_slice

HP = dict(steps=3000, batch=32, crop=128, base=16, lr=2e-3, pos_weight=2.0)


def est_dice(pm, lab):
    return 1.0 - float(pm.astype(np.float32).sum()) / (2.0 * max(int(np.count_nonzero(lab)), 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["lovo", "final", "maps"])
    p.add_argument("--dataset", required=True, choices=PRESETS)
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="out")
    p.add_argument("--picks")
    a = p.parse_args()
    root = Path(a.root).expanduser()
    out = Path(a.out) / a.dataset / "unet"
    out.mkdir(parents=True, exist_ok=True)
    cfg = PRESETS[a.dataset]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hp = SimpleNamespace(**HP)
    t0 = time.time()
    gt_vols = sorted(v for v in list_volumes(root) if gt_path(root, v) is not None)
    if a.cmd in ("lovo", "final"):
        data = {v: EM.load_volume(root, v) for v in gt_vols}
    if a.cmd == "lovo":
        rows, mrows, rrows = [], [], []
        (out / "previews").mkdir(exist_ok=True)
        for fold, ho in enumerate(gt_vols):
            tf = time.time()
            print(f"== fold {fold + 1}/{len(gt_vols)}: hold out {ho}", flush=True)
            ck = out / f"unet_holdout_{ho}.pt"
            if ck.exists():        # resume: fold already trained
                model = EM.UNet(base=hp.base).to(dev)
                model.load_state_dict(torch.load(ck, map_location=dev))
                print("   loaded", ck, flush=True)
            else:
                model = EM.train([data[v] for v in gt_vols if v != ho], hp, seed=fold, dev=dev)
                torch.save(model.state_dict(), ck)
            v = data[ho]
            for k, (name, lab) in enumerate(v["preds"].items()):
                pm = EM.predict_volume(model, v["img"], lab, dev, batch=16).astype(np.float32)
                err = lab != v["gt"]
                td = C.dice(lab, v["gt"])
                rows.append({"volume": ho, "label": name, "unet_est_dice": est_dice(pm, lab), "true_dice": td})
                maps = {"unet": pm}
                rois = C.propose_rois(pm, 3, cfg["roi"])
                mv, rv = C.map_validation(maps, err, lab, rois, seed=k)
                mrows += [{"volume": ho, "label": name, "true_dice": td, **r} for r in mv]
                rrows.append({"volume": ho, "label": name, "true_dice": td, **rv, "rois": json.dumps(rois)})
                z = preview_slice(err, lab)
                np.savez_compressed(out / "previews" / f"{Path(name).stem}.npz", z=z,
                                    map_unet=(pm[z] * 255).astype(np.uint8), rois=json.dumps(rois))
            print(f"   fold done in {time.time() - tf:.0f}s", flush=True)
            del model
            torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(out / "scores_lovo.csv", index=False)
        pd.DataFrame(mrows).to_csv(out / "map_validation_unet.csv", index=False)
        pd.DataFrame(rrows).to_csv(out / "roi_validation_unet.csv", index=False)
    elif a.cmd == "final":
        ck = out / "unet_final.pt"
        if ck.exists():            # resume / reuse: final model already trained
            model = EM.UNet(base=hp.base).to(dev)
            model.load_state_dict(torch.load(ck, map_location=dev))
            print("   loaded", ck, flush=True)
        else:
            model = EM.train(list(data.values()), hp, seed=123, dev=dev)
            torch.save(model.state_dict(), ck)
        del data
        rows = []
        for i, vol in enumerate(list_volumes(root)):
            img = EM.normalize(tifffile.imread(next((root / "image").glob(f"{vol}.tif*"))))
            names, preds = load_candidates(root, vol)
            for name, lab in zip(names, preds):
                pm = EM.predict_volume(model, img, lab, dev, batch=16)
                rows.append({"volume": vol, "label": name, "unet_est_dice": est_dice(pm, lab),
                             "in_training": vol in gt_vols})
            print(f"  [{i + 1}] {vol} scored", flush=True)
        pd.DataFrame(rows).to_csv(out / "scores_final.csv", index=False)
    else:
        model = EM.UNet(base=hp.base).to(dev)
        model.load_state_dict(torch.load(out / "unet_final.pt", map_location=dev))
        (out / "previews_picks").mkdir(exist_ok=True)
        (out / "riskmaps").mkdir(exist_ok=True)
        res = []
        for vol, g in pd.read_csv(a.picks).groupby("volume"):
            img = EM.normalize(tifffile.imread(next((root / "image").glob(f"{vol}.tif*"))))
            for name in g.label:
                lab = tifffile.imread(root / "segmentations" / name) > 0
                pm = EM.predict_volume(model, img, lab, dev, batch=16).astype(np.float32)
                rois = C.propose_rois(pm, 3, cfg["roi"])
                sl = tuple(slice(None, None, cfg["map_ds"]) for _ in range(3))
                tifffile.imwrite(out / "riskmaps" / f"unetmap_{Path(name).stem}.tif",
                                 (pm[sl] * 255).astype(np.uint8), compression="zlib")
                z = (rois[0]["start"][0] + rois[0]["end"][0]) // 2 if rois else lab.shape[0] // 2
                np.savez_compressed(out / "previews_picks" / f"{Path(name).stem}.npz", z=z,
                                    image=img[z].astype(np.float16), label=lab[z],
                                    map_unet=(pm[z] * 255).astype(np.uint8), rois=json.dumps(rois))
                res.append({"volume": vol, "label": name, "unet_mean_risk": float(pm.mean()), "unet_rois": json.dumps(rois)})
            print(f"  maps {vol}", flush=True)
        pd.DataFrame(res).to_csv(out / "review_regions_unet.csv", index=False)
    C.dump(C.environment({"step": f"unet_{a.cmd}", "dataset": a.dataset, "hyperparameters": HP,
                          "device": str(dev), "wall_s": time.time() - t0}), out / f"env_unet_{a.cmd}.json")
    print(f"done {a.cmd} {a.dataset} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
