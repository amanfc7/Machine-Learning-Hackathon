#!/usr/bin/env python3
"""
FIB-SEM: rank the 4 label slots of an image by the probability that each one is the
expert-proofread label. Final method for FIB-SEM, from
experiments/proofread_classifier/ (REPORT.md: XGBoost on 18 label-only features).

Features per slot (no GT): the 9 label-only terms written by fibsem_submission.py
(terms_fibsem.csv), plus each term standardised within its image across the 4 slots
(rel_*). Training target: 1 for the proofread slot (key.csv), else 0. At inference
only the labels of the new images are needed.

  fit    train on all images with a key -> model file
  apply  rank a NEW set (e.g. the held-back test images) with the saved model; no key
  oof    held-out ranking of the training set itself: 5-fold CV grouped by scene, where a
         scene is a connected component of images with 16x-thumbnail correlation > 0.8
         (near-duplicate images otherwise leak across folds); prints the metrics

Usage:
  python src/fibsem_submission.py --data data/fibsem/data.csv --root data/fibsem          # terms
  python src/fibsem_proofread_classifier.py fit --terms results/gtfree/fibsem/terms_fibsem.csv
  python src/fibsem_proofread_classifier.py oof --terms results/gtfree/fibsem/terms_fibsem.csv
  # held-back test set
  python src/fibsem_submission.py --data <test>/data.csv --root <test> --out results/gtfree/fibsem_test
  python src/fibsem_proofread_classifier.py apply --terms results/gtfree/fibsem_test/terms_fibsem.csv
Model: models/fibsem_xgb_proofread.json (trained on all 169 released images).
Outputs in results/fibsem_classifier/ (submission_fibsem_rankings*.csv, scores)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

TERMS = ["agreement", "fg_frac", "lone_frac", "lone_blob_share", "lone_blobs_mpx",
         "boundary_density", "roughness", "frag_mpx", "holes_mpx"]
FEATS = TERMS + [f"rel_{c}" for c in TERMS]


def model():  # hyperparameters as fixed in experiments/proofread_classifier/baseline.py
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0,
                         scale_pos_weight=3.0, eval_metric="logloss", random_state=0, n_jobs=4)


def features(terms_csv):
    t = pd.read_csv(terms_csv)
    t[TERMS] = t[TERMS].fillna(0)
    for c in TERMS:  # relative to the other slots of the same image
        g = t.groupby("image_id")[c]
        t[f"rel_{c}"] = (t[c] - g.transform("mean")) / g.transform("std").replace(0, 1)
    return t


def add_target(t, key_csv):
    key = pd.read_csv(key_csv).set_index("image_id")
    t["is_proof"] = [int(key.loc[i, s] == "proofread") for i, s in zip(t.image_id, t.slot)]
    return t


def scene_groups(data_csv, root, thr=0.8):
    d = pd.read_csv(data_csv)
    X = []
    for p in d.image:
        im = np.squeeze(tifffile.imread(Path(root) / p)).astype(np.float32)
        H, W = im.shape[0] // 16 * 16, im.shape[1] // 16 * 16
        th = im[:H, :W].reshape(H // 16, 16, W // 16, 16).mean((1, 3)).ravel()
        X.append((th - th.mean()) / (th.std() + 1e-6))
    X = np.array(X)
    return dict(zip(d.image_id, connected_components(X @ X.T / X.shape[1] > thr)[1]))


def write_ranking(t, p, out, name):
    r = t.assign(p_proofread=p)
    r["rank"] = r.groupby("image_id").p_proofread.rank(ascending=False, method="first").astype(int)
    r = r.sort_values(["image_id", "rank"])
    r[["file"]].to_csv(out / f"submission_fibsem_rankings{name}.csv", index=False)
    r[["image_id", "slot", "file", "p_proofread", "rank"] + (["is_proof"] if "is_proof" in r else [])].to_csv(
        out / f"scores_fibsem{name}.csv", index=False)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("step", choices=["fit", "apply", "oof"])
    ap.add_argument("--terms", required=True, help="terms_fibsem.csv from fibsem_submission.py")
    ap.add_argument("--key", default="data/fibsem/key.csv")
    ap.add_argument("--data", default="data/fibsem/data.csv", help="oof: data.csv for the scene grouping")
    ap.add_argument("--root", default="data/fibsem")
    ap.add_argument("--out", default="results/fibsem_classifier")
    ap.add_argument("--model", default="models/fibsem_xgb_proofread.json", help="fit: where to save; apply: model to load")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = features(a.terms)
    if a.step == "fit":
        t = add_target(t, a.key)
        m = model().fit(t[FEATS], t.is_proof)
        Path(a.model).parent.mkdir(parents=True, exist_ok=True)
        m.save_model(a.model)
        print(f"Trained on {t.image_id.nunique()} images -> {a.model}")
    elif a.step == "apply":
        m = model()
        m.load_model(a.model)
        write_ranking(t, m.predict_proba(t[FEATS])[:, 1], out, "_applied")
        print(f"Ranked {t.image_id.nunique()} images -> {out / 'submission_fibsem_rankings_applied.csv'}")
    else:
        t = add_target(t, a.key)
        g = t.image_id.map(scene_groups(a.data, a.root)).values
        p = np.zeros(len(t))
        for tr, te in GroupKFold(5).split(t, groups=g):
            p[te] = model().fit(t.iloc[tr][FEATS], t.iloc[tr].is_proof).predict_proba(t.iloc[te][FEATS])[:, 1]
        r = write_ranking(t, p, out, "_oof")
        ranks = r[r.is_proof == 1]["rank"].values
        res = {"images": int(t.image_id.nunique()), "scene_groups": int(len(set(g))),
               "proofread_top1": float(np.mean(ranks == 1)), "proofread_mean_rank": float(ranks.mean()),
               "mrr": float(np.mean(1 / ranks))}
        json.dump(res, open(out / "oof_metrics.json", "w"), indent=1)
        print(f"Held-out (5-fold CV over {res['scene_groups']} scenes): proofread top-1 {res['proofread_top1']:.3f}, "
              f"mean rank {res['proofread_mean_rank']:.2f}, MRR {res['mrr']:.3f}")


if __name__ == "__main__":
    main()
