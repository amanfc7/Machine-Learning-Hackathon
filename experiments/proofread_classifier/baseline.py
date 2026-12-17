#!/usr/bin/env python3
"""
Experiment: classify whether a FIB-SEM label is the proofread one.
Step 2: baselines on the same split as the CNN.

  slot prior            always pick slot A (proofread is in A for 35% of images); shows the
                        shortcut the CNN must not use, so it is a reference, not a method
  lowest roughness      rule from the calibrated score analysis (no training)
  logistic / gboost /   small classifiers on the label-only terms from fibsem_submission.py
  xgboost               (terms_fibsem.csv), raw and standardised within each image

Reported twice: on the fixed scene-grouped test split (34 images, same as the
CNN), and as 5-fold cross-validation grouped by scene over all 169 images
(less noisy). Hyperparameters are fixed up front, not tuned on test.

Usage: python baseline.py --terms ~/hackathon/results/gtfree/fibsem/terms_fibsem.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_cnn import metrics

TERMS = ["agreement", "fg_frac", "lone_frac", "lone_blob_share", "lone_blobs_mpx",
         "boundary_density", "roughness", "frag_mpx", "holes_mpx"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms", required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="runs/baselines")
    a = ap.parse_args()
    meta = pd.read_csv(Path(a.cache) / "meta.csv")
    t = pd.read_csv(Path(a.terms).expanduser())[["image_id", "slot"] + TERMS]
    df = meta.merge(t, on=["image_id", "slot"], how="left")
    df[TERMS] = df[TERMS].fillna(0)
    for c in TERMS:  # within-image standardised copies (relative to the other slots)
        g = df.groupby("image_id")[c]
        df[f"rel_{c}"] = (df[c] - g.transform("mean")) / g.transform("std").replace(0, 1)
    feats = TERMS + [f"rel_{c}" for c in TERMS]
    tr, te = df[df.split.isin(["train", "val"])], df[df.split == "test"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {"slot prior (always A; shortcut reference)": metrics(te, (te.slot == "A").astype(float).values),
           "lowest roughness (rule, no training)": metrics(te, -te.roughness.values)}
    models = {
        "logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
        "gradient boosting": lambda: GradientBoostingClassifier(n_estimators=200, max_depth=2, learning_rate=0.05,
                                                                subsample=0.8, random_state=0),
        "xgboost": lambda: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                         colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0,
                                         scale_pos_weight=3.0, eval_metric="logloss", random_state=0, n_jobs=4),
    }
    for name, make in models.items():
        m = make().fit(tr[feats], tr.is_proof)
        p = m.predict_proba(te[feats])[:, 1]
        res[name] = metrics(te, p)
        te.assign(p_proofread=p).to_csv(out / f"test_predictions_{name.replace(' ', '_')}.csv", index=False)
        if name == "xgboost":
            imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False)
            imp.to_csv(out / "xgboost_feature_importance.csv")
    cv = {}
    for name, make in models.items():
        p = np.zeros(len(df))
        for tri, tei in GroupKFold(n_splits=5).split(df, groups=df.scene):
            p[tei] = make().fit(df.iloc[tri][feats], df.iloc[tri].is_proof).predict_proba(df.iloc[tei][feats])[:, 1]
        cv[name] = metrics(df, p)
    cv["lowest roughness (rule, no training)"] = metrics(df, -df.roughness.values)
    cv["slot prior (always A; shortcut reference)"] = metrics(df, (df.slot == "A").astype(float).values)
    json.dump({"fixed_test_split": res, "cv5_grouped_by_scene": cv}, open(out / "results.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print("== Fixed test split (34 images)")
    print(pd.DataFrame(res).T.round(3).to_string())
    print("\n== 5-fold CV grouped by scene (169 images)")
    print(pd.DataFrame(cv).T.round(3).to_string())
    print("\nTop XGBoost features (fixed split):")
    print(imp.head(8).round(3).to_string())


if __name__ == "__main__":
    main()
