# Experiment report: identifying the proofread FIB-SEM label

**Date:** 2026-12-17  **Status:** done.

## Summary

Each FIB-SEM image comes with 4 candidate labels. Exactly one is the expert-proofread label; the other three come from models. A small **XGBoost classifier on 18 label-only features** finds the proofread label as its top pick in **84% of images**, measured with 5-fold cross-validation grouped by scene. Chance is 25%.

| Method | Top-1, fixed test split (34 images) | Top-1, 5-fold CV by scene (169 images) | AUROC (CV) |
|---|---|---|---|
| **XGBoost, label features** | **0.85** | **0.84** | **0.93** |
| Gradient boosting, label features | 0.74 | 0.80 | 0.90 |
| Logistic regression, label features | 0.53 | 0.62 | 0.82 |
| Rule: smoothest label (no training) | 0.41 | 0.43 | 0.58 |
| Shortcut: always slot A (reference only) | 0.35 | 0.35 | 0.57 |
| Chance | 0.25 | 0.25 | 0.50 |

The proofread label differs from the model labels mainly because, compared with the other three labels of the same image, it is **smoother, has less foreground and has fewer small fragments**.

---

## 1. Task

- **Data:** FIB-SEM dataset 3: 169 images, 4 label slots (A–D) each. `key.csv` gives each slot's source: `proofread` or `model_1` to `model_3`.
- **Goal:** for every label, predict whether it is the proofread one. Then, per image, pick the slot with the highest predicted probability.
- **Supervision:** the classifier is trained on `key.csv`. The challenge releases it as the answer key, and a separate set of 169 test images is held back. At inference time the model needs only the image and the 4 labels.

## 2. Data checks before modelling

| Check | Finding | Consequence |
|---|---|---|
| Do the 4 slots of an image use different image files? | No. All 4 slots point to byte-identical SEM images (MD5 match, 169 of 169). | The image itself cannot leak which slot is proofread. |
| Near-duplicate images | 39 image pairs have thumbnail correlation > 0.9, and 36 of those pairs are in different batches. | A split by batch would leak. The split groups images into **scenes** instead: connected components of correlation > 0.9, giving 145 scenes. |
| Slot imbalance | The proofread label is in slot A in 59 images, D in 41, B in 35 and C in 34. | Always guessing A gives 35% top-1. The slot letter is never used as a feature, and "always A" is reported as a shortcut reference. |

## 3. Split

The split is grouped by scene, seed 0, and is made in `prepare.py`:

| Split | Images | Scenes | Labels | Proofread |
|---|---|---|---|---|
| train | 118 | 107 | 472 | 118 |
| val | 17 | 12 | 68 | 17 |
| test | 34 | 26 | 136 | 34 |

- The tree models train on train + val and are evaluated once on test.
- Because 34 test images give a noisy estimate (one image = 2.9 points of top-1), all tree models are also evaluated with **5-fold GroupKFold by scene over all 169 images**.
- All hyperparameters were fixed before evaluation. None was tuned on the test set.

## 4. Features

The 9 base features are computed per label from the labels alone, with no ground truth (`src/fibsem_submission.py`):

| Feature | Definition |
|---|---|
| `agreement` | mean macro Dice (classes ≠ 0) against the other 3 slots |
| `fg_frac` | share of non-background pixels |
| `lone_frac` | share of pixels where this slot alone differs from the other three, which agree with each other |
| `lone_blob_share` | share of those lone-dissent pixels that lie in blobs of ≥ 50 px |
| `lone_blobs_mpx` | number of such blobs per megapixel |
| `boundary_density` | share of pixels with a 4-neighbour of a different class |
| `roughness` | pixels changed by a 3×3 opening + closing per class, divided by labelled pixels |
| `frag_mpx` | components < 50 px (any class) per megapixel |
| `holes_mpx` | enclosed holes < 50 px (any class) per megapixel |

Each base feature also gets a **relative** copy, `rel_*`: the value standardised within its image across the 4 slots. That gives 18 features in total.

## 5. Models

| Model | Configuration |
|---|---|
| Logistic regression | StandardScaler + L2 regularisation, C = 1 |
| Gradient boosting (scikit-learn) | 200 trees, depth 2, learning rate 0.05, subsample 0.8 |
| XGBoost 3.2 | 300 trees, depth 3, learning rate 0.05, subsample 0.8, colsample 0.8, min_child_weight 2, λ = 1, scale_pos_weight 3 |

## 6. Metrics

| Metric | Meaning |
|---|---|
| **proofread top-1** | Within each image, is the slot with the highest score the proofread one? This is the main metric. Chance = 0.25. |
| proofread mean rank | Rank of the proofread slot among the 4 (1 = best, chance = 2.5) |
| MRR | Mean of 1 / rank |
| AUROC | Over all labels: separation of proofread from model labels |
| acc@0.5 | Label-level accuracy at threshold 0.5. With 3 negatives per positive, it is weak on its own. |

## 7. Results

### 7.1 Fixed test split (34 images)

| Method | Top-1 | Mean rank | MRR | AUROC | acc@0.5 |
|---|---|---|---|---|---|
| **XGBoost** | **0.853** | **1.18** | **0.922** | **0.923** | 0.846 |
| Gradient boosting | 0.735 | 1.35 | 0.855 | 0.879 | 0.846 |
| Logistic regression | 0.529 | 1.68 | 0.738 | 0.810 | 0.779 |
| Smoothest label (rule) | 0.412 | 2.03 | 0.640 | 0.592 | 0.750 |
| Always slot A (shortcut) | 0.353 | 1.65 | 0.676 | 0.569 | 0.676 |

XGBoost puts the proofread label 1st in 29 images, 2nd in 4 and 3rd in 1. It never ranks it last.

### 7.2 5-fold CV grouped by scene (169 images)

| Method | Top-1 | Mean rank | MRR | AUROC | acc@0.5 |
|---|---|---|---|---|---|
| **XGBoost** | **0.840** | **1.21** | **0.913** | **0.931** | 0.867 |
| Gradient boosting | 0.805 | 1.28 | 0.890 | 0.898 | 0.842 |
| Logistic regression | 0.615 | 1.58 | 0.780 | 0.815 | 0.820 |
| Smoothest label (rule) | 0.426 | 1.93 | 0.661 | 0.582 | 0.750 |
| Always slot A (shortcut) | 0.349 | 1.65 | 0.675 | 0.566 | 0.675 |

The CV results agree with the fixed split, so the XGBoost number is not a lucky split.

### 7.3 What the model uses

XGBoost feature importance (gain share), fixed split:

| Rank | Feature | Importance |
|---|---|---|
| 1 | `rel_roughness` | 0.103 |
| 2 | `rel_fg_frac` | 0.101 |
| 3 | `lone_blob_share` | 0.071 |
| 4 | `frag_mpx` | 0.071 |
| 5 | `rel_lone_blob_share` | 0.068 |
| 6 | `rel_frag_mpx` | 0.057 |
| 7 | `rel_boundary_density` | 0.057 |
| 8 | `lone_frac` | 0.055 |

- **Comparisons with the other slots matter most.** The two top features are relative, so the useful question is "is this the smoothest or emptiest of the four?", not an absolute value.
- **Simple per-feature analysis points the same way** (within-image Spearman with "is proofread", from the calibrated-score analysis in `docs/changelog-gtfree.md`). The proofread label tends to have:
  - lower roughness (ρ = −0.29)
  - lower foreground fraction (ρ = −0.30)
  - fewer fragments (ρ = −0.21)

  That fits proofreaders removing speckle and over-segmentation.
- **Single features are weak; combinations are strong.** The best single rule reaches 0.43. The non-linear combination reaches 0.84.

## 8. Limitations

- **Small sample.** 169 images. The CV top-1 has a standard error of about ±0.03; the fixed split about ±0.06.
- **One proofreader style.** The features capture how this proofreader corrected these three models: smoothing, removing fragments, trimming foreground. On the held-back test set, or with different models, that may not transfer.
- **Not checked yet:** calibration of the probabilities, and per-model confusion (which model is mistaken for proofread most often).
- **Scene clustering uses one threshold** (correlation 0.9 on 32×-downsampled thumbnails). A stricter grouping could lower the CV estimate a little.

## 9. Reproduce

The server folder `~/exp_proofread_clf/` holds this experiment. It reads the FIB-SEM data from `~/hackathon/data/fibsem` and does not modify it.

```bash
python src/fibsem_submission.py --data data/fibsem/data.csv --root data/fibsem   # repo root: writes terms_fibsem.csv
cd ~/exp_proofread_clf
python prepare.py --root ~/hackathon/data/fibsem --out cache                      # inputs + scene-grouped split
python baseline.py --terms ~/hackathon/results/gtfree/fibsem/terms_fibsem.csv      # tree models + references
```

| File (server: `~/exp_proofread_clf/`) | Content |
|---|---|
| `cache/meta.csv` | one row per label: image, slot, scene, split, is_proof |
| `runs/baselines/results.json` | all metrics, fixed split and CV |
| `runs/baselines/test_predictions_*.csv` | per-label test probabilities per model |
| `runs/baselines/xgboost_feature_importance.csv` | feature importances |

Code is in this folder: `prepare.py`, `baseline.py` and `metrics.py`. The features come from `src/fibsem_submission.py`. `metrics.py` holds the shared metric code.

## 10. Next steps (if continued)

1. Fit XGBoost on all 169 images and score the held-back test set. Write the submission with each image's slots ordered by predicted probability.
2. Repeat the scene-grouped CV with several seeds and split assignments to get a confidence interval.
3. Check which model label gets confused with the proofread label, and whether the errors concentrate in particular scenes.
