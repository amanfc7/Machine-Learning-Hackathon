# Review stage: error maps, risk queue and review regions for any method

Branch `error-maps-and-triage` is based on `work/after-pull-changes-2026-12-16` (CRF-QA). It adds a review stage that reuses CRF-QA's triage building blocks: top-K disjoint regions from a heatmap, ROC and capture curves, and the dashboard. The difference is that the scores and error maps come from an **external method**. Here that method is the learned scorer plus the error model from branch `agreement-baselines`.

This covers challenge objectives 3 and 4: spatial maps of likely errors, and a strategy for prioritising expert review.

## Usage

```
python -m src.review.triage_review run      --dataset cryoet --data-dir data/cryoet \
    --scores scores.csv --maps errormaps/ --out results/review/cryoet
python -m src.review.triage_review validate --dataset cryoet --data-dir data/cryoet \
    --maps errormaps/ --out results/review/cryoet
streamlit run app/dashboard.py        # results directory: results/review/cryoet, data directory: data/cryoet
```

- **`run` reads no ground truth (GT).** Its inputs:
  - `--scores`: a CSV with columns `volume`, `file`, `score` (higher is better), and optionally `est_dice` and `map`.
  - `--maps`: a directory of `errormap_*.tif` files (uint8, probability that the label is wrong), at least for each volume's top-ranked candidate.

  It writes:
  - `candidate_rankings.csv`
  - `submission_<ds>_rankings.csv`
  - `triage_queue.csv`
  - `error_maps/<vol>_heatmap.tif`
  - `evaluation_summary.json`

  These are the same file names the dashboard already reads for CRF-QA results.
- **`validate` reads the GT** (`sample_groundtruth/` or FIB-SEM `key.csv`) and checks the run's outputs. Nothing it computes goes back into `run`. It writes `validation_per_volume.csv`, `localization_metrics.csv` and `validation_summary.json`, and adds `dice` and `true_dice_selected` columns for display.
- **The dashboard** ([app/dashboard.py](../app/dashboard.py)) now works for any 3D dataset with the `image/`, `segmentations/`, `sample_groundtruth/` layout. It handles both CRF-QA and review-stage results, and heatmaps that were exported downsampled.

## Strategy, fixed before validation

1. **Pick:** the top-ranked candidate of each volume.
2. **Risk:** `1 − estimated Dice of the pick`, i.e. the expected share of the accepted label that is wrong. Volumes are reviewed in order of decreasing risk.
3. **Where to look:** within a volume, the reviewer starts at the top-3 disjoint regions of the error map. The region size depends on how the errors look in each dataset:

   | Dataset | Region size | Why |
   |---|---|---|
   | CryoET | 64³ | errors are compact |
   | Placenta | 128³ | errors are widespread |
   | FIB-SEM | 128×128 | errors are thin bands; the map matters more than the boxes |

## Validation design

All validated numbers come from held-out models only. GT volumes are ranked with a scorer fitted without that volume (`score_oof`) and mapped with that volume's leave-one-out error model. FIB-SEM images use the cross-validation fold model that never saw the image's scene.

| Level | Measure | Baselines |
|---|---|---|
| Ranking | Spearman, Kendall, top-1, regret, NDCG within a volume | random |
| Error map | AUROC over the whole volume **and within 3 voxels of any candidate's boundary**, average precision in that band, share of errors in the top 5% of voxels | random map; disagreement between candidates (needs the other candidates) |
| Risk | Spearman of risk with the true error of the pick; review curve (share of all error found after reviewing k volumes) vs random and perfect order; estimated vs true Dice across volumes | random order, perfect order |
| Regions | share of the pick's errors inside the top-3 regions vs their share of the volume | – |

## Results (17 Dec 2026)

Medians over volumes for the maps, means for everything else. There are 5 CryoET and 2 placenta GT volumes, so expect noise of about ±0.03 or more on the 3D numbers.

**Ranking**

| | CryoET (5) | Placenta (2) | FIB-SEM (169) |
|---|---|---|---|
| Spearman | 0.83 | 0.95 | 0.47 |
| Top-1 / regret | 0.0 / 0.011 | 1.0 / 0.000 | 0.30 / 0.018 |

**Error maps of the pick, average precision within the boundary band**

| Map | CryoET | Placenta | FIB-SEM |
|---|---|---|---|
| Error model | 0.93 | **0.69** | 0.29 |
| Disagreement between candidates | **0.95** | 0.59 | **0.68** |
| Random | 0.05 | 0.14 | 0.08 |

**Error maps, AUROC within the boundary band**

| Map | CryoET | Placenta | FIB-SEM |
|---|---|---|---|
| Error model | 0.99 | **0.94** | 0.84 |
| Disagreement between candidates | 1.00 | 0.88 | **0.97** |

**Top-3 regions**

| | CryoET | Placenta | FIB-SEM |
|---|---|---|---|
| Share of the pick's errors inside them | 41% | 8% | 34% |
| Share of the volume they cover | 2.9% | 4.7% | 3.1% |

**Risk**

| | CryoET (5) | FIB-SEM (169) |
|---|---|---|
| Spearman of risk with the true error of the pick | 0.70 | −0.01 |
| Review curve: ours / random / perfect order | – | 0.57 / 0.50 / 0.87 |

Placenta has only 2 GT volumes, too few to compute a risk correlation.

**Estimated vs true Dice across volumes:** Spearman 0.52 (CryoET), 0.76 (placenta), 0.50 (FIB-SEM).

## What this shows

- **The error model localises errors from the image and the single label alone.** On placenta it beats candidate disagreement (average precision 0.69 vs 0.59), and on CryoET it nearly matches it. On FIB-SEM disagreement is much better. There the candidates are independent models with thin boundary shifts, and the error model only has 169 images to learn from.
- **The review regions work where errors are compact:** CryoET (41% of the errors in 3% of the volume) and FIB-SEM (34% in 3%). On placenta the errors are widespread (14% of voxels near boundaries are wrong), so a few boxes catch little. There the whole-volume map is the better review tool.
- **Risk ordering between volumes is not yet reliable.** On FIB-SEM, where 169 images make it measurable, ordering by estimated error of the pick is close to random (Spearman −0.01, review curve 0.57 vs 0.50). The estimated Dice ranks candidates *within* an image better than it compares quality *across* images. The CryoET value (0.70 over 5 volumes) is too small a sample to trust.
