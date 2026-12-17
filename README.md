# Segmentation Quality Assessment Without Ground Truth

Machine Learning for Microscopy Hackathon 2026, challenge 1.8 ([problem statement](docs/PROBLEM_STATEMENT.md)).
Team: Aman Bhardwaj, Yash Thakre, Tobias Pellkvist.

- **Final presentation:** [presentation/Machine Learning for Microscopy 2026.pdf](presentation/Machine%20Learning%20for%20Microscopy%202026.pdf)
- **Full report** (all methods, tables, environment): [presentation/REPORT.md](presentation/REPORT.md)
- **Submitted rankings:** [presentation/submissions/](presentation/submissions/)

## The challenge

Goals:
1. Assess segmentation quality automatically, without ground truth (GT).
2. Rank all the predictions provided for each tomogram or image.
3. Produce quality metrics and spatial maps that point to probably wrong outcomes or regions.
4. Give a strategy for deciding which datasets or regions an expert should review first.

| Dataset | Type | Size | GT examples |
|---|---|---|---|
| **CryoET** synaptic vesicles | 3D tomograms | 47 volumes, 8 predictions each | 5 |
| **Placenta** synchrotron CT (tissue) | 3D tomograms | 20 volumes, 10 predictions each | 2 |
| **FIB-SEM** lamella milling (4 classes) | 2D SEM images | 169 images, up to 4 labels each, one of them expert-proofread (`key.csv`) | – |

## Approach

The same pipeline handles 2D and 3D. GT is used only for training, never at inference.

![Process flow](presentation/figures/process_flow.png)

1. **Input:** a 3D volume with its 8 or 10 predicted labels, or a 2D SEM image with 4 label slots (A–D).
2. **GT-free features** for each candidate:
   - label shape: fragments, holes, roughness, sphericity;
   - image support: edges, contrast, how well intensity fits the label;
   - for FIB-SEM, the same features per class, agreement with the other slots, and each value relative to the image's other slots.
3. **Model:**
   - CryoET: Ridge regression on 45 features.
   - Placenta: XGBoost on 14 features.
   - FIB-SEM: XGBoost classifier for P(slot is the proofread label).
4. **Outputs, no GT needed:**
   - a ranking, best candidate first;
   - a risk score per prediction or image (1 − estimated Dice);
   - spatial risk maps: GT-free edge, appearance and morphology maps, plus a supervised U-Net (3D) or pixel XGBoost (FIB-SEM) error map.
5. **Expert review:**
   - a queue of volumes and images, sorted by risk and by how ambiguous the pick is;
   - the top-3 risk regions per volume, showing where to look first.

### How the quality score is computed (3D)

![Score computation](presentation/figures/slide_score_computation.png)

Candidates are compared only with the other candidates of the same volume:
1. Compute the 45 (CryoET) or 14 (placenta) GT-free features for each candidate.
2. z-score each feature within the volume: z = (x − volume mean) / volume std.
3. Map the z-scores to a quality score s. Ridge uses s = b + Σ wᵢzᵢ. XGBoost sums 200 small trees. Both are trained on the sample GT to predict Dice minus the volume mean.
4. Rank by s within the volume. The highest s is the best candidate.

## Results

All numbers are held out: leave-one-GT-volume-out for 3D; nested 5-fold CV grouped by scene for FIB-SEM.

### Prediction ranking (3D)

| Dataset | Selected method | Spearman with true Dice | Top-1 | Fully GT-free quality metric | Agreement (excluded) |
|---|---|---|---|---|---|
| CryoET (5 GT) | Ridge, 45 features | **0.88** | 3/5 | 0.41 | 0.82 |
| Placenta (2 GT) | XGBoost, 14 features | **0.69** (only 2 GT volumes, fragile) | 1/2 | 0.17 | 0.57 |

Alternatives on CryoET: XGBoost ranker 0.87, U-Net error model 0.63, Isolation Forest 0.19. Agreement between candidates is shown only for reference and is not used. The organizers noted that the 3D candidates are degraded copies of one GT, so combining them approximates the GT.

![Ranking results](presentation/figures/slide_1_ranking.png)

### Proofread classifier (FIB-SEM)

- XGBoost on shape + agreement features ranks the proofread label first in **79%** of images. Chance is 25%, and the GT-free quality metric also gets 25%.
- Nested 5-fold CV is grouped by scene (52 groups), so near-duplicate images never end up in both training and test folds.
- The proofread labels have less class-4 (trench) area and smoother boundaries than the model outputs.

![FIB-SEM results](presentation/figures/slide_2_fibsem.png)

### Risk and expert review

- **Risk = 1 − estimated Dice.**
  - CryoET: Spearman 0.75 with the true error; AUROC 0.93 for flagging below-median predictions.
  - FIB-SEM: per image, AUROC 0.72 for flagging a wrong top-1 pick.
- **Review queue sorted by risk.** The top-3 boxes per volume cover 3% of the volume and hold 29% (GT-free map) to 40% (U-Net map) of the CryoET errors.
- **What marks a risky region:**
  - a label boundary on a flat image region;
  - intensity that contradicts the label;
  - implausible objects.
- **Pixel AUROC near boundaries:** CryoET GT-free map 0.69, CryoET U-Net map 0.98, FIB-SEM pixel XGBoost 0.80.

![Risk results](presentation/figures/slide_3_risk.png)

## Limitations and future work

**Limitations**
- Little training data. With 5 and 2 GT volumes the 3D numbers are noisy, especially for placenta.
- No domain knowledge was built in.
- The datasets are very different from each other.
- The 3D rankers train on the sample GT. The organizers explicitly allowed supervised training only for FIB-SEM. Without GT, the best agreement-free method is the quality metric (CryoET 0.41, placenta close to chance).
- Placenta risk scores and placenta appearance and morphology maps are not yet better than chance.

**Future work**
- Generalize the approach across datasets.
- Generalize across 3D and 2D images.

## Repository map

| What | Where |
|---|---|
| Final presentation, report, figures, scripts that make the figures | [presentation/](presentation/) (`make_flow_diagram.py`, `make_score_figure.py`, `make_slide_figures.py`) |
| Selected rankings (one `file` column, best first per volume/image) | [presentation/submissions/](presentation/submissions/) |
| Rankings of every method, tables, models, logs | [presentation/results/](presentation/results/) |
| Final sweep code (features, models, maps, plots; 2D and 3D) | [experiments/final_sweep/](experiments/final_sweep/) |
| Earlier team approaches (calibrated score Q, CRF-QA, Isolation Forest, review dashboard) | `src/`, `app/`, [docs/](docs/) ([ML_Report.md](docs/ML_Report.md), [REVIEW_STAGE.md](docs/REVIEW_STAGE.md), [CRFQA_README.md](docs/CRFQA_README.md), [isolation_forest_pipeline.md](docs/isolation_forest_pipeline.md)) |

## Reproducing

Data layout: `data/cryoet/` and `data/placenta/` with `image/`, `segmentations/` and `sample_groundtruth/`; `data/fibsem/` with `data.csv`, `key.csv` and the images. The final sweep ran on the TU Wien JupyterHub server (40 CPU cores, 32 GB, Tesla T4). Details are in [REPORT.md §1](presentation/REPORT.md).

```bash
cd experiments/final_sweep
python fs_features3d.py features --dataset cryoet   --root ../../data/cryoet   --workers 8
python fs_features3d.py features --dataset placenta --root ../../data/placenta --workers 2
python fs_unet.py lovo  --dataset cryoet --root ../../data/cryoet    # U-Net error model (GPU)
python fs_unet.py final --dataset cryoet --root ../../data/cryoet
python fs_eval3d.py --dataset cryoet                            # also --dataset placenta
python fs_fibsem.py features --root ../../data/fibsem --workers 8
python fs_fibsem.py classify --root ../../data/fibsem
python fs_fibsem.py apply    --root <test-set> --model-dir out/fibsem   # held-back FIB-SEM images
python fs_plots.py
```

The exact job chains used are `run_3d_features.sh`, `run_3d_unet.sh` and `run_cpu4.sh`. Dependencies are listed in `pyproject.toml` and `requirements.txt`.
