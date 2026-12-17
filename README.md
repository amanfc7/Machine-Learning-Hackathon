# Segmentation Quality Assessment Without Ground Truth

Machine Learning for Microscopy Hackathon 2026, challenge 1.8 ([problem statement](docs/PROBLEM_STATEMENT.md)).

**Task:** for each image or volume, rank the candidate segmentations by quality, show where each is probably wrong, and say what an expert should review first, all without ground truth (GT) at inference time.

Datasets:
- **CryoET** synaptic vesicles: 47 volumes, 8 candidates each, GT for 5.
- **Placenta** synchrotron CT: 20 volumes, 10 candidates each, GT for 2.
- **FIB-SEM** lamella milling: 169 images, 4 labels each, one of which is the expert-proofread label (`key.csv`). A further 169 images are held back for judging.

This branch merges all of the team's work. Five approaches were built, and the best one was **selected per dataset by held-out validation**. The others are kept, documented and compared below.

## 1. Selected approach per dataset and objective

| Objective | Dataset | Selected method | Held-out result | Best alternative |
|---|---|---|---|---|
| Ranking | CryoET | **Q**: equal-weight sum of agreement, edge and appearance terms. GT decides only each term's sign | Spearman **0.867**, top-1 3/5, regret 0.005 | learned scorer + error model, no agreement: 0.81–0.83 |
| Ranking | Placenta | **Learned scorer + error model** (no agreement) | Spearman **0.80–0.95**, top-1 1–2 of 2 | agreement 0.756, Q 0.640 |
| Ranking | FIB-SEM | **Proofread classifier**: XGBoost on 18 label-only features (roughness, foreground share, fragments, holes, lone dissent, agreement; each also relative to the image's other slots), trained on `key.csv` | proofread label ranked 1st **72%** (chance 25%), mean rank 1.41, with conservative scene grouping; 84–86% with the report's looser grouping | Q 37.9%, error model 30.2%, agreement 27.2% |
| Error maps | all | **Error model**: per-pixel probability that the label is wrong, from image + label | average precision near boundaries 0.93 / 0.69 / 0.29 (CryoET / placenta / FIB-SEM) | candidate disagreement 0.95 / 0.59 / 0.68 |
| Review strategy | all | **Review stage + dashboard**: risk queue, top-3 regions per volume | top-3 regions hold 41% / 8% / 34% of the errors in about 3% of the volume | – |

All numbers are held out: leave-one-volume-out for 3D; for FIB-SEM, grouped cross-validation by acquisition batch (Q) or by scene (error model). With 5 and 2 GT volumes, expect noise of at least ±0.03 on the 3D numbers. Full tables are in [docs/REVIEW_STAGE.md](docs/REVIEW_STAGE.md), [docs/changelog-gtfree.md](docs/changelog-gtfree.md) and [docs/agreement-baselines.md](docs/agreement-baselines.md).

**Submission files** are in [submissions/](submissions/). Each has a single `file` column, best first within each volume.
- `submission_cryoet_rankings.csv` (Q)
- `submission_placenta_rankings.csv` (learned scorer + error model)
- `submission_fibsem_rankings_devset.csv` (proofread classifier, held-out rankings of the 169 released images; the held-back set is scored with `models/fibsem_xgb_proofread.json` and the commands in section 3)
- `alternatives/`: CryoET without agreement (learned scorer + error model), placenta with Q, FIB-SEM with Q

### How GT is used

| Method | GT use | At inference |
|---|---|---|
| Q | decides only each term's direction (+, − or dropped) on the GT groups | none |
| Proofread classifier (FIB-SEM) | trains XGBoost on `key.csv`, which the Q&A explicitly allows | none (labels only) |
| Learned scorer + error model | trains a small U-Net and a gradient-boosting ranker on the GT volumes (5 + 2) | none |
| Review stage | none in `run`; `validate` reads GT for checking only | none |

The organizers' Q&A explicitly allows supervised training for FIB-SEM if inference needs no GT. For the 3D sample GT we asked and have no answer yet. Methods that use no GT at all are kept as fallbacks: agreement + image terms (CryoET 0.82) and CRF-QA.

### Caveats

- **CryoET's Q includes agreement** (mean Dice against the other candidates). The organizers noted that combining the predictions to approximate the GT goes against the challenge's purpose, because the 3D candidates are degraded copies of one GT. Without agreement, the best CryoET method is the learned scorer + error model (`submissions/alternatives/`).
- **FIB-SEM: the classifier's accuracy depends on how near-duplicates are grouped.** The report's 84% groups scenes at thumbnail correlation > 0.9 (145 groups). Grouping more conservatively (> 0.8, 52 groups, largest 20 images) gives 72%, so some of the gap is leakage between near-duplicate images. Without the agreement features it still reaches 70%. It learns how *this* proofreader corrected *these* models: the proofread label is smoother, has less foreground and fewer fragments than the other slots. That may transfer less well to other models. Unsupervised methods reach at most 38%.
- **Risk ordering across volumes is not validated.** On FIB-SEM, the only dataset with enough GT to test it, the risk score is close to random (Spearman −0.01). Within a volume, ranking and error maps work. Comparing quality between volumes does not yet.

## 2. Repository map

| Part | Where | Docs |
|---|---|---|
| Learned scorer, error model (3D and FIB-SEM), agreement baselines, remote GPU runner | `src/learn_scorer_3d.py`, `src/features_3d.py`, `src/error_model.py`, `src/error_model_fibsem.py`, `src/evaluate_*.py`, `src/remote_jupyter.py` | [docs/agreement-baselines.md](docs/agreement-baselines.md) |
| GT-free terms and the calibrated score Q | `src/gtfree_qa.py`, `src/fibsem_submission.py`, `src/calibrated_score.py` | [docs/changelog-gtfree.md](docs/changelog-gtfree.md), [docs/pipeline.md](docs/pipeline.md) |
| FIB-SEM proofread classifier | `src/fibsem_proofread_classifier.py`, `models/fibsem_xgb_proofread.json`, `experiments/proofread_classifier/` | [experiments/proofread_classifier/REPORT.md](experiments/proofread_classifier/REPORT.md) |
| CRF-QA (energy terms, maps, triage) | `src/crfqa/`, `configs/`, `tests/` | [docs/CRFQA_README.md](docs/CRFQA_README.md), [docs/CRFQA_CryoET.md](docs/CRFQA_CryoET.md), [docs/CRFQA_Datasets.md](docs/CRFQA_Datasets.md) |
| Review stage and dashboard | `src/review/triage_review.py`, `app/dashboard.py` | [docs/REVIEW_STAGE.md](docs/REVIEW_STAGE.md) |
| Preprocessing, feature extraction, isolation-forest assessor | `main.py`, `src/data_loader.py`, `src/full_preprocessing.py`, `src/feature_*.py`, `src/unsupervised_model.py`, `src/quality_assessment.py` | [docs/isolation_forest_pipeline.md](docs/isolation_forest_pipeline.md) |

## 3. Reproducing the selected results

Data layout: `data/cryoet/` and `data/placenta/` with `image/`, `segmentations/` and `sample_groundtruth/`; `data/fibsem/` with `data.csv`, `key.csv` and the images. See [docs/agreement-baselines.md](docs/agreement-baselines.md) §1 for downloading. The U-Net training ran on a T4 GPU (about 6 minutes per model).

```bash
# FIB-SEM: proofread classifier (terms -> fit / held-out check / apply to the test set)
python src/fibsem_submission.py --data data/fibsem/data.csv --root data/fibsem
python src/fibsem_proofread_classifier.py oof --terms results/gtfree/fibsem/terms_fibsem.csv
python src/fibsem_proofread_classifier.py fit --terms results/gtfree/fibsem/terms_fibsem.csv
python src/fibsem_submission.py --data <test>/data.csv --root <test> --out results/gtfree/fibsem_test
python src/fibsem_proofread_classifier.py apply --terms results/gtfree/fibsem_test/terms_fibsem.csv

# CryoET (and FIB-SEM alternative): Q
python src/gtfree_qa.py score    --root data/cryoet --preset cryoet --workers 16
python src/gtfree_qa.py evaluate --root data/cryoet --preset cryoet
python src/calibrated_score.py --dataset cryoet
python src/fibsem_submission.py --data data/fibsem/data.csv --root data/fibsem
python src/calibrated_score.py --dataset fibsem
#   held-back FIB-SEM test set (no key.csv needed): terms, then the saved signs
python src/fibsem_submission.py --data <test>/data.csv --root <test> --out results/gtfree/fibsem_test
python src/calibrated_score.py --dataset fibsem --apply results/gtfree/fibsem_test/terms_fibsem.csv

# Placenta: learned scorer + error model (the commands also cover CryoET)
python src/features_3d.py --root data/placenta --min-obj 1000 --all
python src/features_3d.py --root data/cryoet   --min-obj 100  --all
python src/error_model.py --root data/placenta --holdout all   --steps 3000 --batch 32 --pos-weight 2
python src/error_model.py --root data/placenta --holdout final --steps 3000 --batch 32 --pos-weight 2
#   (same two error_model.py lines for data/cryoet)
python src/learn_scorer_3d.py results/features3d_cryoet_all.csv results/features3d_placenta_all.csv \
    --extra results/error_model/cryoet/scores_all.csv results/error_model/placenta/scores_all.csv \
            results/error_model/cryoet/scores_final.csv results/error_model/placenta/scores_final.csv \
    --predict-all --out results/rankings_3d_final

# Error maps, risk queue, review regions, validation, dashboard
python src/error_model.py --root data/cryoet --holdout maps --maps-for picks_cryoet.csv
python -m src.review.triage_review run      --dataset cryoet --data-dir data/cryoet --scores scores_cryoet.csv \
    --maps results/error_model/cryoet/errormaps_review --out results/review/cryoet
python -m src.review.triage_review validate --dataset cryoet --data-dir data/cryoet \
    --maps results/error_model/cryoet/errormaps_review --out results/review/cryoet
streamlit run app/dashboard.py
```

The isolation-forest pipeline runs with `python main.py` (see its doc). CRF-QA runs with `python -m src.crfqa.pipeline --config configs/<dataset>.toml`. Dependencies are in `pyproject.toml` and `requirements.txt`. `uv.lock` predates the merge and is regenerated by `uv lock`.

## 4. All approaches compared (held-out, within-volume Spearman unless stated)

| Approach | GT use | CryoET (5) | Placenta (2) | FIB-SEM (169): proofread found |
|---|---|---|---|---|
| **Proofread classifier (XGBoost, label features)** | training | – | – | **72%** (84% looser grouping) |
| **Q, calibrated equal-weight terms** | signs only | **0.867** | 0.640 | 37.9% |
| **Learned scorer + error model, no agreement** | training | 0.81–0.83 | **0.80–0.95** | 30.2% (2D error model) |
| Agreement + image terms, equal weights | none | 0.824 | 0.201 | – |
| Agreement (mean Dice with the other candidates) | none | 0.819 | 0.756 | 27.2% |
| Error model alone | training | 0.629 | 0.793 | 30.2% |
| CRF-QA, fixed equal weights | none | 0.70 | −0.07 | 25% |
| Isolation forest review risk (risk inverted) | none | 0.28 | −0.09 | not run |

The isolation-forest numbers were computed for this merge: its `combined_review_risk` was compared with true Dice on the GT volumes. Its own report measures only how stable the ranking is across settings, not agreement with GT.
