# Machine-Learning-Hackathon
Repository for the Machine Learning for Microscopy Hackathon (2026)

## Project Overview

This project develops an unsupervised framework for assessing microscopy segmentation quality without requiring ground-truth annotations during development.

The system evaluates predicted segmentation masks using image-derived features, prediction disagreement, unsupervised anomaly detection, and spatial quality indicators.

The objective is to:

- Estimate the relative quality of segmentation predictions.
- Rank predictions within each tomogram.
- Identify suspicious spatial regions.
- Prioritize predictions and regions for expert review.

**Core principle:** Ground-truth annotations are reserved exclusively for final evaluation. They are not used for feature extraction, normalization, model training, hyperparameter selection, or quality scoring.

---

## 1. Datasets

| Dataset | Original images | Predictions | Ground truth held out |
|---|---:|---:|---:|
| CryoET – Synaptic vesicles | 47 | 376 | 5 |
| Placenta – Synchrotron CT | 20 | 200 | 2 |
| FIB-SEM – Lamella milling | 169 | 0 assessed | 169 |
| **Total** | **236** | **576** | **176** |

FIB-SEM contains multiclass masks, whereas CryoET and placenta contain binary predictions. FIB-SEM predictions were not included in the current assessor because the proofread masks could not safely be separated from model predictions without using the restricted reference mapping.

### Data sources

- CryoET: [Zenodo 24830753](https://zenodo.org/records/24830753)
- Placenta: [Zenodo 24831145](https://zenodo.org/records/24831145)
- FIB-SEM: [Zenodo 24786597](https://zenodo.org/records/24786597)

---

## 2. Project Pipeline

The project is organized into the following stages.

| Stage | Module | Purpose |
|---|---|---|
| 1. Data loading | `src/data_loader.py` | Downloads and indexes datasets and prediction files. |
| 2. Preprocessing | `src/full_preprocessing.py` | Normalizes original images and preserves prediction masks unchanged. |
| 3. Feature extraction | `src/feature_extraction.py` | Extracts quantitative image and segmentation features. |
| 4. Feature validation | `src/feature_validation.py` | Checks feature quality and consistency. |
| 5. Feature normalization | `src/feature_normalization.py` | Normalizes features for subsequent analysis. |
| 6. Unsupervised modelling | `src/unsupervised_model.py` | Compares Isolation Forest configurations and generates estimated review-risk scores. |
| 7. Quality assessment | `src/quality_assessment.py` | Calculates spatial quality indicators, regional risk scores, and review priorities. |

`main.py` orchestrates the initial data-loading and preprocessing pipeline.

### Stage 1 – Data loading

The datasets were downloaded and indexed without using proofread annotations as development inputs.

For FIB-SEM, only the original images were indexed. The restricted `key.csv` mapping was not used to identify proofread masks.

### Stage 2 – Preprocessing

Original microscopy images were normalized using image-specific intensity percentiles and saved as uint16 TIFF files.

Prediction masks were preserved without smoothing, denoising, morphological operations, resizing, or other modifications.

**Preprocessing results:**

| Dataset | Original images | Predictions processed | Failed records |
|---|---:|---:|---:|
| CryoET | 47 | 376 | 0 |
| Placenta | 20 | 200 | 0 |
| FIB-SEM | 169 | 0 | 0 |
| **Total** | **236** | **576** | **0** |

All 812 preprocessing records passed validation.

### Stage 3 – Feature extraction and normalization

Quantitative features were extracted from original images and predicted segmentations.

The feature families include:

- Foreground occupancy and segmentation proportions.
- Connected-component and object characteristics.
- Boundary and geometric characteristics.
- Image intensity and texture information.
- Inter-prediction disagreement.

Features were normalized independently of ground-truth annotations.

### Stage 4 – Unsupervised modelling

Separate Isolation Forest models were developed for CryoET and placenta.

The model comparison used multiple configurations of:

- Number of trees (`n_estimators`).
- Samples per tree (`max_samples`).
- Feature subsampling (`max_features`).
- Bootstrap sampling.
- Random seeds.

The final estimated review-risk score combines three components:

| Component | Weight |
|---|---:|
| Isolation Forest anomaly score | 50% |
| Robust feature anomaly | 30% |
| Prediction disagreement | 20% |

Higher scores indicate greater estimated review risk, not necessarily incorrect segmentation.

### Stage 5 – Spatial quality assessment

Each prediction is divided into spatial regions. Five indicators are calculated:

1. Prediction disagreement.
2. Boundary-gradient support.
3. Foreground occupancy.
4. Component density.
5. Boundary irregularity.

The five spatial indicators contribute equally to the spatial review-risk score. Global and spatial review-risk scores are combined with equal weighting.

Spatial maps are saved for identifying suspicious regions and prioritizing expert inspection.

---

## 3. Important Results

### 3.1 Hyperparameter stability

The following values are from the selected configurations in the completed experiments. They measure agreement between model configurations, not agreement with ground truth.

| Ranking stability metric | CryoET | Placenta |
|---|---:|---:|
| Spearman correlation | 0.9606 | 0.9769 |
| Top-3 Jaccard | 0.9131 | 0.9347 |
| Kendall's Tau | Pending recalculation | Pending recalculation |
| Symmetric NDCG@3 | Pending recalculation | Pending recalculation |
| Normalized rank displacement | Pending recalculation | Pending recalculation |

High Spearman and Top-3 Jaccard values indicate that the prediction rankings were relatively stable across tested configurations.

### 3.2 Selected Isolation Forest configurations

| Parameter | CryoET | Placenta |
|---|---:|---:|
| Number of trees | 500 | 500 |
| Max samples | 0.5 | 128 |
| Max features | 0.5 | 0.75 |
| Bootstrap | True | True |
| Random seed | 21 | 42 |

These configurations were selected using unsupervised ranking stability and agreement.

### 3.3 Spatial feature results

The following are mean raw feature values across assessed spatial regions. They are not final quality scores, and their scales should not be compared directly between datasets.

| Spatial indicator | CryoET | Placenta |
|---|---:|---:|
| Prediction disagreement | 0.0087 | 0.1807 |
| Boundary-gradient support | 0.0444 | 0.0589 |
| Foreground occupancy | 0.0167 | 0.3921 |
| Component density | 0.0001 | 0.0004 |
| Boundary irregularity | 0.2113 | 0.1134 |

### 3.4 Overall assessment

| Result | CryoET | Placenta |
|---|---:|---:|
| Predictions assessed | 376 | 200 |
| Tomograms assessed | 47 | 20 |
| Spatial regions assessed | 96,256 | 102,400 |
| Mean combined review risk | 50.07 | 50.13 |

**Total:** 576 predictions and 198,656 spatial regions assessed.

---

## 4. Important Figures and Visualizations

The most useful figures for presenting the project are:

| Figure | What it should demonstrate | Source data |
|---|---|---|
| 1. Hyperparameter ranking stability | Spearman and Top-3 Jaccard agreement across configurations | `results/unsupervised_model/cryoet/hyperparameter_experiments.csv` and placenta equivalent |
| 2. Spatial feature comparison | Comparison of the five spatial indicators between datasets | `results/quality_assessment/all_spatial_assessments.csv` |
| 3. Prediction review-risk distribution | Distribution of combined review-risk scores | `results/quality_assessment/all_spatial_assessments.csv` |
| 4. Spatial risk heatmap | High-risk and low-risk regions within representative predictions | `results/quality_assessment/cryoet/spatial_region_scores.csv` and placenta equivalent |
| 5. Prediction ranking comparison | Review-priority rankings of predictions within representative tomograms | `results/quality_assessment/all_spatial_assessments.csv` |

The regional score files and saved `.npz` spatial maps provide the underlying data for these visualizations. These five are the recommended presentation figures; they should be exported as image files before being embedded in the README.

---

## 5. Important Output Locations

### Preprocessing

```text
preprocessed_data/
├── cryoet/
│   ├── normalized_images/
│   └── predictions/
├── placenta/
│   ├── normalized_images/
│   └── predictions/
├── fibsem/
│   └── normalized_images/
└── reports/
    ├── preprocessing_report.csv
    ├── preprocessing_report.json
    └── image_statistics.json
```

### Unsupervised modelling

```text
results/unsupervised_model/
├── cryoet/
│   ├── hyperparameter_experiments.csv
│   ├── selected_configuration.json
│   ├── unsupervised_assessment.csv
│   └── isolation_forest.joblib
├── placenta/
│   ├── hyperparameter_experiments.csv
│   ├── selected_configuration.json
│   ├── unsupervised_assessment.csv
│   └── isolation_forest.joblib
├── all_dataset_assessments.csv
└── overall_summary.json
```

### Spatial quality assessment

```text
results/quality_assessment/
├── cryoet/
│   ├── spatial_assessment.csv
│   ├── spatial_assessment_summary.json
│   └── spatial_region_scores.csv
├── placenta/
│   ├── spatial_assessment.csv
│   ├── spatial_assessment_summary.json
│   └── spatial_region_scores.csv
├── all_spatial_assessments.csv
└── all_spatial_region_scores.csv
```

Spatial region maps are saved as `.npz` files within the corresponding dataset output directories.

---

## 6. Hardware and Implementation

The project was developed in a university JupyterHub Linux environment.

- GPU: NVIDIA Tesla T4 (15 GB VRAM).
- Framework: Python, NumPy, pandas, scikit-learn and PyTorch.
- GPU acceleration: Used where beneficial for image processing and chunked spatial computations.
- Large 3D volumes were processed individually and in chunks to manage memory.

---

## 7. Current Limitations and Evaluation

- The current completed assessor covers CryoET and placenta; FIB-SEM assessment remains pending.
- Configuration stability indicates consistency, not segmentation accuracy.
- Multiple predictions from the same tomogram are correlated and should not be treated as independent samples.
- Prediction consensus may share systematic errors.
- Spatial indicators are proxies and require expert interpretation.
- The additional three ranking-stability metrics still need to be calculated and incorporated into the final reports.

Ground-truth annotations remain reserved for the final independent evaluation of the developed assessor.

---

## 8. Running the Project

From the repository root:

```bash
python main.py
```

To run the unsupervised model comparison:

```bash
python -m src.unsupervised_model
```

To run spatial quality assessment:

```bash
python -m src.quality_assessment
```

**Final objective:** A ground-truth-independent system that estimates segmentation review risk, ranks predictions, highlights suspicious regions, and helps experts prioritize microscopy segmentation results for inspection.
