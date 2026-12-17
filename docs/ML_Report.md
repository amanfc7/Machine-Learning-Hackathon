# Machine-Learning-Hackathon

Repository for the Machine Learning for Microscopy Hackathon (2026).

## Project Overview

This project develops a ground-truth-independent framework for assessing the quality of microscopy image segmentations.

The framework evaluates predicted segmentation masks using quantitative image and segmentation features, prediction disagreement, unsupervised anomaly detection, and spatial quality indicators.

The objective is to estimate which segmentation predictions and spatial regions are most likely to require expert inspection, without using proofread annotations during model development.

The system is designed to:

- Estimate the relative review risk of segmentation predictions.
- Rank predictions within each tomogram.
- Identify suspicious spatial regions in predicted segmentations.
- Combine global and spatial information into an overall review-priority score.
- Help experts prioritize predictions and regions for manual inspection.

**Core principle:** Ground-truth annotations are reserved exclusively for final independent evaluation. They are not used for preprocessing decisions, feature extraction, feature normalization, model fitting, hyperparameter selection, or quality scoring.

The resulting scores are estimated review-risk indicators, not verified segmentation accuracy measurements.

---

## 1. Datasets

The completed development and assessment pipeline covers two microscopy datasets.

| Dataset | Modality | Original images / tomograms | Predictions | Predictions assessed |
|---|---|---:|---:|---:|
| CryoET – Synaptic vesicles | 3D cryo-electron tomography | 47 | 376 | 376 |
| Placenta – Synchrotron CT | 3D synchrotron computed tomography | 20 | 200 | 200 |
| **Total** | | **67** | **576** | **576** |

### Dataset sources

- CryoET: https://zenodo.org/records/24830753
- Placenta: https://zenodo.org/records/24831145

### Dataset characteristics

**CryoET – Synaptic vesicles**

- 47 original tomograms.
- 8 predicted binary segmentation masks per tomogram.
- 376 predictions in total.
- 5 reference annotations reserved for final evaluation.
- Tomogram dimensions have variable depth, with an XY size of 512 × 512 pixels.

**Placenta – Synchrotron CT**

- 20 original tomograms.
- 10 predicted binary segmentation masks per tomogram.
- 200 predictions in total.
- 2 reference annotations reserved for final evaluation.
- Volumes have dimensions of 512 × 512 × 512 voxels.

The two datasets are processed and modelled independently because their imaging modalities, structures, intensity distributions, and segmentation characteristics differ.

Predictions from the same tomogram are correlated. Therefore, the 576 predictions should not be interpreted as 576 statistically independent biological samples.

---

## 2. Overall Project Pipeline

The project follows a multi-stage pipeline, from dataset preparation to global and spatial quality assessment.

| Stage | Module | Main purpose |
|---|---|---|
| 1. Data loading | `src/data_loader.py` | Downloads, indexes, and accesses original images and prediction files. |
| 2. Preprocessing | `src/full_preprocessing.py` | Normalizes original images and preserves predicted masks unchanged. |
| 3. Feature extraction | `src/feature_extraction.py` | Extracts quantitative characteristics of images and predicted segmentations. |
| 4. Feature validation | `src/feature_validation.py` | Checks feature completeness, validity, and consistency. |
| 5. Feature normalization | `src/feature_normalization.py` | Scales features for subsequent unsupervised analysis. |
| 6. Unsupervised modelling | `src/unsupervised_model.py` | Evaluates Isolation Forest configurations and produces global estimated review-risk scores. |
| 7. Spatial quality assessment | `src/quality_assessment.py` | Calculates regional indicators, spatial risk maps, and combined assessment results. |

`main.py` orchestrates the initial data-loading and preprocessing pipeline.

### 2.1 Data loading

The original microscopy images and model predictions are accessed from the downloaded dataset archives.

The loader indexes the required files and supports loading individual TIFF files from the archives when needed.

Reference annotations are not used as development inputs.

### 2.2 Preprocessing

Original images are normalized independently using their image-intensity distributions.

For an original image with intensity values \(I\), the lower and upper normalization limits are estimated using the first and ninety-ninth percentiles:

$$
L=P_1(I), \qquad U=P_{99}(I)
$$

The normalized image is calculated as:

$$
I_{\mathrm{norm}}=
\operatorname{clip}
\left(
\frac{I-L}{U-L},0,1
\right)
$$

The normalized values are saved as unsigned 16-bit TIFF images.

This operation is applied to original images, not segmentation labels.

**Prediction masks are preserved unchanged.** No smoothing, denoising, morphological cleaning, resizing, resampling, or interpolation is applied to the predictions.

### Preprocessing results

| Dataset | Original images processed | Predictions processed | Failed records |
|---|---:|---:|---:|
| CryoET | 47 | 376 | 0 |
| Placenta | 20 | 200 | 0 |
| **Total** | **67** | **576** | **0** |

All 643 preprocessing records for the two assessed datasets passed validation.

The original TIFF files remain in their source archives. Preprocessed images and prediction masks are stored separately.

---

## 3. Feature Extraction and Normalization

The framework represents each predicted segmentation using quantitative features derived from the original image and its corresponding predicted mask.

The feature-extraction stage produces a feature table for the unsupervised modelling stage.

The completed modelling run used 15 feature columns per prediction. Of these, 14 were used as Isolation Forest input features. Prediction disagreement was retained as a separate scoring component rather than being included in the Isolation Forest input.

### 3.1 Feature families

The extracted features represent complementary characteristics of segmentation quality.

**Segmentation occupancy and proportions**

These describe how much of the image or volume is assigned to the segmented foreground.

For a binary mask \(M\), foreground occupancy is:

$$
F=\frac{N_{\mathrm{foreground}}}{N_{\mathrm{total}}}
$$

where:

- \(N_{\mathrm{foreground}}\) is the number of foreground pixels or voxels.
- \(N_{\mathrm{total}}\) is the total number of pixels or voxels.

**Connected-component characteristics**

Connected-component features describe the number and distribution of separated segmented objects.

For a binary segmentation containing \(K\) connected components:

$$
K=\sum_{j=1}^{N}
\mathbf{1}(M_j \text{ belongs to a distinct component})
$$

Component size distributions can provide additional information about object fragmentation and unusually large or small segmented structures.

**Boundary and geometric characteristics**

These describe the geometry of the segmentation boundaries, including boundary complexity and irregularity.

A useful general geometric relationship is the boundary-to-volume ratio:

$$
R_{\mathrm{boundary}}=
\frac{A_{\mathrm{boundary}}}{V_{\mathrm{foreground}}}
$$

where \(A_{\mathrm{boundary}}\) is boundary area and \(V_{\mathrm{foreground}}\) is foreground volume.

This ratio illustrates why boundary geometry and object size can provide complementary information.

**Image intensity and texture information**

These features describe the relationship between the predicted segmentation and the intensity or texture characteristics of the original microscopy image.

They can help identify regions where the segmentation boundary is poorly supported by the underlying image.

**Inter-prediction disagreement**

Predictions for the same tomogram are compared to estimate how consistently different models segment the same regions.

For \(K\) predictions \(M_1,\ldots,M_K\), the voxel-wise disagreement can be represented as:

$$
D(v)=1-\frac{1}{K}\sum_{k=1}^{K}M_k(v)
$$

when the predictions are binary and the majority-vote foreground label is used as the reference at voxel \(v\).

A more general disagreement measure can be calculated from the proportion of predictions that differ from the consensus label.

The implementation uses disagreement as a separate contribution to the final global risk score.

### 3.2 Feature normalization

Features can have very different numerical ranges. For example, foreground occupancy is a proportion, while component counts and geometric quantities may have much larger numerical values.

Robust scaling is used to reduce the influence of extreme values.

A common robust transformation is:

$$
x_{\mathrm{scaled}}=
\frac{x-\operatorname{median}(x)}
{\operatorname{IQR}(x)}
$$

where:

$$
\operatorname{IQR}(x)=Q_{75}(x)-Q_{25}(x)
$$

The implementation also includes safeguards for features with very small or zero interquartile ranges.

No ground-truth labels are used to calculate, select, or tune these features.

---

## 4. Unsupervised Modelling

### 4.1 Why Isolation Forest?

The central problem is that segmentation quality must be estimated without having ground-truth masks available during development.

A supervised model would require labelled examples of good and bad segmentations. Those labels are not available under the project's constraints.

Instead, the project uses an unsupervised anomaly-detection approach.

Isolation Forest is used to identify predictions whose feature combinations are unusual compared with the other predictions.

The underlying assumption is that unusual combinations of segmentation, image, and geometric characteristics may indicate predictions that deserve closer inspection.

An anomaly is not automatically an incorrect segmentation. It is an indicator of unusual behaviour that should be reviewed.

### 4.2 Isolation Forest algorithm

Isolation Forest builds an ensemble of randomized decision trees.

Each tree recursively selects:

1. A feature.
2. A random split value within that feature's observed range.

Observations that are easier to isolate tend to have shorter paths through the trees.

For a sample \(x\), let \(h(x)\) be its path length in an isolation tree.

The average path length over \(T\) trees is:

$$
E[h(x)]=\frac{1}{T}\sum_{t=1}^{T}h_t(x)
$$

The normalized anomaly score is:

$$
s(x,n)=2^{-\frac{E[h(x)]}{c(n)}}
$$

where:

- \(n\) is the number of samples used to build a tree.
- \(c(n)\) is the expected path length of an unsuccessful search in a binary search tree.

For \(n>2\):

$$
c(n)=2H(n-1)-\frac{2(n-1)}{n}
$$

where \(H(i)\) is the harmonic number:

$$
H(i)=\sum_{j=1}^{i}\frac{1}{j}
$$

A higher Isolation Forest anomaly score indicates that a prediction is easier to isolate and is therefore more unusual.

The project converts model outputs into a risk-oriented score so that higher final values consistently indicate greater estimated review risk.

### 4.3 Robust feature anomaly

Isolation Forest is complemented by a robust statistical anomaly measure.

For feature \(j\), the median and median absolute deviation (MAD) are used to estimate deviations from typical behaviour.

$$
MAD_j=\operatorname{median}
\left(
|x_{ij}-\operatorname{median}(x_j)|
\right)
$$

A robust deviation can be expressed as:

$$
z_{ij}^{\mathrm{robust}}=
\frac{|x_{ij}-\operatorname{median}(x_j)|}
{1.4826\,MAD_j+\epsilon}
$$

where \(\epsilon\) prevents division by zero.

The implementation uses robust dispersion estimates, including an IQR-based fallback when necessary.

Feature deviations are clipped to limit the influence of extreme values, aggregated across features, and converted into a percentile-based risk score.

This provides a second anomaly perspective that does not depend on the Isolation Forest tree structure.

### 4.4 Prediction disagreement

The third global component measures disagreement between predictions for the same tomogram.

Greater disagreement indicates that the available segmentation models do not consistently identify the same regions.

This can be useful for locating uncertain predictions, although agreement does not guarantee correctness: different models may share the same systematic error.

### 4.5 Combined global review-risk score

The three global components are combined using the following weights:

| Component | Weight |
|---|---:|
| Isolation Forest anomaly | 0.50 |
| Robust feature anomaly | 0.30 |
| Prediction disagreement | 0.20 |
| **Total** | **1.00** |

The combined score is:

$$
R_{\mathrm{global}}=
0.50R_{\mathrm{IF}}+
0.30R_{\mathrm{robust}}+
0.20R_{\mathrm{disagreement}}
$$

where each component is represented on the common risk scale used by the implementation.

Higher values indicate greater estimated review risk.

The score is not a Dice score, IoU score, probability of error, or direct estimate of segmentation accuracy.

### 4.6 Dataset-specific models

Separate Isolation Forest models are used for CryoET and placenta.

This avoids assuming that feature distributions and anomaly patterns are identical across two substantially different microscopy modalities.

---

## 5. Hyperparameter Experiments and Model Selection

The Isolation Forest model was evaluated across multiple parameter combinations.

The experiment considered:

| Parameter | Tested values |
|---|---|
| `n_estimators` | 100, 200, 300, 500 |
| `max_samples` | `auto`, 64, 128, 256, 0.5, 0.75, 1.0 |
| `max_features` | 0.5, 0.75, 1.0 |
| `bootstrap` | `False`, `True` |
| `random_state` | 21, 42, 84 |

The model also used the following fixed settings:

| Parameter | Value |
|---|---|
| `contamination` | `auto` |
| `n_jobs` | -1 |
| `verbose` | 0 |
| `warm_start` | `False` |

The number of evaluated configurations was:

| Dataset | Configurations evaluated |
|---|---:|
| CryoET | 432 |
| Placenta | 360 |
| **Total** | **792** |

The configurations were compared using the consistency of their resulting prediction rankings.

No ground-truth annotations or segmentation accuracy labels were used to select the configurations.

### 5.1 Selected configurations

**CryoET**

| Parameter | Selected value |
|---|---:|
| `n_estimators` | 500 |
| `max_samples` | 0.5 |
| `max_features` | 0.5 |
| `bootstrap` | True |
| `random_state` | 21 |
| `contamination` | `auto` |
| `n_jobs` | -1 |

**Placenta**

| Parameter | Selected value |
|---|---:|
| `n_estimators` | 500 |
| `max_samples` | 128 |
| `max_features` | 0.75 |
| `bootstrap` | True |
| `random_state` | 42 |
| `contamination` | `auto` |
| `n_jobs` | -1 |

The selected configurations are the most stable configurations according to the project's unsupervised ranking-stability selection procedure. They are not configurations proven to maximize Dice or IoU.

---

## 6. Ranking Stability Metrics

A key challenge in unsupervised quality assessment is determining whether the model produces consistent rankings when its hyperparameters change.

The project therefore compares the rankings produced by different configurations.

These metrics measure agreement between model configurations, not agreement with ground-truth segmentation quality.

Five ranking-stability metrics are reported.

### 6.1 Spearman rank correlation

Spearman correlation measures the strength of the monotonic relationship between two prediction rankings.

$$
\rho=
1-\frac{6\sum_{i=1}^{n}d_i^2}
{n(n^2-1)}
$$

where:

- \(n\) is the number of predictions being compared.
- \(d_i\) is the difference between the two ranks assigned to prediction \(i\).

For rankings with ties, the correlation is calculated using the appropriate rank-correlation procedure.

**Interpretation:** Values closer to 1 indicate stronger agreement between configurations. Values near 0 indicate weak rank association.

### 6.2 Kendall's Tau-b

Kendall's Tau-b measures ranking agreement using concordant and discordant pairs while accounting for ties.

$$
\tau_b=
\frac{C-D}
{\sqrt{(C+D+T_x)(C+D+T_y)}}
$$

where:

- \(C\) is the number of concordant pairs.
- \(D\) is the number of discordant pairs.
- \(T_x\) and \(T_y\) represent pairs tied in one ranking but not the other.

**Interpretation:** Higher positive values indicate stronger agreement in the relative ordering of predictions.

### 6.3 Top-3 Jaccard similarity

This metric measures whether two configurations identify the same three highest-priority predictions.

For two top-three sets \(A\) and \(B\):

$$
J(A,B)=\frac{|A\cap B|}{|A\cup B|}
$$

**Interpretation:** A value of 1 indicates identical top-priority sets. A value of 0 indicates no overlap.

The implementation uses the selected ranking convention when ties occur.

### 6.4 Symmetric NDCG@3

Normalized Discounted Cumulative Gain (NDCG) evaluates whether the most relevant predictions are placed near the top of a ranking.

In this project, one configuration's ranking is used as the reference for comparison with another configuration. The calculation is performed in both directions and averaged.

Discounted cumulative gain is:

$$
DCG@k=
\sum_{i=1}^{k}
\frac{2^{rel_i}-1}{\log_2(i+1)}
$$

Normalized discounted cumulative gain is:

$$
NDCG@k=
\frac{DCG@k}{IDCG@k}
$$

The symmetric pairwise form is:

$$
NDCG_{\mathrm{sym}}@3=
\frac{
NDCG(A\mid B)@3+
NDCG(B\mid A)@3
}{2}
$$

**Interpretation:** Higher values indicate stronger agreement about which predictions should appear near the top of the review-priority ranking.

This is a pairwise configuration-agreement measure. It is not NDCG against ground-truth relevance labels.

### 6.5 Normalized rank displacement

This metric measures the average absolute difference between two configurations' ranks, normalized by the maximum possible rank difference.

$$
NRD=
\frac{1}{n}
\sum_{i=1}^{n}
\frac{|r_i^{(A)}-r_i^{(B)}|}{n-1}
$$

where:

- \(r_i^{(A)}\) is the rank of prediction \(i\) under configuration A.
- \(r_i^{(B)}\) is its rank under configuration B.
- \(n\) is the number of predictions.

**Interpretation:** Lower values indicate more stable rankings. A value of zero indicates identical rankings.

### 6.6 Final ranking-stability results

The selected configurations achieved the following results:

| Ranking stability metric | CryoET | Placenta | Preferred direction |
|---|---:|---:|---|
| Spearman correlation | **0.9606** | **0.9769** | Higher |
| Kendall's Tau-b | **0.9079** | **0.9356** | Higher |
| Top-3 Jaccard | **0.9130** | **0.9276** | Higher |
| Symmetric NDCG@3 | **0.9745** | **0.9888** | Higher |
| Normalized rank displacement | **0.0442** | **0.0312** | Lower |

### Interpretation

Both datasets show strong ranking consistency across the tested configurations.

For CryoET:

- Spearman correlation of 0.9606 indicates a strong monotonic relationship between configuration rankings.
- Kendall's Tau-b of 0.9079 indicates strong pairwise ordering agreement.
- Top-3 Jaccard of 0.9130 indicates substantial overlap in the highest-priority predictions.
- Symmetric NDCG@3 of 0.9745 indicates strong agreement in the ordering of high-priority predictions.
- Normalized rank displacement of 0.0442 indicates relatively small average changes in prediction ranks.

For placenta:

- Spearman correlation of 0.9769 indicates very strong ranking consistency.
- Kendall's Tau-b of 0.9356 indicates strong pairwise ordering agreement.
- Top-3 Jaccard of 0.9276 indicates substantial agreement in the highest-priority predictions.
- Symmetric NDCG@3 of 0.9888 indicates very strong agreement near the top of the rankings.
- Normalized rank displacement of 0.0312 indicates small average rank changes.

Overall, placenta showed slightly higher ranking stability than CryoET across these reported measures.

**Important:** These results demonstrate consistency across model configurations. They do not establish that the predictions ranked as highest quality are actually the most accurate segmentations. That requires the separate held-out evaluation.

---

## 7. Spatial Quality Assessment

Global feature scores summarize the characteristics of an entire predicted segmentation. However, a prediction may contain both reliable and suspicious regions.

To address this, the project also calculates spatial quality indicators.

Each tomogram is divided into a regular grid of spatial regions. Each predicted mask is evaluated region by region using the original image and the corresponding segmentation predictions.

The regional assessment is intended to identify areas that deserve closer expert inspection.

### 7.1 Spatial grid

The spatial grid configurations are:

| Dataset | Grid dimensions | Regions per prediction |
|---|---:|---:|
| CryoET | 4 × 8 × 8 | 256 |
| Placenta | 8 × 8 × 8 | 512 |

The spatial calculations use chunked processing for large volumes to manage memory consumption.

The CryoET grid accommodates variable tomogram depth. The placenta volumes are processed in manageable chunks rather than loading all candidate predictions into GPU memory simultaneously.

### 7.2 Five spatial indicators

Five indicators are calculated for each spatial region.

**1. Prediction disagreement**

This measures how much the predictions differ in a particular region.

For \(K\) binary predictions, a voxel-wise disagreement measure can be based on the proportion of predictions that differ from the local consensus:

$$
D(v)=
1-\max\left(
p(v),1-p(v)
\right)
$$

where:

$$
p(v)=\frac{1}{K}\sum_{k=1}^{K}M_k(v)
$$

Regional disagreement is obtained by aggregating the voxel-level disagreement within a region.

Higher disagreement indicates lower prediction consistency.

**2. Boundary-gradient support**

This measures the relationship between predicted segmentation boundaries and image intensity gradients.

For an image \(I\), the gradient magnitude is:

$$
G(v)=\|\nabla I(v)\|
$$

For a region with boundary set \(\partial M\), a conceptual boundary-support measure is:

$$
B=
\frac{1}{|\partial M|}
\sum_{v\in\partial M}G(v)
$$

This describes how strongly image gradients support the predicted boundary.

Boundary-gradient support is an image-derived indicator, not proof that a boundary is correct. Its interpretation depends on image contrast and modality.

**3. Foreground occupancy anomaly**

This measures whether the amount of foreground segmentation in a region is unusual relative to the distribution of regional occupancy.

For region \(r\):

$$
F_r=
\frac{N_{\mathrm{foreground},r}}
{N_{\mathrm{total},r}}
$$

A robust deviation from typical occupancy can be expressed as:

$$
A_{F,r}=
\frac{|F_r-\operatorname{median}(F)|}
{\operatorname{IQR}(F)+\epsilon}
$$

Higher deviations indicate unusual regional foreground occupancy.

**4. Component density anomaly**

This measures the density of connected segmentation components in a region.

A basic component-density measure is:

$$
C_r=
\frac{N_{\mathrm{components},r}}
{V_r}
$$

where \(V_r\) is the number of voxels in the region.

A robust anomaly measure can then compare this value with the distribution of component densities across regions:

$$
A_{C,r}=
\frac{|C_r-\operatorname{median}(C)|}
{\operatorname{IQR}(C)+\epsilon}
$$

Higher values indicate unusual component density.

**5. Boundary irregularity anomaly**

This describes unusual complexity or irregularity in predicted segmentation boundaries.

A general geometric measure of boundary complexity is:

$$
Q_r=
\frac{A_{\mathrm{boundary},r}}
{V_{\mathrm{foreground},r}+\epsilon}
$$

The regional value can be compared with the typical distribution of boundary characteristics to identify unusual regions.

Higher anomaly values indicate regions with unusually irregular boundary characteristics.

The five spatial indicators are interpreted together rather than as independent proof of segmentation errors.

### 7.3 Spatial risk aggregation

The five spatial indicators are converted into risk-oriented values using the spatial assessment procedure.

Each component receives equal weight:

| Spatial component | Weight |
|---|---:|
| Prediction disagreement | 0.20 |
| Boundary-gradient indicator | 0.20 |
| Foreground occupancy anomaly | 0.20 |
| Component density anomaly | 0.20 |
| Boundary irregularity anomaly | 0.20 |
| **Total** | **1.00** |

The combined spatial risk is:

$$
R_{\mathrm{spatial}}=
0.20R_{\mathrm{disagreement}}+
0.20R_{\mathrm{boundary}}+
0.20R_{\mathrm{occupancy}}+
0.20R_{\mathrm{components}}+
0.20R_{\mathrm{irregularity}}
$$

The individual risk components are calculated on the common risk scale used by the implementation.

### 7.4 Combined global and spatial risk

The final review-risk score combines the global prediction assessment and spatial assessment:

$$
R_{\mathrm{combined}}=
0.50R_{\mathrm{global}}+
0.50R_{\mathrm{spatial}}
$$

The equal weighting gives the overall score contributions from both:

- Global characteristics of the complete segmentation prediction.
- Local characteristics of individual spatial regions.

Higher combined risk indicates greater estimated priority for expert review.

The score is a review-priority indicator, not a calibrated probability of segmentation failure.

### 7.5 Spatial assessment results

The completed spatial assessment processed:

| Dataset | Predictions assessed | Regions per prediction | Total spatial regions |
|---|---:|---:|---:|
| CryoET | 376 | 256 | 96,256 |
| Placenta | 200 | 512 | 102,400 |
| **Total** | **576** | | **198,656** |

The spatial pipeline completed successfully for both datasets.

The assessment outputs include prediction-level scores, region-level scores, and spatial map data saved as NumPy `.npz` files.

These maps can be used to identify high-risk areas and prioritize expert review.

---

## 8. Visualization and Plots

Five plots are generated to summarize the ranking-stability experiments, global review-risk results, and spatial assessment.

The plotting script is:

`src/generate_plots.py`

The plots are saved in:

`results/plots/`

The images below are embedded directly from the repository so that they appear when viewing this README on GitHub.

These visualizations provide complementary views of the assessor's behaviour. They do not use ground-truth annotations and should not be interpreted as direct measurements of segmentation accuracy.

### 8.1 Plot 1 – Selected Model Ranking Stability

**File:** `01_selected_model_ranking_stability.png`

![Selected Model Ranking Stability](../results/plots/01_selected_model_ranking_stability.png)

This plot compares the ranking-stability results of the selected CryoET and placenta configurations.

It presents all five ranking-stability metrics:

1. Mean pairwise Spearman correlation.
2. Mean pairwise Kendall's Tau-b.
3. Mean pairwise Top-3 Jaccard similarity.
4. Mean pairwise NDCG@3.
5. Mean pairwise normalized rank displacement.

The first four metrics are interpreted as higher-is-better measures. They indicate stronger agreement between rankings produced by different configurations.

Normalized rank displacement is a lower-is-better measure. It indicates how much the prediction ranks change between configurations.

**How to interpret it:**

- Higher Spearman and Kendall values indicate stronger overall ranking agreement.
- Higher Top-3 Jaccard indicates greater overlap among the highest-priority predictions.
- Higher NDCG@3 indicates stronger agreement near the top of the rankings.
- Lower normalized rank displacement indicates smaller changes in prediction positions.

The plot allows direct comparison of the reported stability results between the two datasets.

It is important to remember that this measures agreement between configurations, not correctness against reference annotations.

### 8.2 Plot 2 – Hyperparameter Stability Comparison

**File:** `02_hyperparameter_stability_comparison.png`

![Hyperparameter Stability Comparison](../results/plots/02_hyperparameter_stability_comparison.png)

This plot shows the distribution of each of the five ranking-stability metrics across all evaluated hyperparameter configurations.

The distributions are displayed separately for CryoET and placenta.

The selected configuration for each dataset is highlighted with a marker.

The plot helps assess whether ranking consistency is generally maintained across the tested hyperparameter combinations or whether it varies substantially depending on the configuration.

**How to interpret it:**

- A concentrated distribution suggests that the metric is relatively consistent across configurations.
- A wider distribution indicates that ranking agreement changes more noticeably with hyperparameter choices.
- The highlighted selected configuration shows where the chosen model lies within the distribution.
- For Spearman, Kendall, Top-3 Jaccard, and NDCG@3, values closer to 1 indicate stronger agreement.
- For normalized rank displacement, values closer to 0 indicate greater stability.

This visualization supports the hyperparameter-selection procedure by showing the broader stability behaviour rather than presenting only the selected configuration.

### 8.3 Plot 3 – Global Review-Risk Comparison

**File:** `03_global_review_risk_comparison.png`

![Global Review-Risk Comparison](../results/plots/03_global_review_risk_comparison.png)

This plot compares the distributions of combined global review-risk scores for CryoET and placenta.

The visualization includes a histogram and boxplot for each dataset.

The combined global score summarizes three components:

- Isolation Forest anomaly score.
- Robust feature anomaly score.
- Prediction disagreement.

The global score is intended to estimate how unusual a complete predicted segmentation is relative to the other predictions assessed within its dataset.

**How to interpret it:**

- Higher review-risk values indicate predictions that the assessor considers more unusual and potentially more deserving of expert inspection.
- The histogram shows the distribution and concentration of risk scores.
- The boxplot summarizes the median, spread, and potential extreme values.
- A wider distribution indicates greater variation in estimated review risk across predictions.

The CryoET and placenta distributions should be interpreted separately because the datasets have different imaging modalities and feature distributions.

This plot does not show the actual error rate or the number of incorrect segmentations.

### 8.4 Plot 4 – Spatial Review-Risk Heatmaps

**File:** `04_spatial_review_risk_heatmaps.png`

![Spatial Review-Risk Heatmaps](../results/plots/04_spatial_review_risk_heatmaps.png)

This plot displays spatial heatmaps for representative high-risk predictions from CryoET and placenta.

For each dataset, the visualization selects the prediction with the highest mean combined spatial risk and displays its highest-risk spatial slice.

The horizontal and vertical axes correspond to the spatial grid coordinates.

Each cell represents one spatial region, with its colour indicating the estimated combined spatial review risk.

The heatmaps use a common displayed risk range to make the colour scale easier to interpret.

**How to interpret it:**

- Higher-risk cells indicate spatial regions that the assessor identifies as more unusual or potentially deserving of closer inspection.
- Lower-risk cells indicate regions with lower estimated review risk.
- Clusters of high-risk cells may help experts identify areas where several neighbouring regions deserve attention.
- The heatmap provides a spatial overview rather than a direct visualization of segmentation errors.

The selected heatmaps are representative high-risk examples, not an exhaustive display of all 198,656 spatial regions.

The spatial risk values are estimated indicators and have not been verified against ground-truth error maps.

### 8.5 Plot 5 – Spatial Feature Comparison

**File:** `05_spatial_feature_comparison.png`

![Spatial Feature Comparison](../results/plots/05_spatial_feature_comparison.png)

This plot compares the five underlying spatial indicators for CryoET and placenta:

1. Prediction disagreement.
2. Boundary-gradient support.
3. Foreground occupancy.
4. Component density.
5. Boundary irregularity.

The visualization presents the mean and standard deviation of each raw spatial feature separately for the two datasets.

**How to interpret it:**

- The mean provides an overview of the typical feature values across assessed regions.
- The standard deviation indicates how much the feature varies between regions.
- Larger variation may indicate greater heterogeneity in the spatial characteristics of predictions.
- The individual feature plots help show which characteristics contribute information to the spatial assessment.

The raw spatial features have different units, numerical ranges, and interpretations. Therefore, they are displayed separately rather than treated as directly interchangeable measurements.

In particular, boundary-gradient support is an image-derived quantity, while disagreement and the other anomaly-related characteristics describe different properties of the segmentation predictions.

The plot is descriptive. It does not establish that one dataset has better segmentation quality than the other.

### 8.6 Summary of generated plots

| Plot | Filename | Main purpose |
|---|---|---|
| 1 | `01_selected_model_ranking_stability.png` | Compares the five selected ranking-stability metrics across datasets. |
| 2 | `02_hyperparameter_stability_comparison.png` | Shows the distribution of all five metrics across hyperparameter configurations and highlights the selected configurations. |
| 3 | `03_global_review_risk_comparison.png` | Compares the distributions of global review-risk scores. |
| 4 | `04_spatial_review_risk_heatmaps.png` | Visualizes representative high-risk spatial regions. |
| 5 | `05_spatial_feature_comparison.png` | Compares the five raw spatial indicators using their means and standard deviations. |

Together, the five plots summarize the model's ranking stability, global risk behaviour, and spatial assessment outputs.

They are intended to support interpretation and expert review prioritization, not to replace independent validation.

---

## 9. Final Results Summary

The following table summarizes the completed development and assessment work.

| Result | CryoET | Placenta | Combined |
|---|---:|---:|---:|
| Original tomograms | 47 | 20 | 67 |
| Predictions assessed | 376 | 200 | 576 |
| Hyperparameter configurations evaluated | 432 | 360 | 792 |
| Spatial regions assessed | 96,256 | 102,400 | 198,656 |
| Failed preprocessing records | 0 | 0 | 0 |
| Failed spatial assessment runs | 0 | 0 | 0 |

### Selected model stability

| Metric | CryoET | Placenta |
|---|---:|---:|
| Spearman correlation | 0.9606 | 0.9769 |
| Kendall's Tau-b | 0.9079 | 0.9356 |
| Top-3 Jaccard | 0.9130 | 0.9276 |
| Symmetric NDCG@3 | 0.9745 | 0.9888 |
| Normalized rank displacement | 0.0442 | 0.0312 |

### Main findings

1. **The complete preprocessing pipeline passed validation.** All 67 original images and 576 prediction masks from the two assessed datasets were processed successfully, with no failed records.

2. **The unsupervised model comparison completed successfully.** A total of 792 Isolation Forest configurations were evaluated across the two datasets.

3. **Dataset-specific configurations were selected.** CryoET and placenta use different selected `max_samples`, `max_features`, and random-seed settings.

4. **Ranking stability was high.** The five stability metrics indicate strong agreement between the tested model configurations.

5. **Spatial assessment completed for all predictions.** The pipeline generated 198,656 regional assessments, allowing suspicious regions to be prioritized in addition to complete predictions.

6. **Five comparison plots summarize the results.** The visualizations cover selected ranking stability, hyperparameter stability, global review risk, spatial review-risk heatmaps, and spatial feature distributions.

7. **Ground-truth annotations were not used during assessor development or scoring.** The current results therefore describe unsupervised model behaviour and estimated review risk, not independently verified segmentation accuracy.

---

## 10. Important Output Locations

### 10.1 Preprocessed data

```text
preprocessed_data/
├── cryoet/
│   ├── normalized_images/
│   └── predictions/
├── placenta/
│   ├── normalized_images/
│   └── predictions/
└── reports/
    ├── preprocessing_report.csv
    ├── preprocessing_report.json
    └── image_statistics.json
```

### 10.2 Unsupervised model outputs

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

### 10.3 Spatial quality assessment outputs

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
├── ranking_stability_metrics.csv
├── ten_metrics_summary.csv
├── all_spatial_assessments.csv
└── all_spatial_region_scores.csv
```

Spatial map data are saved as `.npz` files within the corresponding dataset output directories.

### 10.4 Generated plots

```text
results/plots/
├── 01_selected_model_ranking_stability.png
├── 02_hyperparameter_stability_comparison.png
├── 03_global_review_risk_comparison.png
├── 04_spatial_review_risk_heatmaps.png
└── 05_spatial_feature_comparison.png
```

### 10.5 Main source files

```text
src/
├── data_loader.py
├── full_preprocessing.py
├── feature_extraction.py
├── feature_validation.py
├── feature_normalization.py
├── unsupervised_model.py
├── quality_assessment.py
└── generate_plots.py
```

---

## 11. Hardware and Implementation

The project was developed in a university JupyterHub Linux environment.

| Component | Specification |
|---|---|
| GPU | NVIDIA Tesla T4 |
| GPU memory | Approximately 15 GB |
| Deep-learning framework | PyTorch |
| Machine-learning framework | scikit-learn |
| Numerical processing | NumPy and SciPy |
| Data handling | pandas |
| Image handling | tifffile |
| Plotting and visualization | Matplotlib and Seaborn |

### GPU and memory management

GPU acceleration is used where beneficial for image-gradient calculations and spatial processing.

Large 3D volumes are processed in chunks to avoid loading all predictions into GPU memory simultaneously.

The spatial assessment uses chunked processing, including a 16-slice GPU chunk depth for the current configuration.

CPU-based operations are retained where they are more appropriate, including archive access and some data-handling operations.

---

## 12. Limitations and Interpretation

The current framework has several important limitations.

**1. Ranking stability is not segmentation accuracy.**

High agreement between model configurations shows that the ranking is relatively consistent. It does not prove that the ranking corresponds to actual segmentation quality.

**2. Unusual predictions are not necessarily incorrect.**

Isolation Forest identifies unusual feature combinations. A prediction can be unusual for valid biological or imaging reasons.

**3. Prediction agreement does not guarantee correctness.**

Different segmentation models can share systematic biases. Consensus is therefore useful evidence, but it is not a substitute for independent validation.

**4. Spatial indicators are indirect quality signals.**

Boundary gradients, occupancy, component density, and boundary irregularity describe image and segmentation characteristics. Their relationship with correctness depends on the microscopy modality and biological structures.

**5. Dataset-specific models are necessary.**

CryoET and placenta have different image characteristics and segmentation behaviour. Their raw feature values and spatial indicators should not be interpreted as directly comparable numerical scales.

**6. Predictions from the same tomogram are correlated.**

The number of predictions should not be confused with the number of independent biological samples.

**7. Final independent evaluation remains necessary.**

Reference annotations have been reserved for evaluation after development. They must not be used retrospectively to change the selected configurations, weights, feature definitions, or thresholds and then claim an independent evaluation.

---

## 13. Running the Project

Run commands from the repository root.

### Initial data loading and preprocessing

```bash
python main.py
```

### Unsupervised model comparison

```bash
python -m src.unsupervised_model
```

### Global and spatial quality assessment

```bash
python -m src.quality_assessment
```

### Generate all five plots

After the hyperparameter experiments and quality-assessment outputs are available, run:

```bash
python src/generate_plots.py
```

The script reads the existing experiment results, selected configurations, global assessment results, and spatial assessment results.

It generates the five visualization files in:

```text
results/plots/
```

The plotting script does not train or refit the assessor and does not use ground-truth annotations.

The unsupervised model comparison, spatial assessment, and plotting pipeline have already completed successfully for both datasets. These commands can be used to reproduce the pipeline.

---

## 14. Future Evaluation

The next scientific validation step is to evaluate the frozen assessor against the held-out reference annotations.

The assessor must first be finalized using only original images and predicted masks.

Only after that should reference annotations be accessed for independent evaluation.

Potential evaluation measures include:

- Spearman correlation between estimated review risk and reference segmentation error.
- Kendall's Tau between estimated prediction rankings and reference-quality rankings.
- Dice similarity coefficient.
- Intersection over Union (IoU).
- Precision and recall for identifying high-error predictions.
- Region-level correspondence between predicted risk maps and actual segmentation-error maps.

For a binary prediction \(P\) and reference mask \(G\):

$$
Dice(P,G)=
\frac{2|P\cap G|}
{|P|+|G|}
$$

$$
IoU(P,G)=
\frac{|P\cap G|}
{|P\cup G|}
$$

These accuracy metrics are reserved for the final evaluation stage and are not inputs to the current unsupervised model.

The held-out annotations must not be used to revise the assessor before reporting its independent evaluation results.

---

## Final Objective

The project develops a ground-truth-independent microscopy segmentation assessment framework that combines:

- Quantitative image and segmentation features.
- Isolation Forest anomaly detection.
- Robust statistical anomaly scoring.
- Inter-prediction disagreement.
- Spatial quality indicators.
- Global and regional review-risk aggregation.
- Ranking stability analysis.
- Visualization of global and spatial assessment results.

The completed CryoET and placenta pipeline assesses 576 predicted segmentations and 198,656 spatial regions.

Its purpose is to help microscopy experts identify unusual predictions, locate suspicious regions, and prioritize manual review without requiring ground-truth annotations during model development.