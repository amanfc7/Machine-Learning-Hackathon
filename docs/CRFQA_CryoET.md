# CRF-QA on CryoET: Segmentation Quality Assessment Without Ground Truth

Technical documentation for the CryoET part of Challenge 1.8 (Rosalind Franklin Institute). It covers what was implemented, the mathematics behind each component, the results, and how to read every output and figure.

- Plan implemented: [CRF-QA Hackathon Execution Plan.pdf](CRF-QA%20Hackathon%20Execution%20Plan.pdf)
- Challenge: [PROBLEM_STATEMENT.md](PROBLEM_STATEMENT.md), organiser Q&A in [dataset_notes.txt](dataset_notes.txt)
- Code: [src/crfqa/](../src/crfqa/), config [configs/cryoet_vesicles.toml](../configs/cryoet_vesicles.toml)

---

## Contents

1. [Problem setting](#1-problem-setting)
2. [What the data look like](#2-what-the-data-look-like)
3. [Pipeline overview](#3-pipeline-overview)
4. [Pre-processing](#4-pre-processing)
5. [The diagnostic CRF energy](#5-the-diagnostic-crf-energy)
6. [Fixed weights and the ground-truth firewall](#6-fixed-weights-and-the-ground-truth-firewall)
7. [Spatial error maps](#7-spatial-error-maps)
8. [Expert-review triage](#8-expert-review-triage)
9. [Evaluation metrics](#9-evaluation-metrics)
10. [Results](#10-results)
11. [How to interpret the outputs](#11-how-to-interpret-the-outputs)
12. [Limitations and next steps](#12-limitations-and-next-steps)
13. [Reproduction and code map](#13-reproduction-and-code-map)

---

## 1. Problem setting

Each tomogram $x$ (a 3D volume, $Z \times 512 \times 512$ voxels) comes with $K = 8$ candidate binary segmentations $y_1, \dots, y_K$ of synaptic vesicles. We need to:

1. **rank** the candidates of each tomogram from best to worst, without ground truth;
2. produce **spatial maps** that show where the chosen segmentation is probably wrong;
3. **prioritise** tomograms and regions for expert review.

Ground truth (GT) exists for only 5 of the 47 tomograms (CryoET008, 020, 024, 030, 042). **The method has no dependency on this GT.** Nothing is trained, fitted, tuned or selected on it. The GT is read only by a separate validation stage that runs after all method outputs have been written (§6).

Quality is measured by the Dice coefficient against GT:

$$
\mathrm{Dice}(y, g) = \frac{2\,|y \cap g|}{|y| + |g|}.
$$

The organisers' submission format is a CSV with a single `file` column that lists each tomogram's variants in ranked order (best first).

---

## 2. What the data look like

These findings come from [scripts/analyze_cryoet_data.py](../scripts/analyze_cryoet_data.py) (plots in `results/cryoet_data_analysis/plots/`). They drove the design.

| Finding | Evidence | Consequence for the method |
|---|---|---|
| The candidates are **degraded copies of the GT**: 20/40 under-segmented (precision = 1, recall 0.65–0.82), 10/40 over-segmented (recall = 1), 10/40 speckle noise (more than 1000 tiny components). | A05 | Errors are either *boundary shifts* or *spurious fragments*. Both can be detected from image evidence. |
| **Dice range per tomogram is very narrow** (about 0.79 to 0.90). | A05 right, plot 05 | Ranking is hard. Small energy differences decide the order. |
| The **GT labels membrane shells**, rings about 4 voxels thick, not filled vesicles. | A08, A10 | Each label boundary sits on a sharp intensity step (dark membrane against brighter lumen/cytoplasm). |
| The **gradient magnitude peaks exactly at the GT boundary** (≈1.2–1.4× background). | A08 right | Basis of the boundary-optimality edge term (§5.3). |
| **Missing wedge**: vesicle tops and bottoms are absent and structures are smeared along $z$. | A10 | The $z$ direction is down-weighted, and boundary moves are only tested in-plane. |
| GT component sizes are **bimodal**: real vesicles at 10³–10⁴ voxels, plus many 1–10 voxel fragments. | A06, A07 | Fragment penalties must be *relative* (fraction of mass), because the GT also has fragments. |
| Intensity ranges differ strongly between tomograms. | A03 | Per-tomogram percentile clipping and z-scoring are needed. |

**Important caveat from the organisers.** Because every candidate is a degraded copy of the same GT, a vote across candidates approximately *recovers* the GT. The organisers said this goes against the purpose of the challenge, since in practice there are only a few predictions of varying quality. We therefore always report **image-only** variants that never use the other candidates, next to the consensus-based ones.

---

## 3. Pipeline overview

```
 ═══════════════════════ METHOD (never reads ground truth) ═══════════════════════
 tomogram x ──► normalise ──► contrast model ──► φ_cons, φ_app, φ_edge, φ_phys  (per candidate)
 8 candidates ┘                                                         │
                                         fixed weights w = (¼, ¼, ¼, ¼) ▼
              rankings + submission CSV ── selected candidate k* = argmin E per tomogram
                                                                        │
              edge residual + mean-field belief shift → heatmap (.mrc), Top-3 ROIs
              risk score → triage queue
 ═════════════════ VALIDATION (only stage that reads sample_groundtruth/) ═════════
              Dice of all candidates, ablation of term subsets,
              voxel AUROC / triage efficiency / ROI capture of the maps
                                                                        ▼
                                       reports, plots, dashboard
```

---

## 4. Pre-processing

([loaders.py](../src/crfqa/loaders.py), [crf_energy.py](../src/crfqa/crf_energy.py) `ContrastModel`)

**Normalisation.** Clip to the 1st–99th percentile $[p_1, p_{99}]$ and z-score:

$$
\tilde x_i = \frac{\mathrm{clip}(x_i, p_1, p_{99}) - \mu}{s}.
$$

**Anisotropic smoothing and gradients.** With $\boldsymbol\sigma_s = (0.5, 1, 1)$ voxels in $(z, y, x)$, less smoothing along the smeared $z$ axis:

$$
I = G_{\boldsymbol\sigma_s} * \tilde x, \qquad g_i = \big\| \nabla (G_{\boldsymbol\sigma_s} * \tilde x) \big\|_i .
$$

**Robust edge scale.** In low-dose cryoET almost all voxels are noise-dominated. The median gradient magnitude is therefore a robust (MAD-like) noise scale. The Potts bandwidth is

$$
\sigma = c \cdot \operatorname{median}_i(g_i), \qquad c = 1 \text{ (plan default, not tuned)} .
$$

**Contrast-sensitive face affinity.** For every face $f = (i, j)$ between 6-neighbours along axis $a$:

$$
\alpha_f = \exp\!\left( -\frac{\max(g_i, g_j)^2}{2\sigma^2} \right) \in (0, 1].
$$

$\alpha_f \approx 1$ means a flat region (cutting there is suspicious). $\alpha_f \approx 0$ means a strong edge (cutting there is plausible). Axis weights $\omega = (\omega_z, \omega_y, \omega_x) = (0.5, 1, 1)$ down-weight $z$ faces because of the missing wedge.

---

## 5. The diagnostic CRF energy

In a CRF the posterior of a labelling is a Gibbs distribution:

$$
P(y_k \mid x) = \frac{1}{Z(x)} \exp\!\big(-E_w(y_k \mid x)\big)
\;\;\Rightarrow\;\;
\log P(y_a \mid x) - \log P(y_b \mid x) = E_w(y_b \mid x) - E_w(y_a \mid x).
$$

The partition function $Z(x)$ depends only on the image, so it **cancels when comparing candidates of the same tomogram**. We never need it: lower energy means a more probable, better segmentation. The energy decomposes into four potentials:

$$
E_w(y_k \mid x) = w_1\,\varphi_{\text{cons}} + w_2\,\varphi_{\text{app}} + w_3\,\varphi_{\text{edge}} + w_4\,\varphi_{\text{phys}} .
$$

Every potential is "lower = better". Because only within-tomogram differences matter, any positive per-tomogram rescaling of a potential leaves the ranking unchanged. We use this freedom to normalise the potentials (below and §6.1).

### 5.1 Leave-one-out consensus unary $\varphi_{\text{cons}}$

**Outlier-down-weighted model weights.** Let $a_k = \frac{1}{K-1}\sum_{j \ne k} \mathrm{Dice}(y_k, y_j)$ be the mean agreement of candidate $k$. Initialise

$$
\pi_k \propto \exp\!\left(\frac{a_k - \max_j a_j}{T_0}\right), \quad T_0 = \max(\operatorname{std}(a), 0.05),
$$

then iterate twice: $C = \sum_k \pi_k y_k$, $\;d_k = \overline{|y_k - C|}$, $\;\pi_k \propto \exp\!\big(-(d_k - \min_j d_j)/T\big)$ with $T = \max(\operatorname{std}(d), 0.01)$. Candidates that disagree with the weighted ensemble lose influence.

**Leave-one-out consensus** (candidate $k$ never votes for itself):

$$
P_{-k,i} = \frac{\sum_{j \ne k} \pi_j\, y_{j,i}}{\sum_{j \ne k} \pi_j} \in [0, 1].
$$

**Potential:** cross-entropy against the consensus, normalised by the expected foreground size so that it is comparable across tomograms:

$$
\varphi_{\text{cons}}(y_k) = -\frac{1}{\sum_i P_{-k,i}} \sum_i \Big[ y_{k,i} \log P_{-k,i} + (1 - y_{k,i}) \log (1 - P_{-k,i}) \Big],
$$

with $P$ clipped to $[10^{-5}, 1 - 10^{-5}]$. Speckle voxels that no other model labels cost $\approx -\log 10^{-5} \approx 11.5$ each, so noise is punished strongly.

### 5.2 Unsupervised appearance unary $\varphi_{\text{app}}$

Two class-conditional Gaussian mixture models (2 components each, 15 EM iterations, variance floor $0.05^2$) are fitted on the smoothed image $I$. They use only **high-confidence consensus cores**: foreground voxels with $P_{-k,i} \ge 0.8$ and background voxels with $P_{-k,i} \le 0.2$.

$$
p(I \mid c) = \sum_{m=1}^{2} \lambda_{c,m}\, \mathcal N(I;\, \mu_{c,m}, s^2_{c,m}), \qquad c \in \{\text{fg}, \text{bg}\}.
$$

The appearance energy is the negative log-likelihood of the labelling, $\sum_i -\log p(I_i \mid y_i)$. Up to a candidate-independent constant, this equals the negative log-likelihood ratio summed over the candidate's foreground:

$$
\sum_i -\log p(I_i \mid y_{k,i}) = \text{const} - \sum_{i:\, y_{k,i}=1} \ell_i,
\qquad \ell_i = \log p(I_i \mid \text{fg}) - \log p(I_i \mid \text{bg}),
$$

$$
\varphi_{\text{app}}(y_k) = -\frac{1}{\sum_i P_{-k,i}} \sum_{i:\,y_{k,i}=1} \ell_i .
$$

**Interpretation.** Over-segmentation adds voxels that look like background ($\ell_i < 0$, energy goes up). Under-segmentation drops voxels that look like membrane ($\ell_i > 0$ lost, energy goes up).

### 5.3 Contrast-sensitive Potts edge term $\varphi_{\text{edge}}$ (local-optimality form)

The classical Potts pairwise energy sums the face affinities over all label transitions:

$$
E_{\text{Potts}}(y) = \sum_{a} \omega_a \sum_{f=(i,j) \text{ along } a} \alpha_f\, [y_i \ne y_j].
$$

Used directly, this sum mostly measures **boundary length**. Eroded masks have shorter boundaries and win, regardless of where the boundary sits (ρ ≈ 0.03 with Dice on the GT subset). We therefore use the **mean penalty per boundary face**

$$
\bar E(y) = \frac{\sum_a \omega_a \sum_f \alpha_f [y_i \ne y_j]}{\sum_a \omega_a \sum_f [y_i \ne y_j]},
$$

and ask whether the candidate's boundary is a **local minimum** of $\bar E$ under one-voxel boundary moves:

$$
\boxed{\;\varphi_{\text{edge}}(y) = \bar E(y) - \min\big( \bar E(y \ominus B),\; \bar E(y \oplus B) \big)\;}
$$

Here $\ominus$ and $\oplus$ are binary erosion and dilation with the **in-plane** 4-connected cross $B$. There are no $z$ moves, because the missing wedge makes $z$ boundaries unreliable.

- $\varphi_{\text{edge}} < 0$: moving the boundary in *either* direction places it on weaker edges, so the boundary sits on the membrane edge. This is what a correct segmentation looks like (verified on synthetic data in the tests).
- $\varphi_{\text{edge}} > 0$: shrinking or growing the mask would align it better with image edges. This is the signature of an eroded or dilated candidate.

This term uses **only the image and the candidate itself**. It is the strongest image-only signal (ρ ≈ 0.49 with Dice).

### 5.4 CryoET physics / higher-order clique potential $\varphi_{\text{phys}}$

Label the 6-connected components $c$ of $y$, with voxel count $V_c$ and surface area $A_c$ (number of exposed voxel faces). The sphericity is

$$
\psi_c = \frac{\pi^{1/3} (6 V_c)^{2/3}}{A_c} \in (0, 1] \quad (\psi = 1 \text{ for a perfect sphere}).
$$

$$
\varphi_{\text{phys}}(y) =
\underbrace{\frac{\sum_{c:\,V_c < 20} V_c}{\sum_c V_c}}_{\text{fragments}}
+ \underbrace{\frac{\sum_{c:\,V_c > 16000} V_c}{\sum_c V_c}}_{\text{merged blobs}}
+ \underbrace{\frac{\sum_{c:\,V_c \ge 200} V_c \max(0,\, 0.55 - \psi_c)}{\sum_{c:\,V_c \ge 200} V_c}}_{\text{sphericity deficit}} .
$$

The bounds have physical meaning. At 15.84 Å per voxel, a 50 nm vesicle is about 16 000 voxels, so larger components are likely merged. Fragments under 20 voxels are noise-sized. These terms flag systematic failure modes even when all models agree on an artefact.

### 5.5 Within-tomogram standardisation

Before weighting, each potential is standardised across the $K$ candidates of the same tomogram:

$$
z_{k,t} = \frac{\varphi_{k,t} - \operatorname{median}_j \varphi_{j,t}}{\operatorname{std}_j \varphi_{j,t}},
\qquad
E_w(y_k) = \sum_{t=1}^4 w_t\, z_{k,t}.
$$

This makes the weights comparable across terms with very different raw scales. Because $Z(x)$ cancels, it does not change what a single term ranks.

---

## 6. Fixed weights and the ground-truth firewall

([ranker.py](../src/crfqa/ranker.py), [validation.py](../src/crfqa/validation.py), [pipeline.py](../src/crfqa/pipeline.py))

### 6.1 No learned parameters

The term weights are **fixed a priori** in the config (`[energy] term_weights`), with equal weight by default:

$$
w = (w_{\text{cons}}, w_{\text{app}}, w_{\text{edge}}, w_{\text{phys}}) = (\tfrac14, \tfrac14, \tfrac14, \tfrac14),
\qquad E(y_k) = \sum_t w_t\, z_{k,t}.
$$

Equal weights are the natural uninformed choice *because* of the within-tomogram standardisation (§5.5): every term has unit spread across the candidates, so equal weights mean equal influence. Every other hyperparameter comes from the execution plan, the original sample implementation, or physics (vesicle size at 15.84 Å per voxel). None was tuned on the sample GT.

### 6.2 The ground-truth firewall

The pipeline is split so that GT independence holds **by construction**:

1. **Method stages** (`score_volume`, `map_volume`, ranking, submission, risk, ROIs) load only the tomogram and the candidate masks. They never open `sample_groundtruth/`.
2. **Validation stage** ([validation.py](../src/crfqa/validation.py)) is the only code that reads GT. It runs after the submission, rankings, heatmaps, ROIs and triage queue are final, and nothing it computes feeds back.
3. A unit test hides the GT folder, reruns the pipeline, and asserts that the submission CSV and ROIs are **byte-identical** with and without GT.
4. `--no-validation` runs the method without touching the GT at all.

Because nothing is fitted, the validation numbers for CRF-QA and its ablations need no cross-validation: every GT tomogram is a genuine test case. The one exception is the comparison method CRF-QA (calibrated) (§6.4), which is fitted to GT and therefore evaluated leave-one-volume-out.

### 6.3 Ablation methods (validation only)

| Method | Terms | Weights |
|---|---|---|
| Consensus-only | φcons | — |
| Appearance-only / Edge-only / Physics-only | one term | — |
| Image-only CRF | φapp, φedge, φphys | equal (⅓ each) |
| **CRF-QA** (the submitted method) | all four | equal (¼ each) |
| CRF-QA (calibrated) (comparison, uses GT) | all four | fitted to GT Dice, §6.4 |

### 6.4 Calibrated comparison: CRF-QA (calibrated)

To show what fitting the weights to ground truth would buy, the experiment also contains a **calibrated** variant of the same energy. It is a separate method and the only part of the pipeline that is fitted to GT. It runs inside the validation stage, after the GT-free outputs are final, and writes its own submission file (`submission_<dataset>_rankings_calibrated.csv`). The GT-free submission and the firewall test (§6.2) are unaffected.

**Model.** The same standardised features $z_{k,t}$ (§5.5), with non-negative weights $w \ge 0$ learned by pairwise logistic ranking (RankNet). For a GT volume $v$, every pair of candidates where $i$ has higher Dice than $j$ should get lower energy, i.e. $w^\top (z_j - z_i) > 0$:

$$
\mathcal L(w) = \frac{1}{|V|}\sum_{v \in V} \frac{\sum_{(i,j)} g_{ij}\, \log\!\big(1 + e^{-w^\top (z_j - z_i)}\big)}{\sum_{(i,j)} g_{ij}} + \lambda \lVert w \rVert^2,
\qquad g_{ij} = \mathrm{Dice}_i - \mathrm{Dice}_j > 10^{-4}.
$$

- **Pair weights** $g_{ij}$: confusing two near-identical candidates costs little; confusing a good and a bad one costs a lot.
- **Every GT volume counts equally**, whatever its number of candidate pairs.
- **$\lambda = 10^{-2}$** keeps $\lVert w \rVert$ finite. Only the direction of $w$ matters for ranking, so $w$ is reported normalised to sum 1.
- **$w \ge 0$** keeps every term a penalty, which also makes the weights interpretable. Optimised with L-BFGS-B.

**Honest evaluation: leave-one-volume-out.** Each GT volume is ranked with weights fitted on the *other* GT volumes only. The reported metrics are the mean over these held-out volumes. This needs at least 2 GT volumes; with 2 (placenta), every fold is fitted on a single volume. The calibrated submission uses weights fitted on *all* GT volumes, so its rankings of the GT volumes themselves are in-sample.

## 7. Spatial error maps

([spatial.py](../src/crfqa/spatial.py)) Maps are computed for the **selected** candidate $y^* = y_{k^*}$ with $k^* = \arg\min_k E(y_k)$, the one an expert would actually review. The selection never involves GT.

### 7.1 Edge residual map

The local Potts energy at each voxel, i.e. how suspicious the label cuts touching voxel $i$ are:

$$
e_i = \sum_{a} \omega_a \sum_{j \in \mathcal N_a(i)} \alpha_{(i,j)}\, [y^*_i \ne y^*_j].
$$

It is high where the predicted boundary crosses a flat intensity region, i.e. a boundary that is not on a membrane edge.

### 7.2 Mean-field belief shift

A fast mean-field approximation $Q$ of a CRF built from image and consensus evidence:

- **Unary logit** (consensus prior plus appearance), clipped to $\pm 8$:
  $$ u_i = \log\frac{P_{-k^*,i}}{1 - P_{-k^*,i}} + \ell_i $$
- **Edge gate**, so smoothing does not leak across membranes: $\gamma_i = \exp(-g_i^2 / 2\sigma^2)$
- **5 updates** with a separable anisotropic Gaussian kernel $G_{\boldsymbol s}$, $\boldsymbol s = (0.5, 1.5, 1.5)$, strength $\beta = 2$:
  $$ Q^{(0)} = \mathrm{sigmoid}(u), \qquad Q^{(t+1)} = \mathrm{sigmoid}\Big(u + \beta\, \gamma \odot \big(G_{\boldsymbol s} * (2Q^{(t)} - 1)\big)\Big). $$

The **belief shift** is the KL divergence from the CRF belief to the (one-hot) prediction. For a one-hot $y^*$ it reduces to

$$
b_i = D_{\mathrm{KL}}\big(\mathbb 1_{y^*_i} \,\|\, Q_i\big) = -\log Q_i(y^*_i).
$$

It is high where the local evidence strongly favours the opposite label.

### 7.3 Combined heatmap

Each map is scaled to $[0,1]$ by its 99.5th percentile and the two are averaged:

$$
H_i = \tfrac12\, \mathrm{clip}\!\Big(\frac{e_i}{q_{99.5}(e)}\Big) + \tfrac12\, \mathrm{clip}\!\Big(\frac{b_i}{q_{99.5}(b)}\Big).
$$

The heatmaps are exported as float16 `.mrc` files with the physical voxel size (15.84 Å), so they open in IMOD, ChimeraX or napari.

**Baseline map.** For comparison: the Bernoulli entropy of the full ensemble, $h_i = -p_i \log_2 p_i - (1-p_i)\log_2(1-p_i)$ with $p = \sum_k \pi_k y_k$. This is pure model disagreement.

---

## 8. Expert-review triage

([triage.py](../src/crfqa/triage.py))

### 8.1 Tier 1: tomogram risk score

Within-tomogram standardisation (§5.5) removes between-tomogram differences, so risk uses a **dataset-wide robust z-score** per term over all $47 \times 8$ candidates:

$$
\hat z_{k,t} = \frac{\varphi_{k,t} - \operatorname{median}_{\text{all}}(\varphi_t)}{1.4826\, \operatorname{MAD}_{\text{all}}(\varphi_t)},
\qquad E^{g}_k = \sum_t w_t\, \hat z_{k,t}.
$$

$$
\mathrm{Risk}(x) = \frac{\operatorname{Var}_k E^g_k}{\operatorname{sd}(\operatorname{Var})} + \lambda\, \frac{\min_k E^g_k}{\operatorname{sd}(\min)}, \qquad \lambda = 1 .
$$

- High **variance**: the candidates disagree strongly, so the choice matters and is uncertain.
- High **minimum energy**: even the best candidate violates image or physics priors, so all models may be failing systematically.

Both parts are scaled by their spread across tomograms, so that $\lambda$ is interpretable.

### 8.2 Tier 2: Top-3 ROI proposals

The heatmap is mean-pooled by a factor of 4 per axis. A 3D integral image $S$ then gives the sum of any window in $O(1)$:

$$
\textstyle\sum_{\text{box}} = S_{z_2y_2x_2} - S_{z_1y_2x_2} - S_{z_2y_1x_2} - S_{z_2y_2x_1} + S_{z_1y_1x_2} + S_{z_1y_2x_1} + S_{z_2y_1x_1} - S_{z_1y_1x_1}.
$$

All $64^3$-voxel windows are scored by mean heat. The best one is taken, every window that would overlap it is suppressed, and this repeats 3 times. The result is three disjoint boxes per tomogram, each about 1% of a typical volume.

---

## 9. Evaluation metrics

([metrics.py](../src/crfqa/metrics.py)) All metrics are computed on the GT tomograms.

**Ranking fidelity** (per tomogram, then averaged):

| Metric | Definition | Range / chance level |
|---|---|---|
| Spearman ρ | Pearson correlation of ranks of $-E$ and Dice | −1…1, chance 0 |
| Kendall τ | (concordant − discordant pairs) / pairs | −1…1, chance 0 |
| Top-1 accuracy | $[\arg\min_k E_k = \arg\max_k \mathrm{Dice}_k]$ | 0/1, chance $1/8 = 0.125$ |
| Dice regret | $\max_k \mathrm{Dice}_k - \mathrm{Dice}_{\arg\min E}$ | ≥ 0, 0 is perfect |
| NDCG | $\frac{\sum_r \text{gain}_{(r)} / \log_2(r+1)}{\text{ideal}}$, gain $=$ Dice $-$ min Dice | 0…1, 1 is perfect |

**Error localisation.** The true error map is $\epsilon = y^* \oplus g$ (XOR: false positives plus false negatives). The **voxel AUROC** of a map $M$ is $P(M_i > M_j \mid \epsilon_i = 1, \epsilon_j = 0)$, computed from 1024-bin histograms. 0.5 is chance, 1 is perfect.

**Triage efficiency.** Sort voxels by decreasing $M$. The curve shows the cumulative fraction of error voxels captured against the fraction of volume inspected. Random inspection gives the diagonal. We also report capture at a 5% inspection budget, the fraction of errors inside the Top-3 ROIs, and the ROI error-density ratio (error density inside ROIs ÷ overall error density).

---

## 10. Results

Run: 47 tomograms × 8 candidates, 3 workers. Fixed equal weights, $c = 1$, nothing fitted to ground truth. Numbers are from `results/cryoet_crfqa/`; the 5 GT tomograms are used **only** to compute the metrics below.

### 10.1 Ranking (5 GT tomograms, validation only)

| Method | Spearman ρ | Kendall τ | Top-1 | Dice regret | NDCG |
|---|---|---|---|---|---|
| Consensus-only | 0.64 | 0.49 | 0.40 | 0.011 | 0.94 |
| Appearance-only | 0.38 | 0.24 | 0.00 | 0.025 | 0.89 |
| Edge-only | 0.50 | 0.36 | 0.00 | 0.039 | 0.84 |
| Physics-only | 0.38 | 0.29 | 0.00 | 0.056 | 0.81 |
| Image-only CRF (app + edge + phys) | 0.69 | 0.49 | 0.40 | 0.006 | 0.94 |
| **CRF-QA (all four, ¼ each)** | **0.70** | **0.53** | **0.60** | **0.002** | **0.95** |
| CRF-QA (calibrated), leave-one-out | 0.70 | 0.51 | 0.40 | 0.006 | 0.95 |
| Random (expected) | 0.00 | 0.00 | 0.125 | — | — |

Calibrated weights fitted on all 5 GT tomograms: consensus 0.32, appearance 0.34, edge 0.35, physics 0.00. Per fold the weights are stable (consensus 0.24–0.34, appearance 0.28–0.40, edge 0.31–0.36, physics 0–0.06; plot 04).

Per tomogram, CRF-QA reaches ρ = 0.93 (008), 0.74 (020), 0.36 (024), 0.69 (030) and 0.76 (042). It picks the true best candidate in 020, 030 and 042; in 008 and 024 it misses by 0.007 and 0.003 Dice.

**How to read this table**

- **Every combined method beats chance by a wide margin.** The best pick is found almost 5× more often than at random (0.60 vs 0.125). When the pick is wrong, it costs on average only 0.002 Dice; the Dice spread within a tomogram is about 0.09.
- **No single term is enough.** The best single term (consensus) has ρ = 0.64. Each image term alone is weak (0.38–0.50), and none of them ever selects the best candidate by itself (Top-1 0). Summed, they reach ρ = 0.69, because each term catches a different failure mode: edge sees eroded and dilated masks, physics sees speckle, appearance sees systematic intensity mistakes.
- **The image-only CRF is as good as consensus voting** (ρ 0.69 vs 0.64, regret 0.006 vs 0.011) without looking at the other candidates. This matters because consensus profits from this dataset's construction (every candidate is a degraded copy of the same GT, §12).
- **Calibration buys nothing on CryoET.** Held out, the calibrated energy has the same ρ (0.70) and selects slightly worse (Top-1 0.40 vs 0.60, regret 0.006 vs 0.002). The fitted weights are close to equal for consensus, appearance and edge. The only real change is that physics is dropped: consensus already punishes speckle strongly (§5.1), so the physics term is redundant once both are present. So equal weights are already near the best that 5 GT tomograms can identify.
- **The fixed-weight numbers are honest out-of-sample numbers.** Earlier versions calibrated the weights and the edge scale $c$ on the same 5 tomograms. Both have been removed, so none of the numbers above saw the GT in any way.
- **Statistical caution.** With 5 tomograms and 8 candidates each, one tomogram changes Top-1 by 0.2. "All combined methods ≫ random" and "image-only ≈ consensus" are robust; the exact order of the top three is not.
- **CryoET024 is the hardest tomogram.** Every term is weak there (plot 03), but the selected candidate is still within 0.003 Dice of the best.

### 10.2 Error localisation (selected candidate, GT tomograms)

| Map | Mean voxel AUROC (min–max) | Error captured in top 5% of voxels |
|---|---|---|
| CRF-QA heatmap | 0.993 (0.987–0.996) | 99.7% |
| Mean-field belief shift | 0.998 | 100% |
| Ensemble entropy (baseline) | 0.998 | 100% |
| Edge residual (image only) | 0.544 (0.540–0.551) | 14% |

| | 008 | 020 | 024 | 030 | 042 |
|---|---|---|---|---|---|
| % volume in Top-3 ROIs | 2.9 | 2.7 | 2.8 | 3.1 | 3.0 |
| % true errors in Top-3 ROIs | 43 | 33 | 13 | 18 | 33 |

**How to read this**

- **The near-perfect AUROC values are mostly consensus leakage, not a sign of an exceptionally good method.** The trivial ensemble-entropy baseline scores the same (0.998). Because every candidate is a degraded copy of the GT, the voxels where the selected candidate is wrong are exactly where the other candidates disagree with it. On real, independent predictions this would not hold. Present the belief-shift and heatmap numbers as an *upper bound under this dataset's construction*.
- The **edge residual** is the honest image-only localisation signal, and per voxel it is only slightly better than chance (0.54). In noisy cryoET the boundary of a *good* candidate also crosses many low-contrast faces. The residual is a weak *per-voxel* signal, even though in aggregate (§5.3) it ranks candidates well.
- **ROIs.** The three disjoint 64³ boxes cover about 3% of the volume yet contain 13–43% of all errors. That is a **4–15× concentration** of errors compared with inspecting random regions, which is the practical value for an expert with limited time.
- The "top-5%" capture is high partly because errors are sparse (0.1–1% of voxels). The zoomed panel of plot 11 (first 10% of volume) is the informative view.

### 10.3 Tomogram triage

The queue (`triage_queue.csv`, plot 08) puts CryoET040, 016, 010, 046 and 037 first. The 5 GT tomograms sit at positions 12, 24, 25, 26 and 35 of 47, i.e. none of them is flagged as high risk. That is consistent with their candidates all being reasonable (best Dice 0.878–0.900). On these 5, the risk score does **not** predict the best achievable Dice (Spearman 0.0, n = 5). With this few points and such a narrow Dice range, the risk score can only be validated qualitatively: it flags tomograms where the candidates disagree or all violate priors, which is the stated intent. Treat it as a *review-ordering heuristic*, not a calibrated quality predictor.

---

## 11. How to interpret the outputs

### 11.1 Files (`results/cryoet_crfqa/`)

| File | Content and how to use it |
|---|---|
| `submission_cryoet_rankings.csv` | **Organiser submission (GT-free).** Single `file` column; rows grouped by tomogram, ordered best → worst by CRF energy. |
| `submission_cryoet_rankings_calibrated.csv` | Same format, ordered by the calibrated energy (weights fitted on all GT tomograms, §6.4). Written only when GT is present. For comparison, not the GT-free result. |
| `candidate_rankings.csv` | One row per candidate: raw potentials `phi_*`, diagnostics (`potts_mean`, `potts_eroded`, `potts_dilated`, `fragment_fraction`, `merged_fraction`, `sphericity_deficit`, `components`, `foreground_fraction`, …), `energy`, `rank` (1 = best), `energy_calibrated`, `rank_calibrated`, and `dice`/`dice_rank` for GT tomograms. Use the diagnostics to explain *why* a candidate ranked low (e.g. high `fragment_fraction` means speckle; `potts_dilated < potts_mean` means the mask is too small). |
| `triage_queue.csv` | One row per tomogram, sorted by `review_priority` (1 = review first): `risk_score`, its two components, the selected candidate, its heatmap 99th percentile, and the three ROIs as `z..–.. y..–.. x..–..` voxel ranges. |
| `ablation_table.csv` | §10.1 table. |
| `localization_metrics.csv` | Per GT tomogram × map: AUROC, capture at 5%, ROI capture and ROI volume fraction. |
| `evaluation_summary.json` | Everything above plus how the GT was used (`ground_truth_usage`), the fixed weights, the ROIs for every tomogram, and the full config used. |
| `error_maps/<id>_heatmap.mrc` | 3D heatmap $H$ (§7.3), float16, voxel size 15.84 Å. Open with the tomogram in IMOD/ChimeraX/napari. Bright regions are where to look. |
| `previews/`, `cache/` | Small 2D previews for plotting and per-tomogram caches (safe to delete; they will be recomputed). |

### 11.2 Result figures (`results/cryoet_crfqa/plots/`)

| Figure | What it shows | How to read it |
|---|---|---|
| **01** ablation ranking metrics | §10.1 table as bars | Longer bars are better (except regret). Compare against the grey random row. The hatched bar is the GT-fitted CRF-QA (calibrated). |
| **02** energy vs Dice per term | Scatter per term (rows) × GT tomogram (columns); ring = true best candidate | A good term shows a falling cloud (low energy, high Dice) with the ring at the far left. ρ in the corner. The bottom row is the full CRF-QA energy. |
| **03** term rank-correlation heatmap | Spearman ρ of each term per tomogram, plus mean | Red = term agrees with Dice, blue = term inverted. Shows which terms are reliable and where; every term is weak on 024. |
| **04** calibrated weights | Weights of CRF-QA (calibrated) per leave-one-out fold (pale) and fitted on all GT (outlined); boxplots when there are many folds | Similar bars across folds mean the calibration is stable. Compare with the dotted ¼ line, the fixed CRF-QA weight. A weight at 0 means that term adds nothing once the others are present. |
| **05** selected-candidate Dice | Grey dots = all 8 candidates' Dice; markers = candidate chosen by each method | A marker on the top dot is a perfect choice. Distance below the top dot is the regret. |
| **06** energy breakdown | Stacked contributions $w_t z_{k,t}$ per candidate, rank #1 on top; tick = total | Bars left of 0 are terms that *favour* the candidate. Shows *why* a candidate won or lost. |
| **07** all-tomograms energy matrix | CRF energy for every candidate (★ = selected) | Blue = better than the tomogram's median candidate. Rows with one strongly blue and one strongly red cell are easy decisions; uniform rows are uncertain. |
| **08** triage queue | Risk per tomogram (red = has GT) and its two components | Top-right in the scatter means disagreement *and* systematic failure, so review first. |
| **09** risk vs GT | Risk against 1 − best Dice and against regret | Qualitative check only (n = 5); see §10.3. |
| **10** localisation ROC | ROC per GT tomogram and mean; AUROC in the legend | Further top-left is better; the diagonal is chance. Note that the entropy baseline (dashed) ≈ heatmap, i.e. leakage (§10.2). |
| **11** triage efficiency | % of errors captured vs % of volume inspected | Steeper is better; the diagonal is random inspection. The right panel zooms into the first 10%. |
| **12** localisation summary | AUROC, top-5% capture, ROI coverage vs capture per tomogram (boxplots when there are more than 8 GT volumes) | In the ROI panel, a blue bar much taller than the grey bar means the ROIs concentrate errors. |
| **13** error overlays | Tomogram slice; selected mask (blue contour); true FP (orange) / FN (blue); edge residual; belief shift; heatmap + ROIs | On GT tomograms: the hot areas should coincide with the orange/blue error pixels. On unannotated high-risk tomograms the third panel shows where the other candidates disagree with the selection instead of GT. Solid ROI box = ROI intersects this slice. |
| **14** heatmap MIP gallery | Max projection of the heatmap for the 12 highest-risk tomograms, with ROIs | A quick overview of where problems cluster in each volume. |
| **15** feature space | Correlation between potentials; consensus vs image-only energy | Low correlation between terms means complementary information. Right: GT candidates coloured by Dice; good candidates sit bottom-left. |
| **16** dashboard screenshot | Static render of the interactive viewer | See §13. |

### 11.3 Data-analysis figures (`results/cryoet_data_analysis/plots/`)

| Figure | What it shows |
|---|---|
| A01 | Tomogram depth, noise level (MAD gradient σ) and candidate foreground fraction (min–max, median; ★ = GT) |
| A02 | Central slice of every tomogram |
| A03 | Normalised intensity histograms and raw intensity ranges, showing large inter-tomogram shifts |
| A04 | Pairwise Dice between candidates per tomogram, and two example 8×8 matrices |
| A05 | Degradation taxonomy: precision vs recall of every GT-tomogram candidate, and per-tomogram Dice |
| A06 | Component size distributions (all candidates vs GT; by degradation type) |
| A07 | GT morphology: sphericity vs size; size distribution of labelled shells |
| A08 | Intensity and gradient profile across the GT boundary, the empirical basis of φedge |
| A09 | Vesicle density vs depth in the slab |
| A10 | Orthogonal views through a GT vesicle, showing missing-wedge loss of tops and bottoms |
| A11 | Component count and fragment mass per candidate (bimodal: speckle candidates) |

---

## 12. Limitations and next steps

- **Tiny validation set.** Five GT tomograms give wide confidence intervals. No parameter is fitted to them any more, but the *design* of the potentials (e.g. the local-optimality edge form) was developed while looking at this dataset, so a small optimism cannot be excluded.
- **Consensus leakage.** Any consensus-based term or map benefits from the dataset's construction (degraded copies of one GT). For real deployment with independent models, rely on the image-only CRF and expect lower consensus performance.
- **GT itself is imperfect.** It was produced by deep learning plus sphericity/size filtering. Some true vesicles are missing and partial vesicles were removed, so a candidate can be "wrong" for agreeing with the image.
- **Edge residual is weak per voxel.** Better per-voxel image evidence (e.g. learned membrane-likelihood or a ridge/Hessian filter for the dark membrane) could replace the gradient-magnitude affinity.
- **Risk score is unvalidated quantitatively.** It needs more annotated tomograms.
- **Generalisation.** The same energy has been applied to 2D multi-class FIB-SEM and to 3D placenta sCT by swapping $\varphi_{\text{phys}}$ and the anisotropy settings; see [CRFQA_Datasets.md](CRFQA_Datasets.md).

---

## 13. Reproduction and code map

```bash
uv run python main.py --crfqa --config configs/cryoet_vesicles.toml --workers 3   # → results/cryoet_crfqa
uv run python main.py --crfqa --limit 2             # smoke run (CryoET is the default config)
uv run python scripts/analyze_cryoet_data.py        # data analysis → results/cryoet_data_analysis
uv run python -m src.crfqa.plots results/cryoet_crfqa   # redraw figures only
uv run streamlit run app/dashboard.py               # interactive triage viewer
uv run python -m unittest tests.test_cryoet_qa      # 14 tests
```

**Dashboard controls.** Click a tomogram in the queue; use the slider or ↑/↓ for $z$, `n`/`p` for the next/previous tomogram, and `1`/`2`/`3` or the buttons to jump to an ROI. The checkboxes toggle heatmap, prediction contour and GT contour. The right panel shows the energy breakdown.

| Module | Responsibility | Plan section |
|---|---|---|
| [config.py](../src/crfqa/config.py) + [cryoet_vesicles.toml](../configs/cryoet_vesicles.toml) | All hyperparameters | §5 blueprint `configs/` |
| [loaders.py](../src/crfqa/loaders.py) | Discovery, TIFF/MRC I/O, clip + z-score, MAD noise, MRC export | Phase 1 |
| [crf_energy.py](../src/crfqa/crf_energy.py) | Contrast model, φcons, φapp, φedge, φphys | §1, §2, Phase 1–2 |
| [spatial.py](../src/crfqa/spatial.py) | Edge residual, mean-field belief shift, heatmap, entropy baseline | §3, Phase 2 |
| [ranker.py](../src/crfqa/ranker.py) | Within-tomogram standardisation, fixed-weight energies, term-subset ablation, calibrated comparison (pairwise ranking fit, leave-one-volume-out) | Phase 3 |
| [validation.py](../src/crfqa/validation.py) | The only module that reads GT: Dice, localisation metrics, ROI capture | §5 |
| [datasets.py](../src/crfqa/datasets.py) | Per-dataset discovery, Zenodo remote-zip fetching, GT paths for validation | — |
| [triage.py](../src/crfqa/triage.py) | Risk score, integral-image Top-K ROIs, ROI capture | §3, Phase 3 |
| [metrics.py](../src/crfqa/metrics.py) | ρ, τ, Top-1, regret, NDCG, AUROC, triage curves | §5 |
| [plots.py](../src/crfqa/plots.py), [plot_style.py](../src/crfqa/plot_style.py) | All result figures | Phase 4 |
| [pipeline.py](../src/crfqa/pipeline.py) | Two-pass parallel, cached orchestration and exports | `run_pipeline.py` |
| [app/dashboard.py](../app/dashboard.py) | Interactive triage viewer | Phase 4 |
| [scripts/analyze_cryoet_data.py](../scripts/analyze_cryoet_data.py) | Exploratory data analysis | — |

Differences from the plan: the energy scorer is vectorised NumPy/SciPy instead of PyTorch (no GPU or torch needed; 20–60 s per tomogram); the config is TOML (standard-library parser) instead of YAML; the edge term uses the local-optimality form of §5.3 because the raw Potts sum is dominated by boundary length.
