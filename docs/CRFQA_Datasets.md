# CRF-QA on Placenta sCT and FIB-SEM

This doc extends [CRFQA_CryoET.md](CRFQA_CryoET.md) to the other two Challenge 1.8 datasets. It reuses the same energy, firewall, maps and triage, so it only describes what **changes** per dataset and what the results mean. Read the CryoET doc first for the maths (§5–§9 there).

| | CryoET (vesicles) | Human Placenta sCT | FIB-SEM lamella milling |
|---|---|---|---|
| Zenodo record | 24830753 | 24831145 | 24786597 |
| Data | 47 tomograms, 3D, anisotropic (missing wedge) | 20 tomograms, 512³, isotropic X-ray CT, 0.81 µm | 169 images, 2D, 1024 × 1536 |
| Labels | binary (vesicle membrane shells) | binary (tissue vs background/vessel lumen) | multi-class: 4 trench, 2 lamella, 1 band below lamella, 3 small regions |
| Candidates per volume | 8 | 10 | 4 (3 models + 1 proofread, anonymous slots A–D) |
| Ground truth (validation only) | `sample_groundtruth/`, 5 tomograms | `sample_groundtruth/`, 2 tomograms (WL011, WL019) | `key.csv` says which slot is proofread, for all 169 images |
| Config | [cryoet_vesicles.toml](../configs/cryoet_vesicles.toml) | [sct_placenta.toml](../configs/sct_placenta.toml) | [fibsem_lamella.toml](../configs/fibsem_lamella.toml) |
| Output | `results/cryoet_crfqa/` | `results/placenta_crfqa/` | `results/fibsem_crfqa/` |

---

## 1. Running it

```bash
# Download whatever is missing from Zenodo (remote zip: only the needed members are fetched), then run
uv run python main.py --crfqa --config configs/fibsem_lamella.toml --workers 2 --fetch
uv run python main.py --crfqa --config configs/sct_placenta.toml  --workers 1 --fetch
uv run python main.py --crfqa --config configs/cryoet_vesicles.toml --workers 3 --fetch
```

- `--fetch` uses [datasets.py](../src/crfqa/datasets.py). It reads the zip's central directory over HTTP range requests (`remotezip`) and downloads only the members matching `remote_members`, with retries. FIB-SEM also downloads `data.csv` and `key.csv`. Without `--fetch`, the pipeline expects the data under the config's `root`.
- Memory: placenta volumes are 512³ float32 (0.5 GB per image, plus 10 label volumes). They are streamed in 128-slice slabs, but each worker still needs about 3–4 GB. On a 16 GB machine use 1 worker (2 at most).
- Everything is cached per volume under `results/<dataset>_crfqa/cache/`. A rerun only recomputes what the config or code changed.

---

## 2. What is shared, what changes

The method is identical across datasets: four potentials, standardised within a volume, summed with **fixed equal weights ¼**; select argmin E; heatmap = ½ edge residual + ½ mean-field belief shift; risk score and Top-3 disjoint ROIs. **No parameter is fitted to any ground truth**, in any dataset. The GT firewall test runs for CryoET and FIB-SEM: hiding the GT (or `key.csv`) produces byte-identical rankings.

Every results table also contains **CRF-QA (calibrated)**. It is the same energy with weights fitted to the GT Dice by pairwise ranking, evaluated leave-one-volume-out (maths in [CRFQA_CryoET.md §6.4](CRFQA_CryoET.md#64-calibrated-comparison-crf-qa-calibrated)). It is a comparison that uses GT, with its own submission file `submission_<dataset>_rankings_calibrated.csv`; the GT-free outputs do not depend on it.

What changes is configuration and one potential:

| Setting | CryoET | Placenta | FIB-SEM | Why |
|---|---|---|---|---|
| Smoothing σ (z, y, x) | (0, 1, 1) | (1, 1, 1) | (0, 1, 1) | CT is isotropic; cryoET has a missing wedge; FIB-SEM is 2D (depth 1) |
| Pairwise axis weights | in-plane | (1, 1, 1) | in-plane | same reason |
| Boundary moves in φedge | in-plane | 3D | in-plane | the eroded/dilated comparison masks |
| φphys | vesicles (fragments, merges, sphericity) | **tissue topology** | **lamella layout** | dataset-specific prior, §3 |
| Classes | {1} | {1} | {1, 2, 3, 4}, inferred | multi-class handled one-vs-rest, §2.1 |
| Slab streaming | — | 128 slices | — | memory |
| Heatmap export | full resolution, .mrc | 2× block mean, .mrc | full resolution, .tif | file size |
| ROI window | 64³ | 64³ | 1 × 128 × 128 | 2D images |

### 2.1 Multi-class labels (FIB-SEM)

The four CRF potentials are defined for binary masks. For a label map $y$ with classes $C$, each class is scored one-vs-rest and the terms are macro-averaged:

$$
\varphi_t(y) = \frac{1}{|C|}\sum_{c \in C} \varphi_t\big([y = c]\big), \qquad t \in \{\text{cons}, \text{app}, \text{edge}\}.
$$

The physics term is evaluated once on the full label map (§3.2), because a layout prior is about the relation *between* classes. Dice in validation is also macro-averaged over classes; the error map is $y^* \neq g$ ("wrong class").

### 2.2 Slab streaming (placenta)

A 512³ volume is processed in 128-slice slabs read directly from the page-per-slice TIFFs.

- **Normalisation** uses global percentile and mean/std statistics from up to 64 slices sampled through the whole volume, so every slab is normalised identically.
- **Scores** are averaged over slabs, weighted by slab depth. Connected-component terms in φphys see one slab at a time, so a structure cut by a slab border counts as two components. This affects all candidates the same way and therefore cancels in the within-volume ranking.
- **Maps** are computed per slab and written into one 2× downsampled heatmap.

---

## 3. Dataset-specific physics potentials

### 3.1 Placenta: tissue topology prior

Tissue is a large connected solid perforated by vessels. Segmentation failures show up as "Swiss cheese": tiny islands of tissue floating in the lumen, and tiny enclosed holes inside solid tissue. With $s$ = `small_component_voxels` = 64 voxels (≈ (3.2 µm)³, below any real anatomical structure at this resolution):

$$
\varphi_{\text{phys}}(y) = \log\!\Big(1 + \frac{\#\{\text{islands} < s\}}{\text{Mvox}}\Big) + \log\!\Big(1 + \frac{\#\{\text{enclosed cavities} < s\}}{\text{Mvox}}\Big) + \frac{\text{mass in islands} < s}{\text{foreground mass}}.
$$

- The first term is a $\beta_0$-type (connected components) count, the second a $\beta_2$-type (enclosed cavities) count.
- Holes that touch the volume border are open pores, not cavities, and are not counted.
- Both counts are per megavoxel and log-compressed so that one bad candidate with thousands of islands cannot dominate the scale.

### 3.2 FIB-SEM: lamella layout prior

The scene has a fixed structure: one milled trench, one lamella inside it, one band directly below the lamella. On the full label map:

$$
\varphi_{\text{phys}}(y) = \underbrace{\frac{1}{|C|}\sum_c \Big(1 - \frac{|\text{largest component of } c|}{|c|}\Big)}_{\text{fragmentation}} + \underbrace{\log\!\Big(1 + \frac{\#\{\text{components} < 64 \text{ px}\}}{\text{Mpx}}\Big)}_{\text{speckle}} + 10 \sum_{(u, l)} \max\!\Big(0, \frac{\bar y_u - \bar y_l}{H}\Big).
$$

- **Fragmentation:** each structure should be a single region, so mass outside the largest component is penalised.
- **Speckle:** tiny regions of any class.
- **Layout:** for each configured pair (here lamella above band, `layout_above = [[2, 1]]`), the upper class's mean row $\bar y_u$ must be above the lower one's; $H$ is the image height. The factor 10 makes a full inversion as costly as heavy fragmentation. It was set a priori and not tuned.

---

## 4. FIB-SEM results

Run: 169 images × 4 slots, 2 workers. Validation reference: the proofread slot from `key.csv` (read only by [validation.py](../src/crfqa/validation.py)). Dice of the three model slots against the proofread: model_1 0.943, model_2 0.967, model_3 0.931 (means; per image 0.46–0.99).

**Important difference to the other datasets.** The reference is *one of the candidates*. "Top-1" therefore means "the proofread slot was ranked first", and the proofread candidate always has Dice 1. Chance Top-1 is 1/4.

### 4.1 Ranking (169 images, validation only)

| Method | Spearman ρ | Kendall τ | Top-1 | Selected Dice | Dice regret | NDCG |
|---|---|---|---|---|---|---|
| **Consensus-only** | **0.54** | **0.49** | **0.29** | **0.987** | **0.013** | **0.87** |
| Appearance-only | 0.08 | 0.07 | 0.24 | 0.957 | 0.043 | 0.80 |
| Edge-only | −0.13 | −0.10 | 0.15 | 0.963 | 0.037 | 0.78 |
| Physics-only | 0.24 | 0.19 | 0.28 | 0.980 | 0.020 | 0.83 |
| Image-only CRF | 0.14 | 0.11 | 0.27 | 0.975 | 0.025 | 0.82 |
| CRF-QA (all four) | 0.36 | 0.33 | 0.25 | 0.980 | 0.020 | 0.85 |
| CRF-QA (calibrated), leave-one-out | 0.51 | 0.46 | 0.25 | 0.984 | 0.016 | 0.87 |
| Random (expected) | 0.00 | 0.00 | 0.25 | — | — | — |

Rank of each slot under CRF-QA (count of images):

| Role | rank 1 | rank 2 | rank 3 | rank 4 |
|---|---|---|---|---|
| proofread | 42 | 59 | 34 | 34 |
| model_1 | 53 | 47 | 58 | 11 |
| model_2 | 39 | 22 | 58 | 50 |
| model_3 | 35 | 41 | 19 | 74 |

**How to read this**

- **CRF-QA orders the candidates correctly above chance (ρ 0.36) but does not find the proofread label more often than chance (Top-1 0.25).** The selected candidate still has a mean Dice of 0.980 against the proofread label, because all four labels are close.
- **The proofread label is not the "centre" of the ensemble.** model_1 has a *lower* consensus energy than the proofread label (median 0.07 vs 0.15) and is picked most often (53 times). The three models share the same biases, and the human proofreader corrected exactly those, so the proofread label disagrees with the models in a consistent way. A consensus term cannot recognise a correction that every model missed.
- **The physics prior separates good from bad, but not proofread from the best model.** model_2 and model_3 have speckle (median 0.64 small regions per megapixel), the proofread label and model_1 have none. No candidate ever violates the lamella-above-band layout, so that part of the prior is inactive on this data.
- **The image terms barely help here, and edge is inverted (ρ −0.13).** The labels differ mostly by a few pixels along the lamella and trench outlines. At 1024 × 1536 with σ = 1 px smoothing, the gradient evidence for such small shifts is weak. The proofread outlines may also follow a slightly different convention than the strongest image edge, e.g. a bright rim of the milled face.
- **Calibration helps the ordering, not the selection.** Fitted on GT and evaluated leave-one-out, the weights become consensus 0.70, physics 0.28, edge 0.02, appearance 0.00, with almost no variation over the 169 folds (plot 04). Spearman rises from 0.36 to 0.51 (close to consensus alone, 0.54), and regret falls from 0.020 to 0.016. Top-1 stays at chance (0.25). The calibration simply switches off the two image terms that carry no signal on FIB-SEM. No weighting of these four terms finds the proofread label, because none of them sees what the proofreader corrected.
- **The GT-free statement stays the same:** on FIB-SEM, the fixed-weight energy is a useful *filter* (it rarely picks a speckled or badly wrong label, regret 0.02) but not a *proofread detector*.

### 4.2 Error localisation

The 42 images where CRF-QA picked the proofread label have no errors, so localisation is undefined there; the numbers are over the other 127.

| Map | Median voxel AUROC | Median error captured in top 5% of pixels |
|---|---|---|
| CRF-QA heatmap | 0.988 | 97.7% |
| Mean-field belief shift | 0.987 | 98.0% |
| Ensemble entropy (baseline) | 0.999 | 100% |
| Edge residual (image only) | 0.777 | 58.6% |

- **Errors are thin bands along class boundaries.** Both the heatmap and the entropy baseline find them almost perfectly, because the four labels disagree exactly there. As in CryoET, this is mostly consensus.
- **The image-only edge residual is clearly informative on FIB-SEM (AUROC 0.78), much more than on CryoET (0.54).** Per pixel, the SEM image does show where the boundary is wrong; it is the *aggregate* edge energy that fails to rank candidates (§4.1).
- **ROIs.** Three disjoint 128 × 128 windows cover 3.1% of the image and contain 10.7% of the errors on average (median 4.8%), i.e. about 3.5× random. That is weaker than in CryoET, because the errors are long thin bands spread along the full height of the lamella, which a few square windows cannot cover. For this dataset, a boundary-following review (plot 13, heatmap panel) is more useful than ROI boxes.

### 4.3 Triage

The risk score puts img_0084, img_0036, img_0162, img_0006 first. img_0084 has one candidate with an extreme consensus energy (a label that disagrees massively with the other three), which makes the variance component dominate. Plots 08 and 09 show the top 50 and the relation to Dice.

---

## 5. Placenta results

Run: 20 tomograms × 10 candidates at 512³, 1 worker, about 5 minutes per volume for scoring plus 1–2 minutes each for maps and validation. Validation reference: `sample_groundtruth/` for WL011 and WL019 only. Candidate Dice ranges 0.73–0.91 (WL011) and 0.82–0.94 (WL019).

### 5.1 Ranking (2 GT tomograms, validation only)

| Method | Spearman ρ | Kendall τ | Top-1 | Selected Dice | Dice regret | NDCG |
|---|---|---|---|---|---|---|
| **Consensus-only** | **0.37** | **0.29** | 0.0 | **0.892** | **0.032** | **0.91** |
| Appearance-only | −0.04 | 0.00 | 0.0 | 0.809 | 0.115 | 0.82 |
| Edge-only | −0.38 | −0.34 | 0.5 | 0.891 | 0.033 | 0.86 |
| Physics-only | −0.23 | −0.20 | 0.0 | 0.867 | 0.057 | 0.83 |
| Image-only CRF | −0.31 | −0.25 | 0.0 | 0.833 | 0.091 | 0.79 |
| CRF-QA (all four) | −0.07 | −0.07 | 0.0 | 0.868 | 0.056 | 0.87 |
| CRF-QA (calibrated), leave-one-out | 0.37 | 0.29 | 0.0 | 0.892 | 0.032 | 0.91 |
| Random (expected) | 0.00 | 0.00 | 0.1 | — | — | — |

Per tomogram, consensus has ρ = 0.55 (WL011) and 0.18 (WL019); every image term is ≤ 0.05.

**How to read this**

- **On placenta, CRF-QA does not rank better than chance.** Only consensus carries signal, and the image terms pull the combined energy below zero. With just 2 GT volumes this is weak evidence either way, but the failure is consistent across both volumes and has a clear explanation.
- **The candidates' main error is under-segmentation.** The GT labels 85% of each volume as tissue. The candidates label only 50–77%, and in the error overlays (plot 13) almost all errors are false negatives (blue). Dice therefore follows the foreground fraction closely: Spearman 0.90 (WL011) and 0.57 (WL019). This is an observation from the validation set. Using it as a selection rule would be fitting to GT, so it is not used.
- **The tissue prior penalises the more complete labels.** Labelling more tissue means labelling more fine, fragmented structure, which creates more small islands and enclosed cavities. The GT of WL011 itself has 50 small islands and 71 small cavities per megavoxel; its best candidate (Dice 0.91) has 19 and 29, while the candidate physics likes most (Dice 0.85, 62% foreground) has almost none. The "Swiss-cheese" assumption (real tissue has no tiny islands or holes at 0.81 µm) does not hold for this annotation. On WL019 the GT is clean (0.02 per megavoxel) and the prior is closer to right, but it still cannot see missing tissue.
- **Appearance and edge cannot see missing tissue either.** The GMM is fitted on consensus cores, i.e. on the tissue the candidates agree on. Voxels that only the more complete candidates include look less like that core, so including them *raises* φapp. The edge term rewards boundaries on strong gradients. A label that stops at the strong outer edge of dense tissue and drops the faint fine structure looks better to it than one that follows the faint structure.
- **Calibration turns CRF-QA into consensus-only.** Each fold is fitted on the *other* single GT volume, and both folds put all weight on consensus (1, 0, 0, 0). The calibrated row is therefore identical to the consensus-only row (ρ 0.37, regret 0.032). This confirms the diagnosis above: on placenta, the three image terms only hurt, and with 2 GT volumes the calibration cannot learn anything subtler.
- **Consensus helps because the errors are partly random.** Candidates miss different parts of the tissue, so the leave-one-out consensus favours the more complete ones. But it also rewards the "average" amount of under-segmentation, so it rarely picks the best (Top-1 0).

### 5.2 Error localisation

| Map | AUROC WL011 / WL019 | Error captured in top 5% of voxels |
|---|---|---|
| CRF-QA heatmap | 0.88 / 0.87 | 20% / 21% |
| Mean-field belief shift | 0.90 / 0.87 | 22% / 23% |
| Ensemble entropy (baseline) | 0.88 / 0.88 | 16% / 20% |
| Edge residual (image only) | 0.52 / 0.55 | 6% / 14% |

- **Errors are not sparse here.** 23% (WL011) and 17% (WL019) of all voxels are wrong. So "top 5%" can capture at most about a quarter of the errors, and the heatmap gets close to that bound (20–21%).
- **The belief shift is slightly better than the entropy baseline** (AUROC 0.90 vs 0.88 on WL011, top-5% 22–23% vs 16–20%). It is the only dataset where the CRF map adds something over pure disagreement, plausibly because the mean-field update also uses the image contrast, not only the candidates' votes. The margin is small, and this is 2 volumes.
- **ROIs.** Three 64³ windows cover 0.6% of a 512³ volume and contain 1.3–1.6% of the errors, i.e. 2.2–2.8× the background error density. The windows are small compared with how widespread the errors are; for this dataset a coarser review unit (e.g. 128³) would be more useful.

### 5.3 Triage

WL007 is far ahead of all others in the queue (risk 4.9, next −0.19). One of its candidates disagrees extremely with the rest (huge energy variance). The GT volumes are at positions 9 and 11 of 20.

---

## 6. Cross-dataset summary

| | CryoET | FIB-SEM | Placenta |
|---|---|---|---|
| GT volumes | 5 | 169 | 2 |
| CRF-QA Spearman ρ | **0.70** | 0.36 | −0.07 |
| CRF-QA Top-1 (chance) | **0.60** (0.125) | 0.25 (0.25) | 0.0 (0.1) |
| CRF-QA Dice regret | 0.002 | 0.020 | 0.056 |
| CRF-QA (calibrated) ρ, leave-one-out | 0.70 | 0.51 | 0.37 |
| CRF-QA (calibrated) Top-1 / regret | 0.40 / 0.006 | 0.25 / 0.016 | 0.0 / 0.032 |
| Calibrated weights (cons, app, edge, phys) | 0.32, 0.34, 0.35, 0 | 0.70, 0, 0.02, 0.28 | 1, 0, 0, 0 |
| Best single term | consensus (ρ 0.64) | consensus (ρ 0.54) | consensus (ρ 0.37) |
| Image-only CRF ρ | 0.69 | 0.14 | −0.31 |
| Heatmap AUROC (entropy baseline) | 0.993 (0.998) | 0.988 (0.999) | 0.87 (0.88) |
| Edge-residual AUROC | 0.54 | 0.78 | 0.53 |

**What generalises.**
- The consensus term is the strongest single signal everywhere.
- The combined energy avoids catastrophic candidates on CryoET and FIB-SEM (regret ≤ 0.02).
- The spatial heatmap localises errors far above chance in every dataset, though most of that is ensemble disagreement.

**What calibration shows.** Fitting the weights to GT never beats the best single term by much. It helps exactly where some fixed-weight terms are uninformative (FIB-SEM: appearance and edge; placenta: all image terms), by switching them off. On CryoET, where all terms carry signal, equal weights are already as good as the calibrated ones held out. The calibrated weights differ strongly between datasets, so a single fitted weight vector would not transfer from one dataset to another. Equal weights are the safer GT-free default.

**What does not.**
- The image-only terms work well on CryoET, where the candidates are synthetic erosions, dilations and speckle of one GT. They work poorly on FIB-SEM, where the candidates are independent models that differ from a human label by small, systematic boundary shifts. That is the more realistic setting, and it is where an unsupervised energy has the least leverage.
- On placenta the dominant error is *missing* tissue. None of the image terms can see that, and the topology prior actively prefers the emptier labels. A potential that rewards plausible recall (e.g. agreement of the label with a bright-tissue intensity class over the *whole* volume, not just consensus cores) would be the next thing to try. It would have to be designed without looking at the GT again.
- The ROI tier works when errors are compact (CryoET), and much less when they are long thin bands (FIB-SEM) or widespread (placenta).

---

## 7. Code map (multi-dataset additions)

| Module | Addition |
|---|---|
| [datasets.py](../src/crfqa/datasets.py) | Per-dataset discovery (`segmentations/`-style folders; FIB-SEM `data.csv`), remote-zip fetching, `ground_truth_paths` (validation only; FIB-SEM via `key.csv`), `candidate_roles` (reporting only) |
| [loaders.py](../src/crfqa/loaders.py) | `read_slab`, `normalization_stats`/`apply_normalization` (global stats for slab streaming), `load_labels` (integer and RGB-coded labels, 2D → depth 1) |
| [crf_energy.py](../src/crfqa/crf_energy.py) | `phi_tissue`, `phi_lamella`, `score_labels` (one-vs-rest macro average), `move_structure` (in-plane vs 3D boundary moves) |
| [spatial.py](../src/crfqa/spatial.py) | `spatial_label_maps` (per-class maps, max over classes) |
| [pipeline.py](../src/crfqa/pipeline.py) | `VolumeReader` (slabs), slab-weighted scores, downsampled heatmap export, `run_crfqa` |
| [ranker.py](../src/crfqa/ranker.py) | `fit_calibrated_weights` (non-negative pairwise logistic ranking), `evaluate_calibrated` (leave-one-volume-out) |
| [validation.py](../src/crfqa/validation.py) | Streaming macro Dice, localisation (undefined when the selected label has no errors), exact ROI capture |
| [plots.py](../src/crfqa/plots.py) | Dataset-aware titles, ≤ 6 per-volume panels, top-50 tables, boxplots for many GT volumes, multi-class overlays |
