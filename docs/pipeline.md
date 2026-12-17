# Label-scorer pipeline: detailed reference

This document describes every stage of the pipeline: what goes in, what each script computes, and what comes out. For results and project status, see [agreement-baselines.md](agreement-baselines.md).

**Task (challenge 1.8):** each image or volume has several candidate segmentations. Rank them by quality **without ground truth at inference time**. Ground truth (GT) is used only to train scorers and to measure how well they rank.

All commands run from the repo root with the project venv. Scripts live in `src/`, inputs in `data/` (git-ignored) and outputs in `results/` (git-ignored).

---

## 1. Overview

```
                 ┌──────────────────────── Stage 0: exploration (main.py) ───────────────────────┐
                 │ data_loader.py  →  fibsem_loader.py  →  split_data.py                          │
                 └────────────────────────────────────────────────────────────────────────────────┘
Stage 1: data    fetch_zip_members.py (3D)  /  manual Zenodo download (FIB-SEM)   →  data/<dataset>/
                                │
        ┌───────────────────────┼─────────────────────────────────────────┐
        ▼                       ▼                                         ▼
Stage 2: baselines       Stage 3: label features              Stage 4: error model (GPU)
 evaluate_dice_ranking    features_3d.py                       error_model.py
 evaluate_volume_ranking   → features3d_<ds>[_all].csv          → scores_<holdout>.csv, unet_*.pt,
 edge_alignment                                                   errormap_*.npy
 slice_consistency               │                                         │
 visualize_cases                 └──────────────┬──────────────────────────┘
                                                ▼
                              Stage 5: learned scorer + submission
                              learn_scorer_3d.py [--extra scores.csv] --predict-all
                               → results/rankings_3d/submission_<ds>_rankings.csv
```

Stages 2 to 5 are independent scripts that communicate only through CSV files in `results/`. Stage 2 is diagnostic: it measures baselines and is not part of the submission path. The submission path is Stage 1 → 3 → (4) → 5.

---

## 2. Datasets and conventions

| | FIB-SEM (dataset 3) | CryoET (dataset 1) | Placenta (dataset 2) |
|---|---|---|---|
| Zenodo record | 24786597 | 24830753 | 24831145 |
| Dimensionality | 2D images | 3D volumes (Z, Y, X) | 3D volumes (Z, Y, X) |
| Units | 169 images × 4 labels (slots A–D) | 47 volumes × 8 predictions | 20 volumes × 10 predictions |
| Ground truth | one slot per image is `proofread` (from `key.csv`) | `sample_groundtruth/` for 5 volumes | `sample_groundtruth/` for 2 volumes (WL011, WL019) |
| Is GT a candidate? | yes, it is one of the 4 slots | no, it is stored separately | no, it is stored separately |
| Classes | multi-class: 0 background, 1 GIS, 2 lamella, 3 cracks/holes, 4 vacuum | binary foreground (membrane shells) | binary foreground |

### Directory layout

```
data/fibsem/     data.csv  key.csv  labels.csv  data/hackathon/batch_XX/...
data/cryoet/     image/<VOL>.tif   segmentations/<VOL>_pred_<k>.tif   sample_groundtruth/<VOL>_gt.tif
data/placenta/   (same as cryoet)
```

- `data.csv` columns: `image_id`, `image`, `label_A` … `label_D` (paths relative to `data/fibsem/`).
- `key.csv` columns: `image_id`, `A` … `D`. The values are `model_1`, `model_2`, `model_3` or `proofread`.
- 3D file names are parsed by string splitting. The volume id is the part before `_pred_` or `_gt`, so file names must follow this pattern exactly.
- In every 3D script except `evaluate_volume_ranking.py`, foreground means **label value > 0**. That script scores each non-ignored label value as a separate class.

### Shared definitions

**Dice** between masks A and B: `2|A∩B| / (|A|+|B|)`. If both masks are empty, Dice is defined as 1.

- *Binary Dice* (3D features, error model): foreground is `> 0`.
- *Macro Dice* (FIB-SEM, `evaluate_volume_ranking.py`): Dice per class, averaged over every class present in either mask, excluding `--ignore` values (default 0).

**True quality** of a candidate is its Dice against the GT. This is the target that every score is compared with.

**Ranking metrics.** These are computed within each image or volume, then averaged:

| Metric | Definition |
|---|---|
| Spearman ρ | rank correlation between the score and true Dice (NaN if either is constant) |
| Kendall τ | same idea, pairwise concordance (baselines only) |
| Top-1 | 1 if the highest-scoring candidate has the highest true Dice. In FIB-SEM, credit is split if scores tie |
| Regret | true Dice of the best candidate minus true Dice of the pick (0 is perfect) |
| GT rank | where the GT would land if it were scored as an extra candidate (1 = top). It measures whether a method recognises the expert label |

---

## 3. Stage 0: exploration (`main.py`)

`python main.py` runs three exploratory steps in sequence. None of them reads `data/`; all read straight from Zenodo.

1. **`data_loader.run_data_explorer()`** queries the Zenodo API for all three records. It prints metadata and the file inventory, reads CSVs into memory, loads up to 5 preview images under 100 MB, prints basic intensity statistics and guesses which files are images and which are masks from their names. Writes `Microscopy_Dataset_Inspection/inspection_results/{dataset_report.json, *_image_statistics.csv, *_preview.png}`.
2. **`fibsem_loader.inspect_fibsem_sample("img_0001")`** uses HTTP range requests (`remotezip`) to read one FIB-SEM image and its 4 masks from `data.zip` without downloading the archive. Writes `results/img_0001_comparison.png`.
3. **`split_data.create_dataset_split()`** joins `data.csv` with `key.csv`, takes the batch from the image path and assigns batches 01–05 to train (125 images) and 06–07 to validation (44). It also records the proofread slot. Writes `results/dataset_split.csv`.
   > **Caveat:** near-duplicate images cross batch boundaries, so this split leaks. A FIB-SEM learned scorer should split by scene instead.

Placeholder modules `src/model.py`, `src/evaluation.py` and `src/quality_features.py` are empty.

---

## 4. Stage 1: getting the data

**FIB-SEM:** download `data.zip`, `data.csv`, `key.csv` and `labels.csv` from record 24786597, then unzip `data.zip` into `data/fibsem/`.

**3D datasets:** use `src/fetch_zip_members.py <zip-url> <regex> <dest>`:

- opens the remote zip with range requests and selects members whose path matches the regex (skipping `__MACOSX`)
- writes each member to `<dest>/<parent folder name>/<file name>`, which reproduces `image/`, `segmentations/` and `sample_groundtruth/`
- downloads to `.part` files and renames them when complete. Files that already exist with the right size are skipped, so reruns resume
- retries the whole attempt up to 12 times with linear backoff (10 s, 20 s, …), which covers Zenodo's frequent 504 errors

```
python src/fetch_zip_members.py https://zenodo.org/api/records/24830753/files/CryoET_Synaptic_Vesicle.zip/content \
    '(image|segmentations|sample_groundtruth)/' data/cryoet
python src/fetch_zip_members.py https://zenodo.org/api/records/24831145/files/dataset.zip/content \
    '(image|segmentations|sample_groundtruth)/' data/placenta
```

Drop `image` from the regex if you only need the labels. Labels alone are enough for `features_3d.py` and `learn_scorer_3d.py`. `edge_alignment.py` and `error_model.py` need the images.

---

## 5. Stage 2: baselines and diagnostics

These scripts measure how well simple GT-free scores rank candidates. Their output CSVs also feed later diagnostics, so the order matters.

### 5.1 `evaluate_dice_ranking.py`: FIB-SEM agreement

```
python src/evaluate_dice_ranking.py --data data/fibsem/data.csv --key data/fibsem/key.csv \
    --root data/fibsem --out results/baseline_macro_per_image.csv
```

For each image:

1. Read the 4 masks. RGB label images are collapsed to one integer per colour.
2. Build the 4×4 pairwise macro-Dice matrix `D`.
3. **Score (GT-free):** `agreement_i = (Σ_j D_ij − 1) / 3`, the mean Dice to the other three slots.
4. **Truth:** `D[:, proofread]`. The proofread slot scores 1.0.
5. Evaluate in two settings: `all4` (proofread is one of the candidates; chance 1/4) and `models` (rank only the 3 model slots; chance 1/3).

Options: `--binary` (all non-ignored classes merged into one), `--ignore` (label values to skip), `--limit N` (debug).

Output columns per image: `agree_X`, `true_X`, `name_X` for each slot, `{all4,models}_{spearman,kendall,top1}`, `models_pick` and `models_true_best`.

> The default `--out` is `per_image_results.csv` in the current directory. `edge_alignment.py fibsem` and `visualize_cases.py` expect `results/baseline_macro_per_image.csv`, so pass that path explicitly.

### 5.2 `evaluate_volume_ranking.py`: 3D agreement

```
python src/evaluate_volume_ranking.py --root data/cryoet
python src/evaluate_volume_ranking.py --root data/placenta
```

This is the same method as 5.1, applied to each GT volume: pairwise macro Dice between predictions, agreement = mean over the others, truth = Dice against `<VOL>_gt`. The GT is not a candidate. Shapes must match the GT, otherwise the script exits. The script also reports the agreement rank of the truly best and truly worst prediction.

Output: `results/<dataset>_agreement.csv` with columns `volume, prediction, true_dice, agreement`. **This file is required by `edge_alignment.py volumes` and `slice_consistency.py`.**

### 5.3 `edge_alignment.py`: do boundaries sit on image edges?

```
python src/edge_alignment.py volumes --root data/cryoet [--sigma 2]
python src/edge_alignment.py fibsem  --root data/fibsem
```

1. **Edge strength G** is the in-plane Gaussian gradient magnitude, computed over the last two axes only with σ = 2 px by default. Using only in-plane gradients avoids the poor z resolution of CryoET.
2. **3D (`volumes`)**, per binary label: build 4 shells outside (successive dilations) and 4 inside (successive erosions, with volume faces not treated as boundary) and record mean G in each shell, normalised by the volume's mean G.
   - `edge = (g−1 + g+1)/2`: edge strength directly at the boundary
   - `align = (g−1 + g+1)/(g−3 + g+3)`: values above 1 mean the boundary sits on a ridge
   - `g−4 … g+4`: the full profile across the boundary
   - The GT is scored too, giving `GT_rank_by_edge/align`.
3. **FIB-SEM (`fibsem`)**, per multi-class label: boundary pixels are pixels where the class changes towards any 4-neighbour. "Away" pixels form the ring 3 dilation steps out. An 8-px image border is excluded, and G is normalised by the inner mean. `align = edge/away`. Reports how often each score picks the proofread slot and the models-only Spearman.

Outputs: `results/<dataset>_edge_alignment.csv` and `results/fibsem_edge_alignment.csv`.

### 5.4 `slice_consistency.py`: smoothness between slices

```
python src/slice_consistency.py --root data/cryoet
```

For each binary label, `cons_axis` = Dice between the label and itself shifted by one voxel along z, y or x. `cons_mean` is the average of the three. Labels that are generated or damaged slice by slice score lower along z. Output: `results/<dataset>_slice_consistency.csv`.

### 5.5 `visualize_cases.py`: FIB-SEM case viewer

```
python src/visualize_cases.py --root data/fibsem --results results/baseline_macro_per_image.csv --failures 8
python src/visualize_cases.py ... --ids img_0001 img_0002
```

Produces one 2×5 figure per image.

- **Top row:** the SEM image, then each slot as a colour overlay. Titles show identity, agreement and true Dice, and mark the baseline's pick.
- **Bottom row:** a map of how many labels dissent from the per-pixel majority, then each slot's pixels that differ from proofread.
- `--failures N` adds the N images with the largest gap between the top agreement score and the proofread slot's agreement.

Output: `results/cases/<image_id>.png`.

---

## 6. Stage 3: label feature table (`features_3d.py`)

```
python src/features_3d.py --root data/cryoet   --min-obj 100  [--all]
python src/features_3d.py --root data/placenta --min-obj 1000 [--all]
```

This script builds one row per 3D label and needs **neither the image nor the GT** to compute features. Without `--all` it processes only GT volumes. With `--all` it processes every volume that has predictions, which the submission needs. `--min-obj` is the voxel size below which a connected component counts as a small fragment. It is set per dataset because object scales differ by about 10×.

Per label (foreground = value > 0, 26-connectivity):

| Feature | Computation | What it detects |
|---|---|---|
| `fg_frac` | labelled voxels / volume size | over- or under-segmentation |
| `cons_z`, `cons_y`, `cons_x` | self-Dice after a 1-voxel shift along each axis | slice-wise jitter |
| `obj_per_mvox` | connected components per 10⁶ voxels | fragmentation |
| `small_obj_share` | share of components smaller than `min_obj` | speckle |
| `small_fg_share` | share of foreground in those components | speckle mass |
| `largest_obj_share` | largest component / foreground | dominance of one structure |
| `median_obj_size` | median component size | typical object scale |
| `surface_ratio` | voxels removed by 1 erosion / foreground | thin or ragged labels |
| `erode2_survival` | voxels left after 2 erosions / foreground | thickness |
| `fill_gain_z` | foreground after 2D hole filling per z-slice / before | closed rings (CryoET membranes) |
| `agreement` | mean binary Dice against the other predictions of the volume | consensus (kept separate so it can be excluded) |

Identifier columns: `volume`, `label` (file name), `is_gt`, and `true_dice` (binary Dice against GT; NaN without GT, 1.0 for the GT row). In GT volumes the GT itself is added as an extra row with `is_gt=True`. Its `agreement` is its mean Dice against the predictions.

Output: `results/features3d_<dataset>[_all].csv`. The dataset name in the file name is used later to tag rows, so keep this naming.

---

## 7. Stage 4: error model (`error_model.py`)

This is a learned model that judges **one candidate at a time** from the image and the label, without comparing candidates.

```
python src/error_model.py --root data/cryoet --holdout all --steps 3000 --batch 32 --pos-weight 2
python src/error_model.py --root data/cryoet --holdout CryoET008                     # one fold
python src/error_model.py --root data/cryoet --holdout all --eval-only --blank-image --tag _blank
```

### Input and preprocessing

- **Image normalisation:** clip to the 1st–99th percentile (estimated on a 1/4 subsample in each axis), rescale to [0, 1], then z-score.
- **Input tensor** (4 channels, 2.5D): image slices z−1, z and z+1 (clamped at the volume ends) plus the candidate label at slice z.
- **Target:** `candidate[z] != GT[z]` per pixel, covering both false positives and false negatives.

### Training data sampling (`CropSampler`)

- Only GT volumes are used. With leave-one-volume-out, all GT volumes except the held-out one are used.
- Per crop: pick a random volume. Use the GT as the candidate with probability 0.15 (target all zero, so the model learns what a correct label looks like), otherwise a random prediction.
- With probability 0.8 the crop is centred near foreground, using the union of all labels with ±crop/4 jitter. Otherwise it is placed uniformly at random.
- Augmentation: random 90° rotations and horizontal flips.
- Default crop size 128 px.

### Network and optimisation

- 2D U-Net with 4 levels, widths `base·[1, 2, 4, 8]` (default base 16), double conv-BN-ReLU blocks, max-pool down, bilinear up with skip connections, and a 1×1 output logit.
- Loss: BCE with `pos_weight` (default 5; 2 was used on the GPU) plus soft Dice on the error class.
- AdamW (lr 2e-3, weight decay 1e-4) with a OneCycle schedule over `--steps`.

### Inference and scoring

- Every slice of the held-out volume is predicted for every candidate, and the GT is added as an extra candidate. The result is an error probability map `p`.
- **Estimated Dice:** `est_dice = 1 − Σp / (2·|label|)`. Rationale: Dice = 1 − (FP+FN)/(|A|+|B|). Σp estimates FP+FN, and the unknown |GT| is approximated by |label|.
- Candidates are ranked by `est_dice`.
- **Voxel AUROC** of `p` against the true error mask is computed on 2M random voxels per candidate and averaged over predictions. It is inflated by the large, easy background.
- `--blank-image` replaces the image channels by zeros at inference. This ablation measures how much the model relies on the image rather than on label shape.

### Outputs (`results/error_model/<dataset>/`)

| File | Content |
|---|---|
| `unet_holdout_<VOL>.pt` | weights of the fold that held out VOL (reused by `--eval-only`) |
| `scores_<holdout><tag>.csv` | `volume, candidate, est_dice, true_dice, pred_error_voxels, true_error_voxels` (GT appears as candidate `GROUND_TRUTH`) |
| `errormap_<VOL>_<first candidate><tag>.npy` | float16 error map, saved only for the first candidate of each volume |

`--device auto|cuda|cpu` and `--threads` control the hardware. Speed is about 0.11 s/step on a T4 and about 1.2 s/step on a laptop CPU.

> **Current limitation:** the script evaluates only GT volumes. Scoring the volumes without GT for the submission still needs an inference mode: a model trained on all GT volumes, applied to every volume.

---

## 8. Stage 5: learned scorer and submission (`learn_scorer_3d.py`)

```
python src/learn_scorer_3d.py results/features3d_cryoet_all.csv results/features3d_placenta_all.csv \
    [--extra results/error_model/scores.csv] \
    --predict-all --model gboost --features label-only
```

### Loading (`load`)

1. Concatenate the feature tables. The `dataset` column comes from the file name (`features3d_<ds>[_all].csv`).
2. With `--extra`, merge the error-model `est_dice` as the feature `err_est_dice` by file name. The `GROUND_TRUTH` candidate is mapped to the volume's GT file name. `--extra` takes one CSV, so to cover both datasets, concatenate their score files first.
3. **Volume-relative features:** for every base feature `c`, `rel_c = c − median of c over that volume's predictions`. The GT row is excluded from the median. This removes level differences between volumes, but it is a mild statistical form of consensus.
4. **Target:** `true_dice − mean true_dice of that volume's predictions`. The model learns *relative* quality, which is all a ranking needs.

### Evaluation (always runs, on GT volumes only)

When `--extra` is given, evaluation is restricted to volumes where every candidate has an error-model score.

1. **Single-feature table:** mean within-volume Spearman of each feature with true Dice, per dataset.
2. **Leave-one-volume-out** for each scope (each dataset, plus `pooled` if there are several), each feature set and each model. Train on prediction rows of all other volumes (never on GT rows), score the held-out volume, and report Spearman, top-1, regret and GT rank.

| Feature set | Columns |
|---|---|
| `label-only raw (no other predictions used)` | base features except `agreement` and `err_*` |
| `label-only` | the above plus their `rel_` versions |
| `label-only+agreement` | adds `agreement` and `rel_agreement` |
| `error model + …` | the matching set plus `err_est_dice` (and `rel_err_est_dice` for the relative variants); only when `--extra` is given |

| Model | Configuration |
|---|---|
| `ridge` | StandardScaler + Ridge(α=10) |
| `gboost` | GradientBoostingRegressor(150 trees, depth 2, lr 0.05, subsample 0.8, seed 0) |

Reference rows "agreement alone" and "error model alone" use the raw score with no training.

3. **Feature importances** of gradient boosting on `label-only`, fitted on all GT volumes.

### Submission (`--predict-all`)

- Fit the chosen `--model` / `--features` on all prediction rows that have a target (pooled over datasets), then score every prediction in every volume.
- Rank within each volume, best first (`rank_in_volume`, ties broken by order).
- Write to `--out` (default `results/rankings_3d/`):
  - `submission_<ds>_rankings.csv`: a single `file` column, sorted by volume and then rank. This is the organizers' format.
  - `scores_<ds>.csv`: `volume, label, rank_in_volume, score, true_dice`, for inspection.
- Print an in-sample Spearman on the GT volumes. It is optimistic because the model was trained on them.

> `--features` must be one of the feature-set names above. The default `label-only` uses no error-model column, so with `--extra` set `--features` to an `error model + …` set.

---

## 9. Remote GPU execution (`remote_jupyter.py`)

Runs local scripts on the hackathon's Jupyter server through its REST and websocket API.

- **Configuration:** `.jupyter_remote` (committed, URL only) and `.jupyter_remote.local` (git-ignored, overrides it). Keys are `JUPYTER_URL` and `JUPYTER_TOKEN`. The token is sent only in the `Authorization` header and never printed. **Never commit a token: the repo is public.**
- One kernel is created on first use and reused. Its id is stored in `.jupyter_remote_state` (git-ignored), so variables persist between calls.

| Command | Effect |
|---|---|
| `ping` | check the connection and list kernels |
| `py "<code>"` | run Python in the remote kernel |
| `sh "<cmd>"` | run a shell command remotely |
| `pyfile <script> --args "…" --cwd <dir>` | send a local script and run it remotely with arguments in the remote directory |
| `pyfile … --detach <log>` | run as a background process that survives disconnects, logging to `<dir>/<log>` |
| `put <file> --cwd <dir>` | upload a text file |
| `restart` / `stop` | restart or shut down the kernel |

Typical session: `pyfile src/fetch_zip_members.py --detach dl.log …`, then `pyfile src/error_model.py --detach train.log …`, then `sh "tail ~/hackathon/train.log"`. Results stay on the server in `~/hackathon/results/`, so copy the score CSVs back before running Stage 5 locally.

---

## 10. End-to-end reproduction

```bash
# 1. Data
python src/fetch_zip_members.py <cryoet zip url>   '(image|segmentations|sample_groundtruth)/' data/cryoet
python src/fetch_zip_members.py <placenta zip url> '(image|segmentations|sample_groundtruth)/' data/placenta
#    FIB-SEM: download + unzip into data/fibsem/

# 2. Baselines (diagnostic; the agreement CSVs are needed by 2b)
python src/evaluate_volume_ranking.py --root data/cryoet
python src/evaluate_volume_ranking.py --root data/placenta
python src/evaluate_dice_ranking.py --data data/fibsem/data.csv --key data/fibsem/key.csv \
    --root data/fibsem --out results/baseline_macro_per_image.csv
#  2b.
python src/edge_alignment.py volumes --root data/cryoet
python src/edge_alignment.py fibsem  --root data/fibsem
python src/slice_consistency.py --root data/cryoet

# 3. Label features for every volume
python src/features_3d.py --root data/cryoet   --min-obj 100  --all
python src/features_3d.py --root data/placenta --min-obj 1000 --all

# 4. Error model (GPU recommended)
python src/error_model.py --root data/cryoet   --holdout all --steps 3000 --batch 32 --pos-weight 2
python src/error_model.py --root data/placenta --holdout all --steps 3000 --batch 32 --pos-weight 2

# 5. Evaluate and write the submission
python src/learn_scorer_3d.py results/features3d_cryoet_all.csv results/features3d_placenta_all.csv --predict-all
```

### File dependency summary

| Produced by | File | Consumed by |
|---|---|---|
| `evaluate_volume_ranking.py` | `results/<ds>_agreement.csv` | `edge_alignment.py volumes`, `slice_consistency.py` |
| `evaluate_dice_ranking.py` | `results/baseline_macro_per_image.csv` (via `--out`) | `edge_alignment.py fibsem`, `visualize_cases.py` |
| `features_3d.py` | `results/features3d_<ds>[_all].csv` | `learn_scorer_3d.py` |
| `error_model.py` | `results/error_model/<ds>/scores_*.csv` | `learn_scorer_3d.py --extra` |
| `learn_scorer_3d.py --predict-all` | `results/rankings_3d/submission_<ds>_rankings.csv` | submission |

---

## 11. Known gaps and caveats in the code

- **Error-model leakage in Stage 5:** when the leave-one-volume-out scorer trains on other volumes' `err_est_dice`, those scores came from U-Nets that saw the held-out volume's GT. A clean estimate needs nested training.
- **No inference-only mode in `error_model.py`:** it cannot yet score volumes without GT, so `--predict-all --extra` covers GT volumes only.
- **Small sample:** 7 GT volumes in total, so differences of about ±0.03 in Spearman are noise.
- **FIB-SEM has no learned scorer yet,** and the batch split in `split_data.py` leaks near-duplicates.
- **Class handling is inconsistent:** `evaluate_volume_ranking.py` uses macro Dice over label values, while `features_3d.py` and `error_model.py` binarise at > 0. The two agree only for binary labels.
- **Memory:** the 3D scripts load whole volumes (and the error model loads all GT volumes at once) into RAM.
