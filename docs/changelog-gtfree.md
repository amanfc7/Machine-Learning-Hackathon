# Log of new additions: ground-truth-free scoring (2026-12-16)

This log records what was added on 2026-12-16 and why: what each new file does, where outputs are, the results so far and what is still open. For the full pipeline reference, see [pipeline.md](pipeline.md).

## Why

The challenge guideline says: *"The quality assurance should not use any ground truth labels. They are only there for testing or validating your method."* Two parts of the existing submission path train on the sample ground truth (GT), so they break this rule:

- the learned scorer (`learn_scorer_3d.py`)
- the error model (`error_model.py`)

This work adds a method that uses no GT and keeps the GT strictly for validation. It also brings in the useful parts of the CRF-QA branch (the `Machine-Learning-Hackathon` repo).

Another constraint comes from the organizers, quoted in the CRF-QA docs. Every candidate is a degraded copy of the same GT, so a vote across candidates nearly recovers the GT. They said relying on that goes against the purpose of the challenge. For this reason, every method that uses the other candidates (agreement) is reported next to an **image-only** variant that uses only the image and the one candidate.

---

## New files

### `src/gtfree_qa.py`: 3D scoring without GT (CryoET, placenta)

It has two subcommands, which keep the GT out of the method in the same way as CRF-QA:

| Step | Reads | Writes |
|---|---|---|
| `score` | images and candidates only. It **never opens `sample_groundtruth/`** | terms, one submission per method, error maps, triage queue |
| `evaluate` | adds the GT, for validation only. Nothing it computes feeds back into scoring | ranking metrics, localisation metrics, triage check |

```
python src/gtfree_qa.py score    --root data/cryoet   --preset cryoet   --workers 16
python src/gtfree_qa.py evaluate --root data/cryoet   --preset cryoet
python src/gtfree_qa.py score    --root data/placenta --preset placenta --workers 3
python src/gtfree_qa.py evaluate --root data/placenta --preset placenta
```

Debug options: `--volumes VOL1 VOL2`, `--limit N`. `--map-method` chooses which method's top candidate gets the error maps and drives the triage queue (default `agreement+image`).

**Terms.** Each term is a quality score, higher is better. All are computed per candidate.

| Term | Uses | Source | Definition |
|---|---|---|---|
| `agreement` | other candidates | this repo | mean Dice against the other candidates of the volume |
| `edge` | image + candidate | CRF-QA | contrast-sensitive Potts energy in local-optimality form: −(E(y) − min(E(erode y), E(dilate y))). Positive means the boundary sits at a local optimum. Moves are in-plane only for CryoET (missing wedge) and 3D for placenta |
| `app_self` | image + candidate | **new** | 2-component intensity GMMs fitted on the candidate's own foreground and on its far background (outside a 2-voxel dilation). Score = sum over the foreground of log p(x\|fg) − log p(x\|bg) |
| `app_cons` | image + other candidates | CRF-QA | the same score, but the GMMs are fitted on voxels where ≥80% / ≤20% of the **other** candidates agree. Kept only to check CRF-QA's "image-only" claim |
| `physics` | candidate | CRF-QA | CryoET: share of noise fragments, merged blobs and sphericity deficit. Placenta: small islands and enclosed cavities per megavoxel |

**Methods.** These are fixed combinations, declared before validation and not chosen with GT. Within each volume, every term is centred on its median and divided by its std over the candidates; the terms are then averaged with equal weights.

| Method | Terms |
|---|---|
| `agreement` | agreement |
| `edge`, `appearance`, `physics` | one term each (`appearance` = `app_self`) |
| `image_only` | edge + app_self + physics (truly single-candidate) |
| `image_only_crfqa` | edge + app_cons + physics (CRF-QA's definition) |
| `agreement+image` | agreement + edge + app_self + physics |

**Error maps.** These are computed for the selected candidate and saved as uint8 in `maps/<VOL>.npz`:

- `edge`: per-voxel Potts penalty of the label cuts
- `disagreement`: share of the other candidates that disagree at each voxel
- `heatmap`: 0.5 · edge + 0.5 · disagreement

**Triage.** Taken from CRF-QA:

- Risk = Var_k E + Min_k E, using dataset-wide robust z-scores, where E = −mean quality.
- The top-3 disjoint 64³ ROIs are found by scanning the heatmap with a 3D integral image.

**Evaluation** reports Spearman, Kendall, top-1 (tie-aware), regret and NDCG per GT volume. It also reports:

- Map AUROC over the whole volume and inside a **band within 3 voxels of any candidate's boundary**. The band is a GT-free region added here. CRF-QA's whole-volume AUROC is inflated by easy background.
- ROI error capture.
- Where the GT volumes land in the triage queue.

Outputs go to `results/gtfree/<dataset>/`:

- `terms.csv`
- `submissions/submission_<ds>_rankings_<method>.csv` (single `file` column, best first per volume)
- `maps/`
- `triage_queue.csv`
- `selection_and_rois.json`
- `eval_ranking_per_volume.csv`, `eval_localization.csv`, `eval_terms_with_dice.csv`

### `src/fibsem_submission.py`: FIB-SEM ranking without GT

This script scores each slot A–D by its agreement: the mean macro Dice (classes ≠ 0) against the other slots. It reads only `data.csv` and the label images. It never opens `key.csv`, so it also runs on the held-back test set.

It reuses `read_image`, `pairwise_dice` and `SLOTS` from `evaluate_dice_ranking.py`. The output uses the same format as CRF-QA's (`sem-D_labels/img_0001.tif`):

- `results/gtfree/fibsem/submission_fibsem_rankings.csv`
- `results/gtfree/fibsem/scores_fibsem.csv`

```
python src/fibsem_submission.py --data data/fibsem/data.csv --root data/fibsem
```

Check: the scores equal the `agree_*` columns of `results/baseline_macro_per_image.csv` exactly (max difference 0.0). The file has 169 images × 4 slots = 676 rows.

---

## Runs on the GPU server

All runs were on the hackathon Jupyter server, in `~/hackathon/`, through `src/remote_jupyter.py`.

1. **Full existing pipeline** (Stages 2, 3 and 5 of [pipeline.md](pipeline.md), plus the FIB-SEM baselines), using the driver `run_pipeline.sh`. Error-model scores (Stage 4) came from earlier runs. Placenta features took about 36 minutes.
2. **Data completed.** All 376 CryoET and 200 placenta segmentations, all 47 + 20 images, and FIB-SEM (169 images). The images were downloaded as whole zips with resumable `curl` and only the `image/` members were extracted (`fetch_images.sh`). `fetch_zip_members.py` (remotezip) stalled at 0 bytes on large image members, while plain `curl` reached about 11 MB/s or more.
3. **`gtfree_qa.py`** on CryoET (47 volumes, 16 workers, about 40 s per volume) and on placenta (20 volumes, 3 workers).

**Server memory limit.** The container is limited to **32 GB**, even though `free` shows about 700 GB. A first placenta run with 10 workers went over the limit and restarted the Jupyter server. The fix was to build the disagreement map in place instead of copying every candidate to float32, and to use 3 workers. The run then stays at about 20 GB.

---

## Results so far

GT is used only to grade the rankings. All numbers below are within-volume means over the GT volumes: 5 for CryoET, 2 for placenta and 169 FIB-SEM images. With this few volumes, differences of about ±0.03 in Spearman are noise.

### Existing pipeline (learned scorer, trained on GT; leave-one-volume-out)

| Method | CryoET | Placenta | Pooled |
|---|---|---|---|
| Agreement alone | 0.819 | 0.756 | 0.801 |
| gboost / label-only (the current `results/rankings_3d` submission) | 0.619 | 0.756 | 0.828 |
| gboost / label-only + agreement | 0.886 | 0.732 | 0.871 |

FIB-SEM agreement: Spearman 0.551 with all 4 slots (top-1 0.27, chance 0.25), and 0.891 with only the 3 model slots (top-1 0.82).

The submitted rankings and agreement-only rankings, compared on all 67 volumes:

| | CryoET | Placenta |
|---|---|---|
| Spearman between the two rankings | 0.73 | 0.55 |
| Same #1 prediction | 30% | 20% |

### `gtfree_qa.py` on CryoET (5 GT volumes)

| Method | Spearman | Top-1 | Regret | NDCG |
|---|---|---|---|---|
| agreement | 0.819 | 0.4 | 0.008 | 0.973 |
| edge | 0.395 | 0.2 | 0.035 | 0.847 |
| appearance (`app_self`) | 0.529 | 0.2 | 0.021 | 0.918 |
| physics | 0.376 | 0.0 | 0.056 | 0.809 |
| image_only | 0.743 | 0.4 | 0.010 | 0.956 |
| image_only_crfqa | 0.610 | 0.6 | 0.005 | 0.930 |
| **agreement+image** | **0.824** | **0.8** | **0.001** | **0.977** |

**Error localisation** for the selected candidate (AUROC):

| Map | Whole volume | Boundary band |
|---|---|---|
| disagreement | 1.000 | 0.996 |
| edge | 0.578 | 0.471 |
| heatmap | 0.994 | 0.865 |

- The top-3 ROIs hold 34.7% of the error voxels in 2.9% of the volume.
- The disagreement map's near-perfect AUROC comes from how the dataset was built (consensus leakage), as CRF-QA also notes. The image-only edge map is at chance inside the band.

**Triage.** The GT volumes sit at positions 8, 13, 22, 26 and 47 of 47. Their best Dice values (0.878–0.900) are too close together to validate the risk score.

### `gtfree_qa.py` on placenta (2 GT volumes)

| Method | Spearman | Top-1 | Regret | NDCG |
|---|---|---|---|---|
| agreement | **0.756** | 0.0 | 0.033 | 0.945 |
| edge | −0.317 | 0.5 | 0.040 | 0.889 |
| appearance (`app_self`) | 0.463 | 1.0 | 0.000 | 0.918 |
| physics | −0.256 | 0.0 | 0.057 | 0.831 |
| image_only | −0.091 | 0.5 | 0.009 | 0.898 |
| image_only_crfqa | −0.256 | 0.0 | 0.098 | 0.816 |
| agreement+image | 0.201 | 0.5 | 0.009 | 0.941 |

- The edge and physics terms rank in the wrong direction on placenta, and they pull the `agreement+image` combination down. Appearance is the only image term with signal.
- **Error localisation (AUROC):**

  | Map | Whole volume | Boundary band |
  |---|---|---|
  | disagreement | 0.911 | 0.888 |
  | edge | 0.544 | 0.547 |

- The top-3 ROIs hold only 3.6% of the error voxels, because placenta errors are spread throughout the volume.

### Does CRF-QA's consensus potential help? (2026-12-17)

CRF-QA's consensus term was ported exactly:

- reliability weights that iteratively down-weight outlier candidates
- a leave-one-out weighted soft consensus
- cross-entropy, normalised by the consensus mass

On CryoET the port matches their `phi_consensus` values to within 1e-5. On placenta it differs by up to 0.24, probably because CRF-QA processes 512³ volumes in slabs; their own consensus-only score there was 0.365 against 0.354 for the port. The test ran on the GT volumes only, with labels only. The script is a scratch file (`consensus_test.py` on the server, not in the repo); its outputs are `results/gtfree/consensus_test_summary.csv` and `results/gtfree/<ds>/consensus_test_terms.csv` on the server.

| Spearman (top-1) | CryoET (5) | Placenta (2) | FIB-SEM, 4 slots (169) |
|---|---|---|---|
| agreement (mean Dice) | 0.819 (0.4) | **0.756** (0.0) | **0.551** (0.27) |
| consensus CE (CRF-QA) | 0.638 (0.4) | 0.354 (0.0) | 0.538 (0.29) |
| diag: CE, no outlier weighting | 0.695 (0.4) | 0.567 (0.0) | – |
| diag: Dice, with outlier weighting | 0.800 (0.4) | 0.329 (0.0) | – |
| agreement+consensus | 0.786 (0.4) | 0.622 (0.0) | 0.543 (0.29) |
| agreement+image | 0.824 (0.8) | 0.201 (0.5) | – |
| consensus+image | 0.805 (0.8) | 0.049 (0.5) | – |
| agreement+consensus+image | **0.862** (0.8) | 0.402 (0.5) | – |
| agreement+appearance | 0.757 (0.4) | **0.793 (1.0)** | – |

**Conclusion: the consensus potential does not help.**

- Alone it is worse than agreement on every dataset.
- Adding it to agreement makes things slightly worse.
- Both of its ingredients hurt:
  - Cross-entropy instead of Dice: CryoET drops from 0.819 to 0.695.
  - Outlier weighting: on placenta it concentrates almost all the weight on 2–3 of the 10 candidates, and Dice drops from 0.756 to 0.329.
- The +0.04 for `agreement+consensus+image` on CryoET is within noise for 5 volumes, and the same combination hurts on placenta. Not adopted.
- `agreement+appearance` is the best on placenta, but it was added to the list after seeing that appearance worked there. Treat that result as a hypothesis, not evidence.

### Final quality score: equal weights, GT-calibrated directions (2026-12-17)

New file: `src/calibrated_score.py`. `src/fibsem_submission.py` now also writes `terms_fibsem.csv` with label-only FIB-SEM terms.

**Definition.** For candidate *i* in group *g* (a 3D volume or a FIB-SEM image) and term *t*:

```
z_it = (x_it − median_g x_t) / std_g x_t              within-group standardisation
Q_i  = (1/|T*|) · Σ_{t ∈ T*} s_t · z_it                 equal weights
```

**Calibration** is the only step that reads GT:

- ρ_gt = within-group Spearman between term *t* and the target *y*:
  - CryoET and placenta: *y* = true Dice.
  - FIB-SEM: *y* = 1 for the proofread slot, otherwise 0, because the task there is to **find the proofread label**.
- s_t = sign(mean ρ_gt), but only if that direction is reliable; otherwise s_t = 0.
  - With 5 or more groups: one-sided binomial sign test, p < 0.05.
  - With fewer than 5 groups: every group must have the same sign.
- T* = the terms with s_t ≠ 0. If T* is empty, the fallback is agreement with sign +1.

So the weights stay equal. GT decides only each term's direction and whether it is used. Scoring itself needs no GT.

**Evaluation** uses grouped cross-validation, refitting the calibration each fold. CryoET and placenta leave one GT volume out. FIB-SEM leaves one acquisition batch out, because near-duplicate images share a batch.

**Terms**

- CryoET and placenta: agreement, edge, app_self, physics.
- FIB-SEM: agreement, fg_frac, lone_frac, lone_blob_share, lone_blobs_mpx, boundary_density, roughness, frag_mpx, holes_mpx (defined in `fibsem_submission.py`).

**Calibrated signs** (fitted on all GT groups):

| Dataset | Used (sign) | Dropped (unreliable) |
|---|---|---|
| CryoET | agreement +, edge +, app_self + | physics (4 of 5 volumes agree) |
| Placenta | agreement +, edge −, app_self +, physics − | — (only 2 volumes, so unanimity is a weak test) |
| FIB-SEM | agreement +, fg_frac −, lone_blob_share −, roughness −, frag_mpx −, holes_mpx − | lone_frac, lone_blobs_mpx, boundary_density |

**Held-out results** (grouped CV):

| Dataset | Calibrated Q | Agreement only (no GT) | Equal weights, all +1 (no GT) |
|---|---|---|---|
| CryoET (Spearman / top-1 / regret) | **0.867 / 0.6 / 0.0045** | 0.819 / 0.4 / 0.008 | 0.824 / 0.8 / 0.001 |
| Placenta (Spearman / top-1 / regret) | 0.640 / 0.5 / 0.026 | **0.756** / 0.0 / 0.033 | 0.201 / 0.5 / 0.009 |
| FIB-SEM (proofread top-1 / mean rank / MRR) | **0.379 / 1.96 / 0.638** | 0.272 / 2.29 / 0.554 | – |

FIB-SEM chance level: top-1 = 0.25, mean rank = 2.5.

**What this shows**

- On FIB-SEM the proofread label tends to have **less foreground, smoother boundaries and fewer small fragments** than the model labels. The strongest single terms:
  - lowest roughness picks the proofread slot in 42.6% of images
  - lowest fg_frac in 39.6%
- The "lone dissent" idea did not work. The proofread label is *less* often the slot that alone disagrees with the other three.
- Equal weights dilute the strong FIB-SEM terms with weaker ones: 0.379 combined vs 0.426 for roughness alone. Using a single best term, or a stricter reliability threshold, would be a further GT-driven choice and should go through the same cross-validation.
- **Placenta:** calibrating on one volume and testing on the other is below agreement alone. With 2 GT volumes, calibration cannot be trusted there.
- **Guideline:** this score uses GT for calibration, which goes beyond "testing or validating" in the strict reading of the challenge guideline. For FIB-SEM it is easier to defend: `key.csv` is released as the answer key and a separate test set is held back.

Outputs go to `results/calibrated/<ds>/` on the server:

- `calibration.json` (signs, per-fold signs, CV means, references)
- `cv_per_group.csv`
- `scores_<ds>.csv`
- `submission_<ds>_rankings.csv`

```
python src/fibsem_submission.py --data data/fibsem/data.csv --root data/fibsem   # terms_fibsem.csv
python src/calibrated_score.py --dataset cryoet      # needs gtfree_qa.py score + evaluate first
python src/calibrated_score.py --dataset placenta
python src/calibrated_score.py --dataset fibsem
```

---

## Findings

1. **Which methods follow the GT guideline.** Agreement, `gtfree_qa.py`, `fibsem_submission.py` and CRF-QA use GT only for validation. The learned scorer and the error model train on GT.
2. **CRF-QA's "image-only CRF" is not image-only.** Its appearance term fits the intensity models on consensus cores of the *other* candidates (`fit_core_mixtures`, `crf_energy.py`). `app_self` removes that dependency. On CryoET it ranks better on Spearman (image-only 0.743 vs 0.610) but has a lower top-1 (0.4 vs 0.6).
3. **The two agreement scores differ a lot.** This repo's agreement (mean pairwise Dice) ranks much better than CRF-QA's consensus term (cross-entropy against a weighted soft consensus): 0.82 vs 0.64 on CryoET and 0.76 vs 0.37 on placenta. The likely reason is that mean Dice matches the metric being ranked.
4. **Methods using GT-free signals broadly agree with each other.** The learned scorer is the outlier: its rankings agree least with all the others, and on placenta it is unrelated to CRF-QA's image terms (ρ ≈ 0.01).
5. **Placenta** errors are mostly *missing* tissue. Image terms and topology priors cannot see this, and CRF-QA fails there (Spearman −0.07). Only agreement carries a clear signal.
6. **Which "best" to report.** Choosing one of the 7 pre-declared methods by looking at validation counts as validation. Tuning weights against the 7 GT volumes would amount to training on them.

---

## Open items

- [x] Finish the placenta `gtfree_qa.py` run and add its results here.
- [x] Test CRF-QA's consensus potential. It does not help (see above).
- [ ] Compare three methods on all datasets with one metric script:
  - A: learned scorer, held-out
  - B: CRF-QA
  - C: `gtfree_qa.py`

  A draft exists (`compare_three.py`, not yet in the repo). It uses CRF-QA's `energy`, not its newer `energy_calibrated` column, whose use of GT should be checked first. CRF-QA's result files were rewritten at 19:30, so their numbers may differ from the earlier comparison.
- [ ] Choose the submission per dataset. The candidates are `agreement+image` or `agreement` for 3D and agreement for FIB-SEM. Record why.
- [ ] Add `gtfree_qa.py` and `fibsem_submission.py` to [pipeline.md](pipeline.md).
- [ ] Copy `results/gtfree/` back from the server (results are git-ignored).
- [ ] FIB-SEM image-only terms. They are not ported yet, and CRF-QA's lamella prior did worse than agreement there (0.36 vs 0.54).
- [ ] Confirm with the organizers whether the FIB-SEM `key.csv` may be used for supervised training. This conflicts with the guideline above.
