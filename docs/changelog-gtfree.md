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

### `gtfree_qa.py` on placenta

Still running when this was written. The results go to `results/gtfree/placenta/` on the server.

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

- [ ] Finish the placenta `gtfree_qa.py` run and add its results here.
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
