# Branch `agreement-baselines`: what is here and what we found

Goal: rank the candidate segmentations of each image/volume by quality **without ground truth** (challenge 1.8).

**How ground truth is used:** only to train and to check the methods, never at inference. A trained model scores new data from the image and the candidate labels alone. The organizers' Q&A explicitly allows this for FIB-SEM. For the 3D datasets we assume the same holds for the released sample ground truth; this still needs to be confirmed with the organizers. If not, the error model can be trained self-supervised on deliberately damaged predictions instead.

All scripts are in `src/` and are run from the repo root with the project venv. For a detailed, stage-by-stage description of every script, see [pipeline.md](pipeline.md).

## 1. Data

Data is not in git (`data/` is ignored). Layout:

```
data/fibsem/      data.csv, key.csv, labels.csv, data/hackathon/...   (dataset 3, 169 images x 4 labels)
data/cryoet/      image/ segmentations/ sample_groundtruth/           (dataset 1, 47 volumes x 8, GT for 5)
data/placenta/    image/ segmentations/ sample_groundtruth/           (dataset 2, 20 volumes x 10, GT for 2)
```

- **FIB-SEM:** download the four files from Zenodo record 24786597, then unzip `data.zip` into `data/fibsem/`.
- **CryoET and placenta:** use `src/fetch_zip_members.py`. It pulls only the files you name from inside the big Zenodo zips, resumes partial downloads and retries Zenodo's frequent 504 errors. The usage line is at the top of the script.

The two 3D folders match the layout of the CRF branch, so `--data-dir data/cryoet` works there too.

## 2. Scripts, in the order we used them

| Script | What it does | Writes to |
|---|---|---|
| `evaluate_dice_ranking.py` | FIB-SEM baseline. Scores each label by its mean Dice with the other 3 labels ("agreement"), then checks against `key.csv` | `results/baseline_*_per_image.csv` |
| `visualize_cases.py` | Shows the 4 labels of an image side by side, plus maps of where they disagree (`--failures N` or `--ids ...`) | `results/cases/` |
| `evaluate_volume_ranking.py` | The same agreement baseline for the 3D ground-truth volumes | `results/<dataset>_agreement.csv` |
| `edge_alignment.py` | Tests whether label boundaries sit on image edges | `results/*_edge_alignment.csv` |
| `slice_consistency.py` | Tests whether labels change smoothly from slice to slice | `results/*_slice_consistency.csv` |
| `features_3d.py` | Feature table with one row per 3D label, computed from the label alone (`--all` covers every volume). Features: fragments, object sizes, thickness, ring closure per slice, slice consistency, agreement | `results/features3d_*.csv` |
| `learn_scorer_3d.py` | Evaluates each feature, trains a scorer on the 3D features with leave-one-volume-out testing, and with `--predict-all` writes the ranking CSVs for submission | `results/rankings_3d/` |
| `error_model.py` | Small 2.5D U-Net. Input: image slices z−1, z, z+1 and the candidate label at z. Output: per-pixel probability that the label is wrong. Gives an estimated Dice per candidate for ranking, plus the error map. Runs on CPU or GPU. `--eval-only` reuses saved models, `--blank-image` replaces the image by plain grey (ablation test) | `results/error_model/<dataset>/` |
| `error_model.py --holdout final` | Trains the error model on all GT volumes, then scores every candidate of every volume (`scores_final.csv`). `--holdout maps --maps-for picks.csv` writes error maps for chosen candidates; GT volumes use their leave-one-out model so the maps can be validated honestly | `results/error_model/<dataset>/` |
| `error_model_fibsem.py` | The same idea for FIB-SEM (2D, 5 classes as one-hot channels, horizontal flips only). 5-fold cross-validation over *scenes* (near-duplicate images clustered by thumbnail correlation > 0.8, 52 groups), `--final` for the held-back test set, `--predict DATA_CSV` ranks a new set without key.csv, `--maps-for` writes error maps | `results/error_model/fibsem/` |
| `remote_jupyter.py` | Runs code on the GPU Jupyter server through its API: `ping`, `sh`, `py`, `pyfile` (with `--args`, `--cwd`, and `--detach log` for background jobs that survive disconnects), `put` (upload a file) and `get` (download a file, `--out`) | – |

Commands to reproduce the 3D submission:

```
python src/features_3d.py --root data/cryoet --min-obj 100 --all
python src/features_3d.py --root data/placenta --min-obj 1000 --all
# on the GPU server: leave-one-out models (validation) and the final model (all volumes)
python src/error_model.py --root data/cryoet   --holdout all   --steps 3000 --batch 32 --pos-weight 2
python src/error_model.py --root data/cryoet   --holdout final --steps 3000 --batch 32 --pos-weight 2
python src/error_model.py --root data/placenta --holdout all   --steps 3000 --batch 32 --pos-weight 2
python src/error_model.py --root data/placenta --holdout final --steps 3000 --batch 32 --pos-weight 2
# locally, after fetching the four scores files with `remote_jupyter.py get`
python src/learn_scorer_3d.py results/features3d_cryoet_all.csv results/features3d_placenta_all.csv \
    --extra results/error_model/cryoet/scores_all.csv results/error_model/placenta/scores_all.csv \
            results/error_model/cryoet/scores_final.csv results/error_model/placenta/scores_final.csv \
    --predict-all --out results/rankings_3d_final
```

The last command writes `submission_cryoet_rankings.csv` (47 volumes) and `submission_placenta_rankings.csv` (20 volumes). As the organizers asked, each has a single `file` column, ranked best first within each volume. The model is gradient boosting on **error model + label features + comparison with the volume median, without agreement** (the default `--features`). With several `--extra` files the first one wins, so GT volumes get their leave-one-out error-model score and all other volumes the final model's score. `scores_<ds>.csv` also has `score_oof`: for GT volumes the score of a scorer fitted without that volume, used when the GT volumes validate anything downstream.

### Training on the GPU server

1. Put the server URL in `.jupyter_remote` (committed, no token) and your token in `.jupyter_remote.local`. The second file is git-ignored; never commit a token, because the repo is public.
2. Download the data on the server:
   `python src/remote_jupyter.py pyfile src/fetch_zip_members.py --cwd hackathon --detach dl.log --args "<zip url> '<regex>' data/cryoet"`
3. Start training in the background:
   `python src/remote_jupyter.py pyfile src/error_model.py --cwd hackathon --detach train.log --args "--root data/cryoet --holdout all --steps 3000 --batch 32 --pos-weight 2"`
4. Check progress with `python src/remote_jupyter.py sh "tail ~/hackathon/train.log"`. Results land in `~/hackathon/results/error_model/` on the server.

On the T4, training takes about 0.11 s per step, so one held-out volume takes about 6 minutes. On a laptop CPU it is about 1.2 s per step.

## 3. Results so far

All numbers are the mean Spearman correlation between a score and the true Dice of the candidates within one image or volume. 1 means perfect ordering and 0 means random. The 3D numbers come from leave-one-volume-out testing on the ground-truth volumes.

| Method | FIB-SEM | CryoET (5 vol.) | Placenta (2 vol.) | 3D pooled (7 vol.) |
|---|---|---|---|---|
| Agreement (voxel voting between candidates) | 0.89 among models; finds the proofread label 27% (chance 25%) | 0.82 | 0.76 | 0.80 |
| Edge alignment | 0.44–0.55; finds proofread 24–33% | 0.14–0.24 | inconsistent | – |
| Slice consistency | – | 0.29 | 0.25 | – |
| Learned scorer, label features + comparison with the volume median, no agreement | – | 0.59–0.66 | 0.70 | 0.80–0.82 |
| **Error model alone** (image + label, each candidate judged on its own) | – | 0.63 | **0.79** | 0.68 |
| Error model with the image blanked (ablation) | – | 0.36 | – | – |
| **Learned scorer + error model, no agreement** | – | 0.72–0.80 | 0.80–0.85 | **0.86** (gradient boosting; ground truth ranked 1st in 7 of 7) |
| Learned scorer + agreement (+ error model) | – | 0.88 (0.89) | 0.71 (0.85) | 0.88 (0.87) |
| **FIB-SEM error model** (5-fold CV over scenes) | 0.47 all 4 slots, 0.64 among models; finds proofread **30%**, ranks it last in only 15 of 169 | – | – | – |
| FIB-SEM error model + agreement (rank average) | 0.54 all 4, 0.76 among models; finds proofread 28% | – | – | – |

Where a range is given, it spans ridge and gradient boosting. The error map's voxel AUROC is 0.997 on CryoET and 0.96 on placenta, falling to 0.77 on CryoET with the image blanked. These values are flattered by the large, easy background.

Main findings:

- **Agreement does not identify the expert label.** It separates good from bad candidates but cannot pick the best one. For 3D the organizers wrote that combining the predictions to approximate the ground truth is "at odds with the purpose of the challenge" (the real use case is a few predictions of different quality). **Decision: agreement is not used in the 3D submission.** It added about +0.07 on CryoET once the error model was in, nothing on placenta and nothing pooled (0.864 without, 0.854 with), and that gain comes from exactly the redundancy the organizers describe. It stays in the tables as a baseline.
- **FIB-SEM: the error model does not beat agreement.** It finds the proofread label slightly more often (30% against 27%, within noise for 169 images) and almost never ranks it last, but orders the candidates worse (0.47 against 0.55). Combining the two does not help. The FIB-SEM candidates are independent models that differ from the expert by small, systematic boundary shifts, which is the hardest case for every method we tried. The error maps do carry signal there: near the class boundaries AUROC 0.81 and average precision 0.36, against a base error rate of 0.12.
- **Single image or shape rules are weak and inconsistent.** Edge alignment works on one placenta volume and reverses on the other. Inspection showed that volume WL011 is low contrast and dominated by a crack or fold artefact.
- **CryoET labels are membrane shells,** that is, rings in each slice. Every label is open at the top and bottom (missing wedge), and the predictions have more broken rings than the ground truth.
- **The learned scorer without voxel voting matches agreement in the pooled 3D test (0.80).** It never saw ground-truth labels in training, yet it ranks the held-out ground truth above all predictions in 6 of 7 volumes. Caveat: its "comparison with the volume median" features (for example "labels more than is typical for this volume") are a mild, statistics-level form of consensus. Expect noise of about ±0.03 with only 7 volumes.
- **The error model judges each candidate on its own and really uses the image.** On CryoET it reaches 0.63, the best of any method that does not compare candidates. With the image blanked it drops to 0.36, so most of the signal comes from checking the label against the image. In every held-out volume it ranks the ground truth above all predictions.
- **On placenta the error model beats agreement** (0.79 against 0.76), although each run trained on a single volume and the two volumes look very different.
- **The best result without voxel voting is the learned scorer plus the error model: 0.86 pooled over 7 volumes,** above agreement (0.80). On CryoET alone, agreement is still ahead (0.82 against 0.72–0.80).
- **Caveats:** with 7 volumes, expect noise of about ±0.03. The error-model scores of the *training* volumes came from models that had seen the test volume's ground truth. That leak is small but present; a fully clean test needs nested training.

## 4. Open items

- The organizers were asked whether the released 3D sample ground truth may be used for supervised training; no answer yet. If not, the GT-free fallback is `gtfree_qa.py` `agreement+image` on `agreement-baselines-v2` (CryoET 0.82), or an error model trained self-supervised on deliberately damaged labels.
- Decide the FIB-SEM method for the held-back test set: agreement (better ordering) or the error model (finds the proofread label slightly more often).
- Error maps, risk queue and review regions for our method live on branch `error-maps-and-triage` (review stage `src/review/triage_review.py` and the dashboard).
- Write-up and video.
