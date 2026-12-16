# Branch `agreement-baselines`: what is here and what we found

Goal: rank the candidate segmentations of each image/volume by quality **without ground truth** (challenge 1.8). Ground truth is used only to train and to check the methods.

All scripts are in `src/` and are run from the repo root with the project venv.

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
| `error_model.py` | Small 2.5D U-Net. Takes the image slices and a candidate label slice and predicts per pixel whether the label is wrong. Gives the ranking and an error map | `results/error_model/` |
| `remote_jupyter.py` | Runs Python or shell code on the GPU Jupyter server, reading its URL and token from `.jupyter_remote`. `pyfile ... --detach log` starts long jobs in the background on the server | – |

Commands to reproduce the 3D submission:

```
python src/features_3d.py --root data/cryoet --min-obj 100 --all
python src/features_3d.py --root data/placenta --min-obj 1000 --all
python src/learn_scorer_3d.py results/features3d_cryoet_all.csv results/features3d_placenta_all.csv --predict-all
```

The last command writes `submission_cryoet_rankings.csv` and `submission_placenta_rankings.csv`. As the organizers asked, each has a single `file` column, ranked best first within each volume.

## 3. Results so far

All numbers are the mean Spearman correlation between a score and the true Dice of the candidates within one image or volume. 1 means perfect ordering and 0 means random. The 3D numbers come from leave-one-volume-out testing on the ground-truth volumes.

| Method | FIB-SEM | CryoET (5 vol.) | Placenta (2 vol.) | 3D pooled (7 vol.) |
|---|---|---|---|---|
| Agreement (voxel voting between candidates) | 0.89 among models; finds the proofread label 27% (chance 25%) | 0.82 | 0.76 | 0.80 |
| Edge alignment | 0.44–0.55; finds proofread 24–33% | 0.14–0.24 | inconsistent | – |
| Slice consistency | – | 0.29 | 0.25 | – |
| Learned scorer, label features + comparison with the volume median, no agreement | – | 0.66 | 0.70 | **0.80** (best pick in 3 of 7) |
| Learned scorer + agreement | – | 0.88 | 0.71 | 0.88 |

Main findings:

- **Agreement does not identify the expert label.** It separates good from bad candidates but cannot pick the best one. The organizers also discourage it for 3D, because voting between damaged copies of the ground truth approximately recovers the ground truth.
- **Single image or shape rules are weak and inconsistent.** Edge alignment works on one placenta volume and reverses on the other. Inspection showed that volume WL011 is low contrast and dominated by a crack or fold artefact.
- **CryoET labels are membrane shells,** that is, rings in each slice. Every label is open at the top and bottom (missing wedge), and the predictions have more broken rings than the ground truth.
- **The learned scorer without voxel voting matches agreement in the pooled 3D test (0.80).** It never saw ground-truth labels in training, yet it ranks the held-out ground truth above all predictions in 6 of 7 volumes. Caveat: its "comparison with the volume median" features (for example "labels more than is typical for this volume") are a mild, statistics-level form of consensus. Expect noise of about ±0.03 with only 7 volumes.
- **The error model works mechanically.** A first 200-step CPU run reached voxel AUROC 0.96 for the error map, but the ranking is not usable yet. Proper training is running on the GPU server.

## 4. Open items

- Train `error_model.py` properly on the GPU, with leave-one-volume-out on CryoET, then placenta. Add its score as a feature in `learn_scorer_3d.py`.
- Build the FIB-SEM learned scorer. Supervised training on the proofread labels is allowed. Split by scene, not by batch: near-duplicate images cross the batch boundaries of `split_data.py`.
- Combine with the CRF branch (`work/after-pull-changes-2026-12-16`). Its energy terms could become features here.
- Prepare the deliverables: error maps, a review-priority strategy, the write-up and the video.
