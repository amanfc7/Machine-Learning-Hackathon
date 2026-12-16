# Machine-Learning-Hackathon

Repository for the Machine Learning for Microscopy Hackathon (2026). This project explores three microscopy datasets hosted on Zenodo, inspects a FIB-SEM sample, and prepares a development train/validation split.

## Run the pipeline

From the repository root:

```bash
uv run python main.py
```

The pipeline requires network access. It reads remote metadata, CSV files, preview images, and selected ZIP members without downloading complete datasets automatically.

## CRF-QA on CryoET (segmentation quality without ground truth)

Implementation of [docs/CRF-QA Hackathon Execution Plan.pdf](docs/CRF-QA%20Hackathon%20Execution%20Plan.pdf) for the Synaptic Vesicles CryoET dataset ([problem statement](docs/PROBLEM_STATEMENT.md)). It expects the unzipped data in `data/CryoET_Synaptic_Vesicle/{image,segmentations,sample_groundtruth}`.

```bash
uv run python main.py --cryoet-qa                      # full pipeline + plots -> results/cryoet_crfqa
uv run python main.py --cryoet-qa --limit 2           # quick smoke run
uv run python scripts/analyze_cryoet_data.py          # dataset analysis plots -> results/cryoet_data_analysis
uv run python app/dashboard.py                        # interactive triage viewer (after the pipeline)
uv run python -m src.crfqa.plots results/cryoet_crfqa # re-draw figures only
uv run python -m unittest tests.test_cryoet_qa        # tests
```

Options: `--workers N` (≈2–3 GB RAM per worker), `--config configs/cryoet_vesicles.toml`, `--output-dir`, `--no-plots`. Per-tomogram results are cached, so re-runs are incremental. The full run (47 tomograms, 3 workers) takes about 25 minutes.

**Method.** Each candidate `y_k` gets a Gibbs energy `E_w = w1·φcons + w2·φapp + w3·φedge + w4·φphys`. `Z(x)` cancels within a tomogram, so lower energy means a better mask.

| Term | Implementation ([src/crfqa/crf_energy.py](src/crfqa/crf_energy.py)) |
|---|---|
| φcons | Cross-entropy against the leave-one-out consensus `P−k`; models are weighted by an iterative outlier down-weighting |
| φapp | Negative log-likelihood under class-conditional 2-component GMMs, fit on >80% / <20% consensus cores of the smoothed tomogram |
| φedge | Contrast-sensitive Potts `exp(−‖∇I‖²/2σ²)`, with σ from the robust gradient noise and z down-weighted (missing wedge). Used in local-optimality form: `E(y) − min(E(erode y), E(dilate y))` with in-plane ±1-voxel moves, because a correct boundary should be a local minimum |
| φphys | Mass in fragments under 20 voxels, plus merged blobs over 16k voxels (bigger than one 50 nm vesicle), plus a sphericity deficit `π^⅓(6V)^⅔/A` |

The weights are calibrated by non-negative pairwise logistic ranking with leave-one-tomogram-out CV ([ranker.py](src/crfqa/ranker.py)). The spatial maps ([spatial.py](src/crfqa/spatial.py)) combine the Potts edge residual with the mean-field belief shift `KL(Q_CRF‖y*)` after 5 separable-Gaussian updates, and are exported as float16 `.mrc` files. Triage ([triage.py](src/crfqa/triage.py)) uses `Risk = Var_k E + λ·min_k E` and Top-3 64³ ROIs from a 3D integral image. Everything is vectorised NumPy/SciPy; the plan's PyTorch backend wasn't needed.

**Results (5 GT tomograms, leave-one-tomogram-out; random gives ρ = 0 and Top-1 = 0.125)**

| Method | Spearman ρ | Kendall τ | Top-1 | Dice regret |
|---|---|---|---|---|
| Consensus-only | 0.64 | 0.49 | 0.40 | 0.011 |
| Edge-only (image only) | 0.49 | 0.36 | 0.40 | 0.010 |
| Image-only CRF, calibrated (no consensus) | **0.63** | **0.50** | **0.60** | **0.005** |
| Uncalibrated CRF | 0.60 | 0.46 | 0.60 | 0.012 |
| Calibrated CRF-QA | 0.60 | 0.44 | 0.40 | 0.006 |

Caveats:
- **Small sample.** With only 5 GT tomograms, the differences between the top methods are within noise. The robust finding is that image-only evidence (mainly φedge) ranks about as well as consensus. This matters because the organisers warned that voting between degraded copies approximately recovers the GT.
- **Spatial-map scores are inflated by that same leakage.** The heatmap and belief-shift reach voxel AUROC ≈ 0.99, and capture almost all error voxels in the top 5% of the volume. But the plain ensemble-entropy baseline does the same, because both rely on the consensus. The image-only edge residual gets AUROC ≈ 0.61. The Top-3 ROIs cover 2.5% of the volume and contain about 28% of the true errors, roughly 11× the background error density.

**Outputs** (`results/cryoet_crfqa/`):
- `submission_cryoet_rankings.csv`: single `file` column, each tomogram's variants listed best to worst.
- `candidate_rankings.csv`: all terms, sub-diagnostics, ranks, and Dice where GT exists.
- `triage_queue.csv`: review priority and ROIs per tomogram.
- `ablation_table.csv`, `localization_metrics.csv`, `evaluation_summary.json`
- `error_maps/*.mrc`
- `plots/`: ablation, energy vs Dice, term correlations, LOTO weights, selected-candidate Dice, energy breakdown, energy matrix, triage queue, risk validation, ROC, triage efficiency, localisation summary, error overlays, heatmap MIP gallery, feature space, dashboard screenshot.

The data analysis (`results/cryoet_data_analysis/plots/`) covers dataset overview, slice montage, intensity distributions, candidate agreement, degradation taxonomy, component sizes, GT vesicle morphology, boundary intensity/gradient profiles, depth profile, missing-wedge orthoviews, and fragment statistics.

## Documentation

- [CRF-QA on CryoET: method, mathematics, results and how to interpret them](docs/CRFQA_CryoET.md)
- [Complete repository function and utility reference](docs/REFERENCE.md)

## Pipeline overview

1. Inspect the Synaptic Vesicles Cryo-ET record.
2. Inspect the Human Placenta Synchrotron CT record.
3. Inspect the FIB-SEM Lamella Milling record.
4. Load FIB-SEM sample `img_0001` and compare the model masks with the proofread mask.
5. Create a fixed train/validation dataset split.

## Generated outputs

- `Microscopy_Dataset_Inspection/inspection_results/dataset_report.json`
- `Microscopy_Dataset_Inspection/inspection_results/*_image_statistics.csv`
- `Microscopy_Dataset_Inspection/inspection_results/*_preview.png`
- `results/img_0001_comparison.png`
- `results/dataset_split.csv`

## Source modules

- `main.py`: Pipeline entry point.
- `src/data_loader.py`: Remote Zenodo inspection utilities.
- `src/fibsem_loader.py`: Remote FIB-SEM TIFF and mask loader.
- `src/split_data.py`: FIB-SEM split creation.
- `src/model.py`: Reserved for model implementation.
- `src/evaluation.py`: Reserved for evaluation implementation.
- `src/quality_features.py`: Reserved for image-quality features.
- `src/cryoet_qa.py`: Compatibility entry point for the CryoET CRF-QA pipeline.
- `src/crfqa/`: CRF-QA package (`config`, `loaders`, `crf_energy`, `spatial`, `ranker`, `triage`, `metrics`, `plots`, `pipeline`).
- `configs/cryoet_vesicles.toml`: CRF-QA hyperparameters for CryoET.
- `scripts/analyze_cryoet_data.py`: Standalone CryoET dataset analysis and plots.
- `app/dashboard.py`: Interactive triage dashboard.
