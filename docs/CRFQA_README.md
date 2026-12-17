# Machine-Learning-Hackathon

Repository for the Machine Learning for Microscopy Hackathon (2026). This project explores three microscopy datasets hosted on Zenodo, inspects a FIB-SEM sample, and prepares a development train/validation split.

## Run the pipeline

From the repository root:

```bash
uv run python main.py
```

The pipeline requires network access. It reads remote metadata, CSV files, preview images, and selected ZIP members without downloading complete datasets automatically.

## CRF-QA (segmentation quality without ground truth)

Implementation of [docs/CRF-QA Hackathon Execution Plan.pdf](CRF-QA%20Hackathon%20Execution%20Plan.pdf) for all three datasets ([problem statement](PROBLEM_STATEMENT.md)). The method uses **no ground truth at all**: fixed equal weights, nothing fitted. The sample GT (and FIB-SEM `key.csv`) is read only by the validation stage.

```bash
uv run python -m src.crfqa.pipeline --config configs/cryoet_vesicles.toml --workers 3 --fetch   # -> results/cryoet_crfqa
uv run python -m src.crfqa.pipeline --config configs/fibsem_lamella.toml  --workers 2 --fetch   # -> results/fibsem_crfqa
uv run python -m src.crfqa.pipeline --config configs/sct_placenta.toml    --workers 1 --fetch   # -> results/placenta_crfqa
uv run python -m src.crfqa.pipeline --limit 2               # quick smoke run (CryoET)
uv run python scripts/analyze_cryoet_data.py          # CryoET dataset analysis plots -> results/cryoet_data_analysis
uv run streamlit run app/dashboard.py                 # interactive triage dashboard (after the pipeline)
uv run python -m src.crfqa.plots results/cryoet_crfqa # re-draw figures only
uv run python -m unittest tests.test_cryoet_qa        # tests
```

Options: `--fetch` (download missing files from Zenodo; only the needed zip members are fetched), `--workers N`, `--data-dir`, `--output-dir`, `--no-plots`. Results are cached per volume, so re-runs are incremental. Placenta volumes are 512³ and need about 3–4 GB per worker. See [docs/CRFQA_Datasets.md](CRFQA_Datasets.md) for what differs per dataset.

**Method.** Each candidate `y_k` gets a Gibbs energy `E_w = w1·φcons + w2·φapp + w3·φedge + w4·φphys`. `Z(x)` cancels within a tomogram, so lower energy means a better mask.

| Term | Implementation ([src/crfqa/crf_energy.py](../src/crfqa/crf_energy.py)) |
|---|---|
| φcons | Cross-entropy against the leave-one-out consensus `P−k`; models are weighted by an iterative outlier down-weighting |
| φapp | Negative log-likelihood under class-conditional 2-component GMMs, fit on >80% / <20% consensus cores of the smoothed tomogram |
| φedge | Contrast-sensitive Potts `exp(−‖∇I‖²/2σ²)`, with σ from the robust gradient noise and z down-weighted (missing wedge). Used in local-optimality form: `E(y) − min(E(erode y), E(dilate y))` with in-plane ±1-voxel moves, because a correct boundary should be a local minimum |
| φphys | Mass in fragments under 20 voxels, plus merged blobs over 16k voxels (bigger than one 50 nm vesicle), plus a sphericity deficit `π^⅓(6V)^⅔/A` |

All four terms are standardised within a volume and summed with fixed weights ¼ each; the candidate with the lowest energy is selected ([ranker.py](../src/crfqa/ranker.py)). For placenta, φphys is a tissue-topology prior (small islands and enclosed cavities); for FIB-SEM it is a lamella-layout prior on the multi-class label map, and the other terms are averaged one-vs-rest over classes. The spatial maps ([spatial.py](../src/crfqa/spatial.py)) combine the Potts edge residual with the mean-field belief shift `KL(Q_CRF‖y*)` after 5 separable-Gaussian updates. Triage ([triage.py](../src/crfqa/triage.py)) uses `Risk = Var_k E + λ·min_k E` and Top-3 disjoint ROIs from a 3D integral image. Everything is vectorised NumPy/SciPy.

**Results (validation only, nothing fitted to GT)**

| Dataset (GT volumes) | Method | Spearman ρ | Top-1 (chance) | Dice regret |
|---|---|---|---|---|
| CryoET (5) | Consensus-only | 0.64 | 0.40 (0.125) | 0.011 |
| CryoET (5) | Image-only CRF | 0.69 | 0.40 (0.125) | 0.006 |
| CryoET (5) | **CRF-QA** | **0.70** | **0.60** (0.125) | **0.002** |
| CryoET (5) | CRF-QA (calibrated)* | 0.70 | 0.40 (0.125) | 0.006 |
| FIB-SEM (169) | Consensus-only | **0.54** | **0.29** (0.25) | **0.013** |
| FIB-SEM (169) | Image-only CRF | 0.14 | 0.27 (0.25) | 0.025 |
| FIB-SEM (169) | CRF-QA | 0.36 | 0.25 (0.25) | 0.020 |
| FIB-SEM (169) | CRF-QA (calibrated)* | 0.51 | 0.25 (0.25) | 0.016 |
| Placenta (2) | Consensus-only | **0.37** | 0.0 (0.1) | **0.032** |
| Placenta (2) | Image-only CRF | −0.31 | 0.0 (0.1) | 0.091 |
| Placenta (2) | CRF-QA | −0.07 | 0.0 (0.1) | 0.056 |
| Placenta (2) | CRF-QA (calibrated)* | 0.37 | 0.0 (0.1) | 0.032 |

\* **CRF-QA (calibrated)** is a comparison method that *does* use GT. It fits non-negative term weights to GT Dice by pairwise ranking, evaluated leave-one-volume-out, and writes a separate `submission_<dataset>_rankings_calibrated.csv`. It only helps where some terms carry no signal, by switching them off (FIB-SEM: consensus 0.70 / physics 0.28; placenta: consensus only). On CryoET it is no better than equal weights.

Caveats:
- **CryoET: small sample.** With only 5 GT tomograms the differences between the top methods are within noise. The robust finding is that image-only evidence ranks about as well as consensus.
- **FIB-SEM: the reference is one of the candidates** (the proofread slot). The energy orders candidates above chance and avoids bad labels, but cannot pick out the proofread label: the three models share biases that the proofreader corrected, so the best model looks more "consensual" than the proofread label.
- **Placenta: CRF-QA fails** (2 GT volumes). The candidates mostly *miss* tissue (GT 85% foreground, candidates 50–77%). The image terms and the tissue-topology prior cannot see missing tissue, and the prior even prefers the emptier labels. Only consensus has signal.
- **Spatial-map scores are inflated by consensus leakage.** The heatmap reaches voxel AUROC ≈ 0.99, but the plain ensemble-entropy baseline does the same. The image-only edge residual gets AUROC 0.54 (CryoET) and 0.78 (FIB-SEM). Top-3 ROIs contain 29% of errors in 3% of the volume on CryoET, but only 11% on FIB-SEM (thin boundary bands) and 1.5% in 0.6% of the volume on placenta (widespread errors).

**Outputs** (`results/<dataset>_crfqa/`):
- `submission_<dataset>_rankings.csv`: single `file` column, each volume's candidates listed best to worst.
- `candidate_rankings.csv`: all terms, sub-diagnostics, ranks, and Dice where GT exists.
- `triage_queue.csv`: review priority and ROIs per tomogram.
- `ablation_table.csv`, `localization_metrics.csv`, `evaluation_summary.json`
- `error_maps/*.mrc` (3D) or `*.tif` (FIB-SEM)
- `plots/`: ablation, energy vs Dice, term correlations, selected-candidate Dice, energy breakdown, energy matrix, triage queue, risk validation, ROC, triage efficiency, localisation summary, error overlays, heatmap MIP gallery, feature space, dashboard screenshot.

The data analysis (`results/cryoet_data_analysis/plots/`) covers dataset overview, slice montage, intensity distributions, candidate agreement, degradation taxonomy, component sizes, GT vesicle morphology, boundary intensity/gradient profiles, depth profile, missing-wedge orthoviews, and fragment statistics.

## Documentation

- [CRF-QA on CryoET: method, mathematics, results and how to interpret them](CRFQA_CryoET.md)
- [CRF-QA on Placenta sCT and FIB-SEM: what changes per dataset, results](CRFQA_Datasets.md)
- [The four CRF-QA potentials: intuition, formulas and what each detects](CRFQA_POTENTIALS.md)
- [Complete repository function and utility reference](REFERENCE.md)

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
