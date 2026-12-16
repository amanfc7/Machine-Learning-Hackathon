"""CRF-QA for the Synaptic Vesicles CryoET dataset (compatibility entry point).

The implementation lives in the ``src.crfqa`` package:

    loaders.py     MRC/TIFF ingestion, percentile clip + z-score, MAD noise
    crf_energy.py  phi_cons, phi_app, phi_edge, phi_phys Gibbs potentials
    spatial.py     edge-residual + mean-field belief-shift heatmaps
    ranker.py      pairwise weight calibration with LOTO-CV, ablations
    triage.py      dataset risk score + 3D sliding-window Top-K ROIs
    metrics.py     ranking fidelity, voxel AUROC, triage efficiency
    plots.py       all result figures
    pipeline.py    end-to-end orchestration
"""

from src.crfqa.crf_energy import score_predictions
from src.crfqa.loaders import estimate_gradient_noise, normalize_volume
from src.crfqa.pipeline import main, run_cryoet_qa
from src.crfqa.spatial import spatial_error_maps
from src.crfqa.triage import propose_rois

__all__ = [
    "estimate_gradient_noise",
    "main",
    "normalize_volume",
    "propose_rois",
    "run_cryoet_qa",
    "score_predictions",
    "spatial_error_maps",
]

if __name__ == "__main__":
    main()
