"""CRF-QA: diagnostic CRF energies for segmentation quality assessment without GT."""

from .config import CRFQAConfig
from .crf_energy import TERM_NAMES, score_predictions

__all__ = ["CRFQAConfig", "TERM_NAMES", "score_predictions", "run_cryoet_qa"]


def run_cryoet_qa(*args, **kwargs):
    from .pipeline import run_cryoet_qa as _run
    return _run(*args, **kwargs)
