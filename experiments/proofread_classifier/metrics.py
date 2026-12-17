"""Metrics for the proofread-identification experiment."""
import numpy as np
from sklearn.metrics import roc_auc_score


def metrics(meta, p):
    """meta: one row per label with image_id and is_proof; p: predicted score per label (higher = proofread).

    Returns label-level AUROC and accuracy at 0.5, and per image the proofread top-1, mean rank and MRR.
    """
    m = meta.assign(p=p)
    ranks = [int((g.p > g.p[g.is_proof == 1].iloc[0]).sum()) + 1 for _, g in m.groupby("image_id")]
    return {"auroc": float(roc_auc_score(m.is_proof, m.p)), "acc@0.5": float(((m.p > 0.5) == m.is_proof).mean()),
            "proofread_top1": float(np.mean(np.array(ranks) == 1)), "proofread_mean_rank": float(np.mean(ranks)),
            "mrr": float(np.mean(1 / np.array(ranks))), "images": int(m.image_id.nunique())}
