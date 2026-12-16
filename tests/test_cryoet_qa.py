import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from scipy import ndimage

from src.crfqa.config import CRFQAConfig
from src.crfqa.crf_energy import ContrastModel, phi_edge, phi_physics, score_predictions
from src.crfqa.loaders import normalize_volume, read_volume
from src.crfqa.metrics import histogram_counts, ranking_metrics, roc_from_counts, triage_curve
from src.crfqa.pipeline import run_cryoet_qa
from src.crfqa.ranker import fit_pairwise_weights
from src.crfqa.spatial import spatial_error_maps
from src.crfqa.triage import propose_rois


def synthetic_volume(seed: int = 0, shape=(24, 64, 64)):
    """Dark spherical 'vesicles' on a noisy background + a GT mask."""
    rng = np.random.default_rng(seed)
    z, y, x = np.indices(shape)
    mask = np.zeros(shape, dtype=bool)
    for cz, cy, cx in ((12, 16, 16), (12, 44, 20), (10, 30, 46), (14, 50, 50)):
        mask |= (2.0 * (z - cz)) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= 36
    image = np.where(mask, -1.0, 0.5) + rng.normal(0, 0.25, shape)
    return image.astype(np.float32), mask


def degraded_candidates(mask: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    plane = np.zeros((3, 3, 3), dtype=bool)
    plane[1] = ndimage.generate_binary_structure(2, 1)
    speckle = mask | (rng.random(mask.shape) < 0.01)
    return np.stack([
        mask,
        ndimage.binary_dilation(mask, plane),
        ndimage.binary_erosion(mask, plane),
        speckle,
        ndimage.binary_dilation(mask, plane, iterations=2),
    ])


class EnergyTests(unittest.TestCase):
    def setUp(self):
        self.config = CRFQAConfig()
        raw, self.mask = synthetic_volume()
        self.image = normalize_volume(raw)
        self.predictions = degraded_candidates(self.mask)

    def test_normalization(self):
        self.assertAlmostEqual(float(self.image.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(self.image.std()), 1.0, places=3)

    def test_features_are_finite_and_shaped(self):
        result = score_predictions(self.image, self.predictions, self.config.energy, self.config.preprocess)
        self.assertEqual(result.features.shape, (5, 4))
        self.assertTrue(np.isfinite(result.features).all())
        self.assertAlmostEqual(float(result.model_weights.sum()), 1.0)
        self.assertEqual(len(result.diagnostics), 5)

    def test_edge_term_prefers_true_boundary(self):
        contrast = ContrastModel.build(self.image, self.config.preprocess, self.config.energy)
        true_edge = phi_edge(self.mask, contrast)["edge"]
        self.assertLess(true_edge, phi_edge(self.predictions[1], contrast)["edge"])
        self.assertLess(true_edge, phi_edge(self.predictions[2], contrast)["edge"])
        self.assertLess(true_edge, 0.0)  # local minimum under +-1 voxel moves

    def test_physics_term_flags_speckle(self):
        clean = phi_physics(self.mask, self.config.energy)["physics"]
        noisy = phi_physics(self.predictions[3], self.config.energy)["physics"]
        self.assertLess(clean, noisy)

    def test_uncalibrated_energy_ranks_truth_first(self):
        result = score_predictions(self.image, self.predictions, self.config.energy, self.config.preprocess)
        from src.crfqa.ranker import energy_scores
        self.assertEqual(int(np.argmin(energy_scores(result.features, np.ones(4) / 4))), 0)


class SpatialAndTriageTests(unittest.TestCase):
    def test_maps_and_rois(self):
        config = CRFQAConfig()
        raw, mask = synthetic_volume(1)
        image = normalize_volume(raw)
        predictions = degraded_candidates(mask, 1)
        result = score_predictions(image, predictions, config.energy, config.preprocess)
        contrast = ContrastModel.build(image, config.preprocess, config.energy)
        maps = spatial_error_maps(contrast, predictions, result.model_weights, 1, config.energy, config.spatial)
        for name in ("heatmap", "edge_residual", "belief_shift", "disagreement"):
            self.assertEqual(maps[name].shape, image.shape)
            self.assertTrue(np.isfinite(maps[name]).all())
            self.assertGreaterEqual(float(maps[name].min()), 0.0)
        # The dilated candidate's errors should be localised better than chance.
        error = predictions[1] ^ mask
        _, _, auroc = roc_from_counts(*histogram_counts(maps["heatmap"], error)[:2])
        self.assertGreater(auroc, 0.6)
        rois = propose_rois(maps["heatmap"], count=3, window=(8, 16, 16), downsample=2)
        self.assertGreaterEqual(len(rois), 1)
        for roi in rois:
            self.assertTrue(all(0 <= s < e <= n for s, e, n in zip(roi["start_zyx"], roi["end_zyx"], image.shape)))

    def test_roi_finds_hotspot(self):
        heatmap = np.zeros((32, 64, 64), dtype=np.float32)
        heatmap[8:16, 40:56, 4:20] = 1.0
        roi = propose_rois(heatmap, count=1, window=(8, 16, 16), downsample=2)[0]
        self.assertEqual(roi["start_zyx"], [8, 40, 4])


class MetricTests(unittest.TestCase):
    def test_ranking_metrics(self):
        dice = np.array([0.9, 0.8, 0.7, 0.6])
        perfect = ranking_metrics(np.array([1.0, 2.0, 3.0, 4.0]), dice)
        self.assertEqual(perfect["top1_accuracy"], 1.0)
        self.assertAlmostEqual(perfect["spearman"], 1.0)
        self.assertAlmostEqual(perfect["kendall_tau"], 1.0)
        self.assertAlmostEqual(perfect["ndcg"], 1.0)
        worst = ranking_metrics(np.array([4.0, 3.0, 2.0, 1.0]), dice)
        self.assertAlmostEqual(worst["spearman"], -1.0)
        self.assertAlmostEqual(worst["dice_regret"], 0.3)

    def test_roc_and_triage(self):
        labels = np.zeros(1000, dtype=bool)
        labels[:100] = True
        scores = np.where(labels, 1.0, 0.0) + np.linspace(0, 0.01, 1000)
        _, _, auroc = roc_from_counts(*histogram_counts(scores, labels)[:2])
        self.assertGreater(auroc, 0.99)
        fractions, capture = triage_curve(scores, labels)
        self.assertTrue(np.all(np.diff(capture) >= 0))
        self.assertAlmostEqual(float(capture[-1]), 1.0)
        self.assertAlmostEqual(float(np.interp(0.1, fractions, capture)), 1.0, places=2)

    def test_pairwise_weights_find_informative_term(self):
        rng = np.random.default_rng(0)
        volumes = []
        for _ in range(4):
            dice = rng.uniform(0.7, 0.9, 8)
            features = rng.normal(size=(8, 4))
            features[:, 2] = -dice * 10 + rng.normal(0, 0.05, 8)  # informative edge term
            volumes.append({"features": features, "dice": dice})
        weights = fit_pairwise_weights(volumes)
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        self.assertTrue((weights >= 0).all())
        self.assertEqual(int(np.argmax(weights)), 2)


class PipelineTests(unittest.TestCase):
    def test_end_to_end_with_ground_truth(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "CryoET_Synaptic_Vesicle"
            for sub in ("image", "segmentations", "sample_groundtruth"):
                (root / sub).mkdir(parents=True)
            for v in range(1, 5):
                vid = f"CryoET{v:03d}"
                raw, mask = synthetic_volume(v, shape=(16, 64, 64))
                tifffile.imwrite(root / "image" / f"{vid}.tiff", raw)
                if v <= 3:
                    tifffile.imwrite(root / "sample_groundtruth" / f"{vid}_gt.tiff", mask.astype(np.uint8))
                for k, prediction in enumerate(degraded_candidates(mask, v)):
                    tifffile.imwrite(root / "segmentations" / f"{vid}_pred_{k + 10:03d}.tif",
                                     prediction.astype(np.uint8))
            config = CRFQAConfig()
            config.triage.roi_window_zyx = (8, 32, 32)
            out = Path(tmp) / "results"
            summary = run_cryoet_qa(root, out, config=config, workers=1, make_plots=True)
            self.assertEqual(summary["volumes_scored"], 4)
            self.assertEqual(len(summary["annotated_volumes"]), 3)
            self.assertIn("Calibrated CRF-QA", summary["ablation"])
            for name in ("candidate_rankings.csv", "submission_cryoet_rankings.csv", "triage_queue.csv",
                         "ablation_table.csv", "localization_metrics.csv", "evaluation_summary.json"):
                self.assertTrue((out / name).is_file(), name)
            submission = (out / "submission_cryoet_rankings.csv").read_text().splitlines()
            self.assertEqual(submission[0], "file")
            self.assertEqual(len(submission), 1 + 4 * 5)
            heatmaps = sorted((out / "error_maps").glob("*.mrc"))
            self.assertEqual(len(heatmaps), 4)
            self.assertEqual(read_volume(heatmaps[0]).shape, (16, 64, 64))
            self.assertGreaterEqual(len(list((out / "plots").glob("*.png"))), 10)
            json.loads((out / "evaluation_summary.json").read_text())


if __name__ == "__main__":
    unittest.main()
