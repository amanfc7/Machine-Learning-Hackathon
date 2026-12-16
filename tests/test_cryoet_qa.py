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
from src.crfqa.ranker import CALIBRATED, evaluate_methods, fit_calibrated_weights, normalized_weights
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

    def test_fixed_weights_and_evaluation(self):
        weights = normalized_weights((1, 1, 1, 1), mask=(False, True, True, True))
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        self.assertEqual(weights[0], 0.0)
        dice = np.array([0.9, 0.8, 0.7])
        features = np.c_[-dice, -dice, -dice, -dice]
        results = evaluate_methods([{"volume_id": "v", "features": features, "dice": dice}], np.ones(4) / 4)
        self.assertEqual(results["CRF-QA"]["top1_accuracy"], 1.0)
        self.assertAlmostEqual(results["Image-only CRF"]["spearman"], 1.0)


class CalibrationTests(unittest.TestCase):
    def test_calibration_finds_the_informative_term(self):
        rng = np.random.default_rng(0)
        volumes = []
        for v in range(6):
            dice = rng.uniform(0.7, 0.95, 8)
            features = rng.normal(size=(8, 4))
            features[:, 2] = -dice * 10 + rng.normal(0, 0.05, 8)  # only the edge term tracks Dice
            volumes.append({"volume_id": f"V{v}", "features": features, "dice": dice})
        weights = fit_calibrated_weights(volumes)
        self.assertAlmostEqual(weights.sum(), 1.0)
        self.assertTrue((weights >= 0).all())
        self.assertEqual(int(np.argmax(weights)), 2)
        result = evaluate_methods(volumes, normalized_weights((0.25,) * 4))[CALIBRATED]
        self.assertEqual(len(result["volumes"]), 6)  # one leave-one-out fold per GT volume
        self.assertGreater(result["spearman"], 0.9)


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
            self.assertEqual(len(summary["validation_volumes"]), 3)
            self.assertIn("CRF-QA", summary["ablation"])
            self.assertIn(CALIBRATED, summary["ablation"])
            self.assertTrue((out / "submission_cryoet_rankings_calibrated.csv").is_file())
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

            # The method must not depend on ground truth: hide it and rerun.
            hidden = Path(tmp) / "hidden_gt"
            (root / "sample_groundtruth").rename(hidden)
            out_no_gt = Path(tmp) / "results_no_gt"
            summary_no_gt = run_cryoet_qa(root, out_no_gt, config=config, workers=1, make_plots=False)
            self.assertEqual(summary_no_gt["validation_volumes"], [])
            self.assertFalse((out_no_gt / "submission_cryoet_rankings_calibrated.csv").exists())
            self.assertEqual((out / "submission_cryoet_rankings.csv").read_text(),
                             (out_no_gt / "submission_cryoet_rankings.csv").read_text())
            self.assertEqual(summary["regions_of_interest"], summary_no_gt["regions_of_interest"])


def synthetic_lamella(seed: int, shape=(96, 128)):
    """2D multi-class scene: trench (4), lamella (2) inside it, band (1) below the lamella."""
    rng = np.random.default_rng(seed)
    labels = np.zeros(shape, dtype=np.uint8)
    labels[10:90, 40:90] = 4
    labels[30 + seed:45 + seed, 45:85] = 2
    labels[45 + seed:55 + seed, 45:85] = 1
    brightness = np.array([0.5, 0.2, 1.0, 0.0, -0.8])
    image = brightness[labels] + rng.normal(0, 0.15, shape)
    return image.astype(np.float32), labels


class MultiDatasetTests(unittest.TestCase):
    def test_fibsem_multiclass_2d(self):
        import pandas as pd
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "FIBSEM"
            rows, key = [], []
            for v in range(1, 4):
                vid = f"img_{v:04d}"
                image, labels = synthetic_lamella(v)
                rng = np.random.default_rng(v)
                speckled = labels.copy()
                speckled[rng.random(labels.shape) < 0.02] = 2
                shifted = np.roll(labels, 6, axis=1)
                swapped = labels.copy()
                swapped[labels == 1] = 0
                candidates = {"A": speckled, "B": labels, "C": shifted, "D": swapped}
                order = list("ABCD")
                order = order[v % 4:] + order[:v % 4]  # rotate where the proofread slot sits
                paths = {}
                for slot, name in zip(order, "BACD"):
                    rel = f"data/hackathon/b/{v}/sem-{slot}_labels/{vid}.tif"
                    (root / "raw" / f"sem-{slot}_labels").mkdir(parents=True, exist_ok=True)
                    tifffile.imwrite(root / "raw" / f"sem-{slot}_labels" / f"{vid}.tif", candidates[name])
                    paths[slot] = (rel, "proofread" if name == "B" else f"model_{'ACD'.index(name) + 1}")
                (root / "raw" / "sem-A").mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(root / "raw" / "sem-A" / f"{vid}.tif", (image * 60 + 120).astype(np.uint8))
                rows.append({"image_id": vid, "image": f"data/hackathon/b/{v}/sem-A/{vid}.tif",
                             **{f"label_{s}": paths[s][0] for s in "ABCD"}})
                key.append({"image_id": vid, **{s: paths[s][1] for s in "ABCD"}})
            pd.DataFrame(rows).to_csv(root / "data.csv", index=False)
            pd.DataFrame(key).to_csv(root / "key.csv", index=False)
            config = CRFQAConfig.from_toml("configs/fibsem_lamella.toml")
            config.data.root = str(root)
            config.triage.roi_window_zyx = (1, 32, 32)
            out = Path(tmp) / "out"
            summary = run_cryoet_qa(None, out, config=config, workers=1, make_plots=True)
            self.assertEqual(summary["volumes_scored"], 3)
            self.assertEqual(len(summary["validation_volumes"]), 3)
            submission = (out / "submission_fibsem_rankings.csv").read_text().splitlines()
            self.assertEqual(len(submission), 1 + 3 * 4)
            self.assertEqual(len(list((out / "error_maps").glob("*.tif"))), 3)
            self.assertGreaterEqual(len(list((out / "plots").glob("*.png"))), 10)
            # Key hidden -> identical method output.
            (root / "key.csv").rename(Path(tmp) / "key_hidden.csv")
            out2 = Path(tmp) / "out2"
            run_cryoet_qa(None, out2, config=config, workers=1, make_plots=False)
            self.assertEqual((out / "submission_fibsem_rankings.csv").read_text(),
                             (out2 / "submission_fibsem_rankings.csv").read_text())

    def test_slab_streaming_matches_shapes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "Placenta"
            for sub in ("image", "segmentations", "sample_groundtruth"):
                (root / sub).mkdir(parents=True)
            for v in (1, 2):
                vid = f"WL{v:03d}"
                raw, mask = synthetic_volume(v, shape=(20, 48, 48))
                tifffile.imwrite(root / "image" / f"{vid}.tif", raw)
                tifffile.imwrite(root / "sample_groundtruth" / f"{vid}_gt.tif", (~mask).astype(np.uint8))
                for k, prediction in enumerate(degraded_candidates(~mask, v)):
                    tifffile.imwrite(root / "segmentations" / f"{vid}_pred_{k:03d}.tif",
                                     prediction.astype(np.uint8))
            config = CRFQAConfig.from_toml("configs/sct_placenta.toml")
            config.data.root = str(root)
            config.preprocess.slab_depth = 8   # 3 slabs per volume
            config.triage.roi_window_zyx = (8, 16, 16)
            out = Path(tmp) / "out"
            summary = run_cryoet_qa(None, out, config=config, workers=1, make_plots=False)
            self.assertEqual(summary["volumes_scored"], 2)
            self.assertEqual(len(summary["validation_volumes"]), 2)
            heatmap = read_volume(sorted((out / "error_maps").glob("*.mrc"))[0])
            self.assertEqual(heatmap.shape, (10, 24, 24))  # export_downsample = 2
            self.assertTrue(np.isfinite(heatmap).all())


if __name__ == "__main__":
    unittest.main()
