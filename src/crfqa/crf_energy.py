"""Diagnostic CRF Gibbs energy for ranking candidate segmentations.

E_w(y_k | x) = w1 phi_cons + w2 phi_app + w3 phi_edge + w4 phi_phys

The partition function Z(x) depends only on the image, so energies of candidates
for the *same* tomogram are directly comparable: lower energy == better mask.
All potentials are vectorised NumPy/SciPy (no compiled extensions needed).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .config import EnergyConfig, PreprocessConfig

TERM_NAMES = ("consensus", "appearance", "edge", "physics")
IMAGE_TERMS = ("appearance", "edge", "physics")


def face_views(ndim: int, axis: int) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    """Index tuples selecting the two voxels of every face along ``axis``."""
    low = [slice(None)] * ndim
    high = [slice(None)] * ndim
    low[axis], high[axis] = slice(None, -1), slice(1, None)
    return tuple(low), tuple(high)


# --------------------------------------------------------------------------- #
# Image contrast model (shared by phi_edge, edge residual maps and mean field)
# --------------------------------------------------------------------------- #
@dataclass
class ContrastModel:
    """Smoothed image, gradient magnitude and per-face contrast affinities."""

    smoothed: np.ndarray
    gradient: np.ndarray
    sigma: float
    face_affinity: tuple[np.ndarray, ...]  # one array per axis, shape = face grid
    axis_weights: tuple[float, ...]

    @classmethod
    def build(
        cls,
        image: np.ndarray,
        preprocess: PreprocessConfig,
        energy: EnergyConfig,
    ) -> "ContrastModel":
        sigma_zyx = tuple(preprocess.smoothing_sigma_zyx)[-image.ndim:]
        smoothed = ndimage.gaussian_filter(image, sigma_zyx).astype(np.float32)
        gradient = ndimage.gaussian_gradient_magnitude(image, sigma_zyx).astype(np.float32)
        # Robust gradient scale: the median gradient magnitude of a low-dose cryoET
        # tomogram is dominated by noise, so it is a MAD-like noise estimate.
        sample = gradient[tuple(slice(None, None, s) for s in (2, 4, 4)[-image.ndim:])]
        sigma = energy.edge_sigma_scale * max(float(np.median(sample)), 1e-3)
        affinities = []
        for axis in range(image.ndim):
            low, high = face_views(image.ndim, axis)
            face_gradient = np.maximum(gradient[low], gradient[high])
            face_gradient /= sigma
            np.square(face_gradient, out=face_gradient)
            face_gradient *= -0.5
            np.exp(face_gradient, out=face_gradient)
            affinities.append(face_gradient)
        weights = tuple(energy.axis_weights_zyx)[-image.ndim:]
        return cls(smoothed, gradient, sigma, tuple(affinities), weights)

    def boundary_statistics(self, mask: np.ndarray) -> tuple[float, float]:
        """Return (sum, count) of axis-weighted Potts affinities on label changes."""
        total = count = 0.0
        for axis, weight in enumerate(self.axis_weights):
            low, high = face_views(mask.ndim, axis)
            cut = mask[low] != mask[high]
            total += weight * float(np.sum(self.face_affinity[axis], where=cut, dtype=np.float64))
            count += weight * float(np.count_nonzero(cut))
        return total, count

    def mean_boundary_affinity(self, mask: np.ndarray) -> float:
        total, count = self.boundary_statistics(mask)
        return total / count if count else 1.0


# --------------------------------------------------------------------------- #
# Leave-one-out consensus unary
# --------------------------------------------------------------------------- #
def prediction_reliability(predictions: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Iteratively outlier-down-weighted model weights (sum to 1)."""
    count = predictions.shape[0]
    sizes = predictions.reshape(count, -1).sum(axis=1, dtype=np.int64)
    agreement = np.zeros(count, dtype=np.float64)
    for left in range(count):
        for right in range(left + 1, count):
            denominator = sizes[left] + sizes[right]
            dice = (
                2.0 * np.count_nonzero(predictions[left] & predictions[right]) / denominator
                if denominator else 1.0
            )
            agreement[left] += dice
            agreement[right] += dice
    agreement /= max(count - 1, 1)
    temperature = max(float(np.std(agreement)), 0.05)
    weights = np.exp((agreement - agreement.max()) / temperature)
    weights /= weights.sum()
    for _ in range(iterations):
        consensus = weighted_consensus(predictions, weights)
        disagreement = np.asarray(
            [np.mean(np.abs(prediction - consensus)) for prediction in predictions]
        )
        temperature = max(float(np.std(disagreement)), 0.01)
        weights = np.exp(-(disagreement - disagreement.min()) / temperature)
        weights /= weights.sum()
    return weights


def weighted_consensus(
    predictions: np.ndarray, weights: np.ndarray, exclude: int | None = None
) -> np.ndarray:
    """Soft consensus P_{-k} (exclude=k) or of all models (exclude=None)."""
    consensus = np.zeros(predictions.shape[1:], dtype=np.float32)
    total = 0.0
    for index, weight in enumerate(weights):
        if index == exclude or weight <= 0:
            continue
        consensus += predictions[index] * np.float32(weight)
        total += weight
    if total <= 1e-12:
        raise ValueError("Consensus has no remaining prediction weight.")
    consensus /= np.float32(total)
    return consensus


def phi_consensus(mask: np.ndarray, consensus: np.ndarray) -> float:
    """Cross-entropy H(y_k, P_{-k}) normalised per expected foreground voxel."""
    flat_mask, flat_consensus = mask.ravel(), consensus.ravel()
    total = 0.0
    for start in range(0, flat_mask.size, 4_000_000):
        labels = flat_mask[start:start + 4_000_000]
        probability = np.clip(flat_consensus[start:start + 4_000_000], 1e-5, 1.0 - 1e-5)
        total -= float(np.where(labels, np.log(probability), np.log1p(-probability)).sum())
    return total / max(float(consensus.sum(dtype=np.float64)), 1.0)


# --------------------------------------------------------------------------- #
# Unsupervised appearance unary (class-conditional GMMs on consensus cores)
# --------------------------------------------------------------------------- #
Mixture = tuple[np.ndarray, np.ndarray, np.ndarray]  # weights, means, variances


def fit_gaussian_mixture(values: np.ndarray, components: int = 2, iterations: int = 15) -> Mixture:
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size > 200_000:
        values = values[:: int(np.ceil(values.size / 200_000))]
    if values.size < 32:
        values = np.asarray([-1.0, 1.0])
    components = int(min(components, max(1, values.size // 32)))
    means = np.quantile(values, np.linspace(0.25, 0.75, components))
    variances = np.full(components, max(float(np.var(values)), 0.05**2))
    weights = np.full(components, 1.0 / components)
    for _ in range(iterations):
        log_prob = (
            np.log(weights + 1e-12)[None]
            - 0.5 * np.log(2.0 * np.pi * variances)[None]
            - 0.5 * (values[:, None] - means[None]) ** 2 / variances[None]
        )
        responsibilities = np.exp(log_prob - np.logaddexp.reduce(log_prob, axis=1)[:, None])
        mass = responsibilities.sum(axis=0) + 1e-12
        weights = mass / mass.sum()
        means = (responsibilities * values[:, None]).sum(axis=0) / mass
        variances = np.maximum(
            (responsibilities * (values[:, None] - means[None]) ** 2).sum(axis=0) / mass,
            0.05**2,
        )
    return weights, means, variances


def mixture_nll(values: np.ndarray, mixture: Mixture) -> np.ndarray:
    weights, means, variances = mixture
    values = np.asarray(values, dtype=np.float32)
    log_prob = np.stack([
        np.float32(np.log(weights[i] + 1e-12) - 0.5 * np.log(2.0 * np.pi * variances[i]))
        - np.float32(0.5 / variances[i]) * (values - np.float32(means[i])) ** 2
        for i in range(len(weights))
    ])
    return -np.logaddexp.reduce(log_prob, axis=0)


def fit_core_mixtures(
    smoothed: np.ndarray, consensus: np.ndarray, core: float = 0.8, components: int = 2
) -> tuple[Mixture, Mixture]:
    """Fit background/foreground GMMs on voxels where >core of models agree."""
    stride = max(1, int(np.ceil((smoothed.size / 2_000_000) ** (1.0 / smoothed.ndim))))
    view = tuple(slice(None, None, stride) for _ in range(smoothed.ndim))
    image, prior = smoothed[view], consensus[view]
    background = image[prior <= 1.0 - core]
    foreground = smoothed[consensus >= core]  # foreground is sparse: use all voxels
    if background.size < 32:
        background = image[prior < 0.5]
    if foreground.size < 32:
        foreground = smoothed[consensus >= 0.5]
    return (
        fit_gaussian_mixture(background, components),
        fit_gaussian_mixture(foreground, components),
    )


def appearance_logit(smoothed: np.ndarray, mixtures: tuple[Mixture, Mixture]) -> np.ndarray:
    """Per-voxel log-likelihood ratio log p(x|fg) - log p(x|bg)."""
    flat = smoothed.ravel()
    logit = np.empty(flat.shape, dtype=np.float32)
    for start in range(0, flat.size, 2_000_000):
        values = flat[start:start + 2_000_000]
        logit[start:start + 2_000_000] = mixture_nll(values, mixtures[0]) - mixture_nll(
            values, mixtures[1]
        )
    return logit.reshape(smoothed.shape)


def phi_appearance(mask: np.ndarray, logit: np.ndarray, normalizer: float) -> float:
    """Sum_i NLL(x_i | y_i) up to a candidate-independent constant.

    sum_i [y_i NLL_fg + (1-y_i) NLL_bg] = const + sum_{i in fg} (NLL_fg - NLL_bg),
    i.e. minus the log-likelihood ratio summed over the candidate's foreground.
    """
    return -float(np.sum(logit, where=mask, dtype=np.float64)) / max(normalizer, 1.0)


# --------------------------------------------------------------------------- #
# Contrast-sensitive pairwise Potts (local-optimality form)
# --------------------------------------------------------------------------- #
def in_plane_structure(ndim: int) -> np.ndarray:
    """4-connected in-plane structuring element (no z moves: missing wedge)."""
    if ndim == 2:
        return ndimage.generate_binary_structure(2, 1)
    structure = np.zeros((3, 3, 3), dtype=bool)
    structure[1] = ndimage.generate_binary_structure(2, 1)
    return structure


def move_structure(ndim: int, mode: str = "in_plane") -> np.ndarray:
    """Structuring element for boundary moves: in-plane (missing wedge) or full 3D."""
    if mode == "3d":
        return ndimage.generate_binary_structure(ndim, 1)
    return in_plane_structure(ndim)


def phi_edge(mask: np.ndarray, contrast: ContrastModel, structure: np.ndarray | None = None) -> dict[str, float]:
    """Contrast-sensitive Potts energy and its boundary local-optimality gap.

    The per-face Potts penalty exp(-|grad I|^2 / 2 sigma^2) is low where the label
    transition follows a genuine image edge. A correct segmentation should be a
    local minimum of the mean penalty under one-voxel in-plane boundary moves, so
    phi_edge = E(y) - min(E(erode y), E(dilate y)) (negative = local minimum).
    """
    structure = in_plane_structure(mask.ndim) if structure is None else structure
    potts_sum, faces = contrast.boundary_statistics(mask)
    current = potts_sum / faces if faces else 1.0
    eroded = contrast.mean_boundary_affinity(ndimage.binary_erosion(mask, structure))
    dilated = contrast.mean_boundary_affinity(ndimage.binary_dilation(mask, structure))
    return {
        "edge": current - min(eroded, dilated),
        "potts_sum": potts_sum / mask.size,
        "potts_mean": current,
        "potts_eroded": eroded,
        "potts_dilated": dilated,
    }


# --------------------------------------------------------------------------- #
# CryoET physics / higher-order clique potential
# --------------------------------------------------------------------------- #
def component_morphology(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (voxel counts, sphericity) of 6-connected components."""
    labels, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(mask.ndim, 1))
    if count == 0:
        return np.zeros(0), np.zeros(0)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:].astype(np.float64)
    surface = np.zeros(count + 1, dtype=np.float64)
    for axis in range(mask.ndim):
        low, high = face_views(mask.ndim, axis)
        left, right = labels[low], labels[high]
        changed = left != right
        surface += np.bincount(left[changed & (left > 0)], minlength=count + 1)
        surface += np.bincount(right[changed & (right > 0)], minlength=count + 1)
        for face in (0, -1):
            index = [slice(None)] * mask.ndim
            index[axis] = face
            border = labels[tuple(index)]
            surface += np.bincount(border[border > 0], minlength=count + 1)
    sphericity = np.pi ** (1 / 3) * (6.0 * sizes) ** (2 / 3) / np.maximum(surface[1:], 1.0)
    return sizes, np.minimum(sphericity, 1.0)


def phi_tissue(mask: np.ndarray, config: EnergyConfig) -> dict[str, float]:
    """Placenta sCT topology prior: penalise 'Swiss-cheese' fragmentation.

    beta_0-type term: small foreground islands; beta_2-type term: small enclosed
    background holes (cavities). Counts are per megavoxel and log-compressed so
    that both sub-terms live on a comparable scale.
    """
    structure = ndimage.generate_binary_structure(mask.ndim, 1)
    megavoxels = mask.size / 1e6
    small = config.small_component_voxels
    labels, count = ndimage.label(mask, structure=structure)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:] if count else np.zeros(0, int)
    del labels
    holes, hole_count = ndimage.label(~mask, structure=structure)
    hole_sizes = np.bincount(holes.ravel(), minlength=hole_count + 1)[1:] if hole_count else np.zeros(0, int)
    # Holes touching the volume border are open pores, not enclosed cavities.
    border = np.unique(np.concatenate([
        holes[tuple(slice(None) if a != axis else face for a in range(mask.ndim))].ravel()
        for axis in range(mask.ndim) for face in (0, -1)
    ]))
    del holes
    enclosed = np.ones(hole_count, dtype=bool)
    enclosed[border[border > 0] - 1] = False
    islands = int((sizes < small).sum())
    cavities = int(((hole_sizes < small) & enclosed).sum())
    fragment_mass = float(sizes[sizes < small].sum() / max(sizes.sum(), 1))
    return {
        "physics": float(np.log1p(islands / megavoxels) + np.log1p(cavities / megavoxels)) + fragment_mass,
        "small_islands_per_megavoxel": islands / megavoxels,
        "small_cavities_per_megavoxel": cavities / megavoxels,
        "fragment_fraction": fragment_mass,
        "components": int(count),
        "enclosed_cavities": int(enclosed.sum()),
    }


def phi_lamella(labels: np.ndarray, classes: list[int], config: EnergyConfig) -> dict[str, float]:
    """FIB-SEM layout prior on the full label map (2D image stored as depth 1).

    * fragmentation: each structure (trench, lamella, band, ...) should be one
      region -> mass outside the largest component of each class;
    * speckle: small components of any class per megapixel (log-compressed);
    * vertical layout: for every configured (upper, lower) pair the upper class's
      centroid must lie above the lower class's centroid.
    """
    structure = ndimage.generate_binary_structure(labels.ndim, 1)
    outside_largest, small_count = [], 0
    centroids = {}
    for value in classes:
        mask = labels == value
        if not mask.any():
            outside_largest.append(1.0)
            continue
        components, count = ndimage.label(mask, structure=structure)
        sizes = np.bincount(components.ravel(), minlength=count + 1)[1:]
        outside_largest.append(float(1.0 - sizes.max() / sizes.sum()))
        small_count += int((sizes < config.small_component_voxels).sum())
        centroids[value] = float(np.nonzero(mask)[-2].mean())  # mean row (y)
    height = labels.shape[-2]
    violations = [
        max(0.0, (centroids[upper] - centroids[lower]) / height)
        for upper, lower in config.layout_above if upper in centroids and lower in centroids
    ]
    fragmentation = float(np.mean(outside_largest)) if outside_largest else 1.0
    speckle = float(np.log1p(small_count / (labels.size / 1e6)))
    layout = float(np.sum(violations)) if violations else 0.0
    return {
        "physics": fragmentation + speckle + 10.0 * layout,
        "fragmentation": fragmentation,
        "small_components_per_megapixel": small_count / (labels.size / 1e6),
        "layout_violation": layout,
    }


def phi_physics(mask: np.ndarray, config: EnergyConfig) -> dict[str, float]:
    """Dispatch to the dataset's binary physics prior (vesicles or tissue)."""
    if config.physics == "tissue":
        return phi_tissue(mask, config)
    return phi_vesicles(mask, config)


def phi_vesicles(mask: np.ndarray, config: EnergyConfig) -> dict[str, float]:
    """Penalise noise fragments, merged blobs and non-spherical vesicles."""
    sizes, sphericity = component_morphology(mask)
    if sizes.size == 0:
        return {"physics": 3.0, "fragment_fraction": 1.0, "merged_fraction": 1.0,
                "sphericity_deficit": 1.0, "components": 0, "mean_sphericity": 0.0}
    total = sizes.sum()
    fragments = float(sizes[sizes < config.fragment_max_voxels].sum() / total)
    merged = float(sizes[sizes > config.merged_min_voxels].sum() / total)
    vesicles = sizes >= config.sphericity_min_voxels
    if vesicles.any():
        deficit = np.maximum(0.0, config.sphericity_floor - sphericity[vesicles])
        sphericity_deficit = float((deficit * sizes[vesicles]).sum() / sizes[vesicles].sum())
        mean_sphericity = float((sphericity[vesicles] * sizes[vesicles]).sum() / sizes[vesicles].sum())
    else:
        sphericity_deficit, mean_sphericity = 1.0, 0.0
    return {
        "physics": fragments + merged + sphericity_deficit,
        "fragment_fraction": fragments,
        "merged_fraction": merged,
        "sphericity_deficit": sphericity_deficit,
        "components": int(sizes.size),
        "mean_sphericity": mean_sphericity,
    }


# --------------------------------------------------------------------------- #
# Scoring all candidates of one tomogram
# --------------------------------------------------------------------------- #
@dataclass
class EnergyResult:
    features: np.ndarray            # (K, 4) phi_cons, phi_app, phi_edge, phi_phys
    diagnostics: list[dict]         # per-candidate sub-terms
    model_weights: np.ndarray       # outlier-down-weighted consensus weights
    gradient_sigma: float


def score_predictions(
    image: np.ndarray,
    predictions: np.ndarray,
    energy: EnergyConfig | None = None,
    preprocess: PreprocessConfig | None = None,
    contrast: ContrastModel | None = None,
    with_physics: bool = True,
) -> EnergyResult:
    """Compute the four CRF potentials for every candidate of one (normalised) image."""
    energy = energy or EnergyConfig()
    preprocess = preprocess or PreprocessConfig()
    predictions = np.asarray(predictions, dtype=bool)
    if predictions.ndim != image.ndim + 1 or predictions.shape[1:] != image.shape:
        raise ValueError("Predictions must have shape (K, *image.shape).")
    if predictions.shape[0] < 2:
        raise ValueError("At least two predictions are required for leave-one-out consensus.")
    contrast = contrast or ContrastModel.build(image, preprocess, energy)
    structure = move_structure(image.ndim, energy.boundary_moves)
    model_weights = prediction_reliability(predictions)
    features = np.empty((predictions.shape[0], 4), dtype=np.float64)
    diagnostics = []
    for index, mask in enumerate(predictions):
        consensus = weighted_consensus(predictions, model_weights, exclude=index)
        mixtures = fit_core_mixtures(
            contrast.smoothed, consensus, energy.core_agreement, energy.gmm_components
        )
        logit = appearance_logit(contrast.smoothed, mixtures)
        normalizer = float(consensus.sum(dtype=np.float64))
        edge = phi_edge(mask, contrast, structure)
        physics = phi_physics(mask, energy) if with_physics else {"physics": 0.0}
        features[index] = (
            phi_consensus(mask, consensus),
            phi_appearance(mask, logit, normalizer),
            edge["edge"],
            physics["physics"],
        )
        diagnostics.append({
            **{key: value for key, value in edge.items() if key != "edge"},
            **{key: value for key, value in physics.items() if key != "physics"},
            "foreground_fraction": float(mask.mean()),
            "consensus_reliability_weight": float(model_weights[index]),
        })
        del consensus, logit
    return EnergyResult(features, diagnostics, model_weights, contrast.sigma)


def infer_classes(labels: np.ndarray) -> list[int]:
    """Foreground label values present in any candidate (method-side, no GT)."""
    return [int(v) for v in np.unique(labels) if v != 0]


def score_labels(
    image: np.ndarray,
    labels: np.ndarray,
    energy: EnergyConfig | None = None,
    preprocess: PreprocessConfig | None = None,
    classes: list[int] | None = None,
) -> EnergyResult:
    """Multi-class CRF potentials: binary one-vs-rest energies macro-averaged over classes.

    For binary data (classes = [1]) this is exactly ``score_predictions``. For the
    FIB-SEM layout prior, phi_phys is evaluated once on the full label map.
    """
    energy = energy or EnergyConfig()
    preprocess = preprocess or PreprocessConfig()
    classes = list(classes) if classes else infer_classes(labels)
    contrast = ContrastModel.build(image, preprocess, energy)
    label_level_physics = energy.physics == "lamella"
    per_class = [
        score_predictions(image, labels == value, energy, preprocess, contrast,
                          with_physics=not label_level_physics)
        for value in classes
    ]
    features = np.mean([result.features for result in per_class], axis=0)
    diagnostics = []
    for index in range(labels.shape[0]):
        merged = {}
        for key in per_class[0].diagnostics[index]:
            merged[key] = float(np.mean([r.diagnostics[index][key] for r in per_class]))
        if label_level_physics:
            physics = phi_lamella(labels[index], classes, energy)
            features[index, 3] = physics.pop("physics")
            merged.update(physics)
        diagnostics.append(merged)
    weights = np.mean([result.model_weights for result in per_class], axis=0)
    return EnergyResult(features, diagnostics, weights, contrast.sigma)
