"""
Ground-truth-independent preprocessing for microscopy images.

Only original images and predicted masks are accepted.
Original predictions are never modified.
"""

import numpy as np


def estimate_normalization_parameters(
    image,
    lower_percentile=1,
    upper_percentile=99,
    sample_limit=1_000_000,
):
    """
    Estimate robust intensity limits from an original image.

    Uses deterministic sampling to avoid unnecessary memory use.
    """

    image = np.asarray(image)

    if image.size == 0:
        raise ValueError("Cannot normalize an empty image.")

    if not np.isfinite(image).all():
        raise ValueError("Image contains NaN or infinite values.")

    if not 0 <= lower_percentile < upper_percentile <= 100:
        raise ValueError("Invalid percentile settings.")

    flat = image.reshape(-1)

    stride = max(1, flat.size // sample_limit)
    sample = flat[::stride].astype(np.float32, copy=False)

    lower = float(np.percentile(sample, lower_percentile))
    upper = float(np.percentile(sample, upper_percentile))

    if upper <= lower:
        raise ValueError(
            "Image has insufficient intensity variation."
        )

    return {
        "lower": lower,
        "upper": upper,
        "lower_percentile": lower_percentile,
        "upper_percentile": upper_percentile,
    }


def normalize_image(image, parameters, chunk_size=10_000_000):
    """
    Create a normalized float32 image in manageable chunks.

    The original image is not modified.
    """

    image = np.asarray(image)

    lower = parameters["lower"]
    upper = parameters["upper"]

    normalized = np.empty(image.shape, dtype=np.float32)

    source = image.reshape(-1)
    destination = normalized.reshape(-1)

    for start in range(0, source.size, chunk_size):
        end = min(start + chunk_size, source.size)

        chunk = source[start:end]

        destination[start:end] = np.clip(
            (chunk - lower) / (upper - lower),
            0.0,
            1.0,
        )

    return normalized


def preprocess_sample(image, predictions):
    """
    Preprocess one sample using only its original image
    and predicted segmentations.

    No ground-truth input is accepted.
    """

    parameters = estimate_normalization_parameters(image)

    normalized_image = normalize_image(image, parameters)

    # Preserve prediction arrays without modifying their contents.
    processed_predictions = {
        name: np.asarray(mask)
        for name, mask in predictions.items()
    }

    return {
        "raw_image": image,
        "normalized_image": normalized_image,
        "predictions": processed_predictions,
        "normalization_parameters": parameters,
    }
