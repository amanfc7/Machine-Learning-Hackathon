
"""
Structural validation for ground-truth-independent microscopy preprocessing.

This module inspects original images and predicted masks only.
It never modifies arrays and never accepts ground-truth masks.
"""

import numpy as np


def inspect_array(array, name, expected_shape=None):
    """
    Check basic array structure without performing expensive
    full-volume statistical calculations.

    Finite-value checks and dataset-specific label checks are
    performed by full_preprocessing.py in chunks.
    """

    issues = []

    if array is None:
        return {
            "name": name,
            "status": "FAILED",
            "shape": None,
            "dtype": None,
            "issues": ["Array is missing"],
        }

    array = np.asarray(array)

    if array.size == 0:
        issues.append("Array is empty")

    if array.ndim < 2:
        issues.append(f"Unexpected dimensions: {array.ndim}")

    if not np.issubdtype(array.dtype, np.number):
        issues.append(f"Data type is not numeric: {array.dtype}")

    if expected_shape is not None:
        if tuple(array.shape) != tuple(expected_shape):
            issues.append(
                f"Shape mismatch: expected={tuple(expected_shape)}, "
                f"actual={tuple(array.shape)}"
            )

    return {
        "name": name,
        "status": "FAILED" if issues else "PASSED",
        "shape": tuple(array.shape),
        "dtype": str(array.dtype),
        "issues": issues,
    }


def check_finite(array, chunk_size=5_000_000):
    """Check for NaN and infinity without creating a large temporary array."""

    array = np.asarray(array)
    flat = array.reshape(-1)

    for start in range(0, flat.size, chunk_size):
        chunk = flat[start:start + chunk_size]

        if not np.isfinite(chunk).all():
            return False

    return True


def validate_sample(image, predictions):
    """
    Lightweight structural validation for a sample.

    Use this only when predictions are already available in memory.
    For large datasets, validate predictions individually instead.
    """

    image_report = inspect_array(image, "original_image")

    report = {
        "image": image_report,
        "predictions": {},
        "issues": list(image_report["issues"]),
    }

    image_shape = (
        tuple(np.asarray(image).shape)
        if image is not None
        else None
    )

    if isinstance(predictions, dict):
        prediction_items = predictions.items()
    else:
        prediction_items = [
            (f"prediction_{i + 1}", prediction)
            for i, prediction in enumerate(predictions)
        ]

    for name, prediction in prediction_items:
        result = inspect_array(
            prediction,
            str(name),
            expected_shape=image_shape,
        )

        report["predictions"][str(name)] = result

        for issue in result["issues"]:
            report["issues"].append(f"{name}: {issue}")

    report["status"] = (
        "FAILED" if report["issues"] else "PASSED"
    )

    return report


def print_report(report):
    """Print a readable structural validation report."""

    print("\nDATA VALIDATION REPORT")
    print("=" * 55)

    image = report["image"]

    print("\nOriginal image:")
    print("Shape:", image.get("shape"))
    print("Data type:", image.get("dtype"))
    print("Status:", image["status"])

    for issue in image["issues"]:
        print("ISSUE:", issue)

    print("\nPredictions:")

    for name, result in report["predictions"].items():
        print(f"\n{name}")
        print("Shape:", result.get("shape"))
        print("Data type:", result.get("dtype"))
        print("Status:", result["status"])

        for issue in result["issues"]:
            print("ISSUE:", issue)

    print("\nOverall status:", report["status"])
    print("=" * 55)
