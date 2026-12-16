"""
Data cleaning and validation for microscopy segmentation datasets.

Original images and predictions are never modified.
Ground-truth masks are excluded.
"""

import numpy as np


def check_finite(array, chunk_size=5_000_000):
    """Check for NaN and infinite values in manageable chunks."""

    flat = np.asarray(array).reshape(-1)

    for start in range(0, flat.size, chunk_size):
        chunk = flat[start:start + chunk_size]

        if not np.isfinite(chunk).all():
            return False

    return True


def inspect_array(array, name, is_mask=False):
    """Inspect one image or predicted segmentation."""

    issues = []

    if array is None:
        return {
            "name": name,
            "status": "FAILED",
            "issues": ["Array is missing"],
        }

    array = np.asarray(array)

    if array.size == 0:
        issues.append("Array is empty")

    if array.ndim < 2:
        issues.append(f"Unexpected dimensions: {array.ndim}")

    if not np.issubdtype(array.dtype, np.number):
        issues.append(f"Unexpected data type: {array.dtype}")

    minimum = None
    maximum = None

    if array.size > 0 and np.issubdtype(array.dtype, np.number):

        if not check_finite(array):
            issues.append("Contains NaN or infinite values")
        else:
            minimum = float(array.min())
            maximum = float(array.max())

            if minimum == maximum:
                issues.append("Constant array")

    details = {
        "name": name,
        "status": "WARNING" if issues else "OK",
        "shape": tuple(array.shape),
        "dtype": str(array.dtype),
        "minimum": minimum,
        "maximum": maximum,
        "issues": issues,
    }

    if is_mask and array.size > 0:
        details["foreground_fraction"] = float(
            np.count_nonzero(array) / array.size
        )

        if array.size <= 2_000_000:
            details["unique_values"] = np.unique(array).tolist()
        else:
            details["unique_values"] = "Not calculated: large array"

    return details


def validate_sample(image, predictions):
    """
    Validate original image and predicted masks.

    Ground truth is deliberately not accepted.
    """

    report = {
        "image": inspect_array(image, "original_image"),
        "predictions": {},
        "issues": [],
    }

    image_shape = np.asarray(image).shape if image is not None else None

    if report["image"]["status"] != "OK":
        report["issues"].extend(report["image"]["issues"])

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
            is_mask=True,
        )

        if result["status"] != "OK":
            report["issues"].extend(
                [f"{name}: {issue}" for issue in result["issues"]]
            )

        if (
            image_shape is not None
            and result.get("shape") is not None
            and result["shape"] != image_shape
        ):
            result["status"] = "FAILED"
            result["issues"].append(
                f"Shape mismatch: image={image_shape}, "
                f"prediction={result['shape']}"
            )

            report["issues"].append(
                f"{name}: image/prediction shape mismatch"
            )

        report["predictions"][str(name)] = result

    report["status"] = (
        "WARNING" if report["issues"] else "OK"
    )

    return report


def print_report(report):
    """Print a readable validation report."""

    print("\nDATA CLEANING REPORT")
    print("=" * 55)

    image = report["image"]

    print("\nOriginal image:")
    print("Shape:", image.get("shape"))
    print("Data type:", image.get("dtype"))
    print("Status:", image["status"])

    for issue in image["issues"]:
        print("WARNING:", issue)

    print("\nPredictions:")

    for name, result in report["predictions"].items():
        print(f"\n{name}")
        print("Shape:", result.get("shape"))
        print("Data type:", result.get("dtype"))
        print("Status:", result["status"])

        if "foreground_fraction" in result:
            print(
                "Foreground fraction:",
                round(result["foreground_fraction"], 5)
            )

        for issue in result["issues"]:
            print("WARNING:", issue)

    print("\nOverall status:", report["status"])
    print("=" * 55)
