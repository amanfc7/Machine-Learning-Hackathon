import numpy as np

from src import data_loader
from src.preprocessing import preprocess_sample


print("Building development indexes...")
data_loader.run_data_explorer()

samples = [
    ("cryoet", "CryoET008"),
    ("placenta", "WL011"),
]

for dataset, sample_id in samples:

    print("\n" + "=" * 60)
    print("TESTING:", dataset, sample_id)
    print("=" * 60)

    sample = data_loader.load_sample(dataset, sample_id)

    original_image = sample["image"]

    original_masks = {
        name: mask.copy()
        for name, mask in sample["predictions"].items()
    }

    result = preprocess_sample(
        image=original_image,
        predictions=sample["predictions"],
    )

    normalized = result["normalized_image"]

    print("Raw image shape:", original_image.shape)
    print("Normalized image shape:", normalized.shape)
    print("Normalized dtype:", normalized.dtype)
    print("Normalized minimum:", float(normalized.min()))
    print("Normalized maximum:", float(normalized.max()))

    print(
        "Normalization parameters:",
        result["normalization_parameters"],
    )

    # Confirm that normalization did not modify the raw image.
    assert np.array_equal(
        original_image,
        result["raw_image"],
    )

    # Confirm that predictions remain unchanged.
    for name, original_mask in original_masks.items():
        assert np.array_equal(
            original_mask,
            result["predictions"][name],
        )

    assert normalized.min() >= 0.0
    assert normalized.max() <= 1.0
    assert normalized.dtype == np.float32

    assert sample["ground_truth"] is None

    print("Raw image preserved: YES")
    print("Predictions preserved: YES")
    print("Ground truth accessed: NO")
    print("TEST PASSED")

    del result
    del sample
    del original_masks

print("\nALL PREPROCESSING TESTS PASSED")
