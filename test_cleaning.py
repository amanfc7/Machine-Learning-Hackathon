from src import data_loader
from src.data_cleaning import validate_sample, print_report

print("Building development dataset indexes...")
data_loader.run_data_explorer()

tests = [
    ("cryoet", "CryoET008"),
    ("placenta", "WL011"),
]

for dataset, sample_id in tests:
    print("\n\nTESTING:", dataset, sample_id)

    sample = data_loader.load_sample(dataset, sample_id)

    # Deliberately pass only the original image and predictions.
    report = validate_sample(
        image=sample["image"],
        predictions=sample["predictions"],
    )

    print_report(report)

    assert sample["ground_truth"] is None, (
        "Ground truth was unexpectedly loaded!"
    )

    del sample

print("\nALL GROUND-TRUTH-FREE CLEANING TESTS COMPLETED")
