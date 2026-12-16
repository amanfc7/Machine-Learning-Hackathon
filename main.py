
"""
Runs the microscopy dataset exploration and loading pipeline.
"""

import gc

from src.data_loader import run_data_explorer, load_sample
from src.split_data import create_dataset_split


def test_sample_loading(dataset, sample_id):
    """
    Loads and checks one sample using the central data loader.
    Only one sample is loaded at a time.
    """

    print("\n" + "-" * 75)
    print(f"TESTING SAMPLE: {dataset} - {sample_id}")
    print("-" * 75)

    sample = load_sample(dataset, sample_id)

    print(f"Dataset: {sample['dataset']}")
    print(f"Sample ID: {sample['sample_id']}")
    print(f"Original image shape: {sample['image'].shape}")
    print(f"Original image data type: {sample['image'].dtype}")

    print(f"Number of predictions: {len(sample['predictions'])}")

    if sample["ground_truth"] is not None:
        print(f"Ground truth shape: {sample['ground_truth'].shape}")
        print("Ground truth available: Yes")
    else:
        print("Ground truth available: No")

    # Release this sample before loading another one.
    del sample
    gc.collect()


def main():

    print("\n" + "=" * 75)
    print("MICROSCOPY MACHINE LEARNING HACKATHON")
    print("=" * 75)

    # STEP 1: Explore all three datasets and build their indexes.
    print("\nSTEP 1: DATASET EXPLORATION")
    run_data_explorer()

    # STEP 2: Test the central loader on one sample from each dataset.
    print("\nSTEP 2: TESTING THE CENTRAL DATA LOADER")

    test_sample_loading("cryoet", "CryoET008")
    test_sample_loading("placenta", "WL011")
    test_sample_loading("fibsem", "img_0001")

    # STEP 3: Create training and validation splits.
    print("\nSTEP 3: CREATING DATASET SPLITS")
    create_dataset_split()

    print("\n" + "=" * 75)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 75)


if __name__ == "__main__":
    main()
