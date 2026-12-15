
"""
Runs the microscopy dataset exploration pipeline.
"""

from src.data_loader import run_data_explorer
from src.fibsem_loader import inspect_fibsem_sample
from src.split_data import create_dataset_split


def main():

    print("\n" + "=" * 75)
    print("MICROSCOPY MACHINE LEARNING HACKATHON")
    print("=" * 75)

    # Run the original dataset explorer.
    run_data_explorer()

    # Load one FIB-SEM image and its segmentation masks.
    inspect_fibsem_sample("img_0001")

    # Create the training and validation dataset split.
    create_dataset_split()

    print("\nDataset exploration completed.")


if __name__ == "__main__":

    main()
