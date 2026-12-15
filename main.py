
"""
Main Entry Point
----------------

Runs the microscopy dataset exploration pipeline.

The implementation is located in src/data_loader.py.

Run:
    python main.py
"""

from src.data_loader import run_data_explorer
from src.fibsem_loader import inspect_fibsem_sample


def main():

    print("\n" + "=" * 75)
    print("MICROSCOPY MACHINE LEARNING HACKATHON")
    print("=" * 75)

    # Run the original dataset explorer.
    run_data_explorer()

    # Load one FIB-SEM image and its segmentation masks.
    inspect_fibsem_sample("img_0001")

    print("\nDataset exploration completed.")


if __name__ == "__main__":

    main()
