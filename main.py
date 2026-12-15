
"""
Main Entry Point
----------------

Runs the microscopy dataset exploration pipeline.

The implementation is located in src/data_loader.py.

Run:
    python main.py
"""

from src.data_loader import run_data_explorer


def main():

    print("\n" + "=" * 75)
    print("MICROSCOPY MACHINE LEARNING HACKATHON")
    print("=" * 75)

    # Run the original dataset explorer.
    run_data_explorer()

    print("\nDataset exploration completed.")


if __name__ == "__main__":

    main()
