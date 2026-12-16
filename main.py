
"""
Runs the microscopy dataset exploration pipeline.
"""

import argparse

from src.data_loader import run_data_explorer
from src.fibsem_loader import inspect_fibsem_sample
from src.split_data import create_dataset_split
from src.cryoet_qa import run_cryoet_qa


def main():

    parser = argparse.ArgumentParser(description="Microscopy hackathon pipeline")
    parser.add_argument(
        "--cryoet-qa",
        action="store_true",
        help="Run the CRF-QA CryoET ranking and spatial triage pipeline.",
    )
    parser.add_argument("--data-dir", default="data/CryoET_Synaptic_Vesicle")
    parser.add_argument("--output-dir", default="results/cryoet_crfqa")
    parser.add_argument("--config", default=None, help="TOML config (default configs/cryoet_vesicles.toml).")
    parser.add_argument("--limit", type=int, help="Limit CryoET QA to the first N tomograms.")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes.")
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation.")
    args = parser.parse_args()

    if args.cryoet_qa:
        run_cryoet_qa(
            args.data_dir, args.output_dir, args.limit, args.config, args.workers,
            not args.no_plots,
        )
        return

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
