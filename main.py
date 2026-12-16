
"""
Runs the microscopy dataset exploration pipeline.
"""

import argparse

from src.data_loader import run_data_explorer
from src.fibsem_loader import inspect_fibsem_sample
from src.split_data import create_dataset_split
from src.crfqa.pipeline import run_crfqa


def main():

    parser = argparse.ArgumentParser(description="Microscopy hackathon pipeline")
    parser.add_argument(
        "--cryoet-qa",
        action="store_true",
        help="Run CRF-QA on CryoET (alias of --crfqa with the default config).",
    )
    parser.add_argument(
        "--crfqa",
        action="store_true",
        help="Run CRF-QA ranking and spatial triage for the dataset named in --config.",
    )
    parser.add_argument("--data-dir", default=None, help="Override the dataset root from the config.")
    parser.add_argument("--output-dir", default=None, help="Default results/<dataset>_crfqa.")
    parser.add_argument("--config", default=None,
                        help="TOML config: configs/cryoet_vesicles.toml (default), "
                             "configs/sct_placenta.toml or configs/fibsem_lamella.toml.")
    parser.add_argument("--limit", type=int, help="Limit to the first N volumes/images.")
    parser.add_argument("--fetch", action="store_true", help="Download missing files from Zenodo first.")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes.")
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation.")
    args = parser.parse_args()

    if args.cryoet_qa or args.crfqa:
        run_crfqa(
            args.data_dir, args.output_dir, args.limit, args.config, args.workers,
            not args.no_plots, fetch=args.fetch,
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
