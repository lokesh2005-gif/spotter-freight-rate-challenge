"""Single entry point to reproduce the entire Spotter Freight Rate pipeline from raw CSVs."""

from __future__ import annotations

import argparse

from src.data import verify_datasets
from src.eda import run_eda
from src.predict import run_predict
from src.train import run_phase5
from src.validation import run_phase4_baselines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Spotter Freight Rate pipeline from raw CSVs."
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip EDA plots/summary regeneration.",
    )
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Skip CV/tuning benchmarks and only refit final model and generate predictions.",
    )
    args = parser.parse_args()

    print("[1/5] Verifying raw datasets...")
    verify_datasets()

    if not args.predict_only:
        if not args.skip_eda:
            print("\n[2/5] Running quantitative EDA...")
            run_eda()
        else:
            print("\n[2/5] Skipping EDA (--skip-eda).")

        print("\n[3/5] Running Phase 4 validation & baselines...")
        run_phase4_baselines()

        print("\n[4/5] Running Phase 5 ablations, tuning, and holdout selection...")
        run_phase5()
    else:
        print("\n[2-4/5] Skipping EDA/CV/tuning (--predict-only).")

    print("\n[5/5] Refitting final model on full train_test.csv and generating predictions...")
    run_predict()
    print("\nPipeline complete. Run score.py to validate outputs and generate the December chart.")


if __name__ == "__main__":
    main()
