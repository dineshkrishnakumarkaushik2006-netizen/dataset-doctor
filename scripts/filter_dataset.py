
import argparse
import json
from pathlib import Path

from dataset_doctor.scoring.filter_pipeline import (
    run_filtering_pipeline,
)


def main():
    parser = argparse.ArgumentParser(
        description="Filter robot episodes using quality scores"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/raw/pusht"),
    )

    parser.add_argument(
        "--quality-report",
        type=Path,
        default=Path("reports/day18_quality_report.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/filtered/pusht"),
    )

    parser.add_argument(
        "--minimum-score",
        type=float,
        default=75.0,
    )

    args = parser.parse_args()

    report = run_filtering_pipeline(
        dataset_path=args.dataset,
        quality_report_path=args.quality_report,
        output_root=args.output,
        minimum_quality_score=args.minimum_score,
    )

    print("\nDATASET FILTERING COMPLETE")
    print("=" * 45)

    print(json.dumps(
        report["summary"],
        indent=2,
    ))

    print("\nFiltering report:")
    print(args.output / "filtering_report.json")


if __name__ == "__main__":
    main()
