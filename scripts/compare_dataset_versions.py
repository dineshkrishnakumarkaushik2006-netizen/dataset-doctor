import argparse
import json
from pathlib import Path

from dataset_doctor.release.comparison import compare_dataset_versions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two Dataset Doctor dataset versions."
    )

    parser.add_argument(
        "--old-manifest",
        required=True,
        help="Path to the older release manifest.",
    )
    parser.add_argument(
        "--new-manifest",
        required=True,
        help="Path to the newer release manifest.",
    )
    parser.add_argument(
        "--old-quality-report",
        default=None,
        help="Optional older episode quality report.",
    )
    parser.add_argument(
        "--new-quality-report",
        default=None,
        help="Optional newer episode quality report.",
    )
    parser.add_argument(
        "--old-filtering-report",
        default=None,
        help="Optional older filtering report.",
    )
    parser.add_argument(
        "--new-filtering-report",
        default=None,
        help="Optional newer filtering report.",
    )
    parser.add_argument(
        "--output",
        default="reports/day21_version_comparison.json",
        help="Output JSON report path.",
    )

    args = parser.parse_args()

    result = compare_dataset_versions(
        old_manifest_path=args.old_manifest,
        new_manifest_path=args.new_manifest,
        old_quality_report=args.old_quality_report,
        new_quality_report=args.new_quality_report,
        old_filtering_report=args.old_filtering_report,
        new_filtering_report=args.new_filtering_report,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, sort_keys=True)

    print("\nDATASET VERSION COMPARISON")
    print("=" * 55)
    print(f"Dataset:             {result['dataset_name']}")
    print(f"Old version:         {result['old_version_id']}")
    print(f"New version:         {result['new_version_id']}")
    print(f"Identical version:   {result['identical_version']}")

    changes = result["dataset_changes"]

    print("\nDATASET SIZE CHANGES")
    print("-" * 55)
    print(
        f"Episodes: {changes['episodes']['old']} -> "
        f"{changes['episodes']['new']} "
        f"(delta: {changes['episodes']['delta']:+})"
    )
    print(
        f"Rows:     {changes['rows']['old']} -> "
        f"{changes['rows']['new']} "
        f"(delta: {changes['rows']['delta']:+})"
    )
    print(
        f"Files:    {changes['files']['old']} -> "
        f"{changes['files']['new']} "
        f"(delta: {changes['files']['delta']:+})"
    )

    print("\nFILE CHANGES")
    print("-" * 55)

    for change_type, count in result["file_changes"]["counts"].items():
        print(f"{change_type.capitalize():12}: {count}")

    print("\nEPISODE CHANGES")
    print("-" * 55)

    for change_type, count in result["episode_changes"]["counts"].items():
        print(f"{change_type.capitalize():12}: {count}")

    print("\nREPORT CHANGES")
    print("-" * 55)
    print(
        "Quality-score changes: "
        f"{result['quality_score_changes']['changed_count']}"
    )
    print(
        "Filtering-decision changes: "
        f"{result['filtering_decision_changes']['changed_count']}"
    )
    print(
        "Filtering provenance changed: "
        f"{result['provenance']['changed']}"
    )

    print(f"\nFull report saved to: {output_path}")


if __name__ == "__main__":
    main()
