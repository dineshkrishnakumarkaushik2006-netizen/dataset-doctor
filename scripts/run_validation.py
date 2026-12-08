
import json
from pathlib import Path

from dataset_doctor.validators.runner import validate_dataset


def main():
    dataset_path = "datasets/raw/pusht"

    report = validate_dataset(dataset_path)

    print("\n" + "=" * 60)
    print("DATASET DOCTOR - VALIDATION REPORT")
    print("=" * 60)

    print(f"Dataset: {report['dataset']}")
    print(f"Files scanned: {report['files_scanned']}")
    print(f"Rows scanned: {report['rows_scanned']}")
    print(f"Episodes scanned: {report['episodes_scanned']}")
    print(f"Issues found: {report['issue_count']}")

    print("\nISSUES")
    print("-" * 60)

    if not report["issues"]:
        print("No issues detected by the current checks.")
    else:
        for issue in report["issues"]:
            print(json.dumps(issue, indent=2))

    output_path = Path("reports/day4_validation.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w") as file:
        json.dump(report, file, indent=2)

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
