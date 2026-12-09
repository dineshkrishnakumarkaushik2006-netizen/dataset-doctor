
import argparse
import json
from pathlib import Path

from dataset_doctor.release.versioning import (
    create_dataset_version,
)


def main():
    parser = argparse.ArgumentParser(
        description="Create a content-addressed robotics dataset version"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/filtered/pusht"),
    )

    parser.add_argument(
        "--release-root",
        type=Path,
        default=Path("releases/pusht"),
    )

    parser.add_argument(
        "--provenance-report",
        type=Path,
        default=Path(
            "datasets/filtered/pusht/filtering_report.json"
        ),
    )

    args = parser.parse_args()

    provenance = args.provenance_report

    if not provenance.is_file():
        provenance = None

    result = create_dataset_version(
        dataset_root=args.dataset,
        release_root=args.release_root,
        provenance_report=provenance,
    )

    print("\nDATASET VERSION CREATED")
    print("=" * 50)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
