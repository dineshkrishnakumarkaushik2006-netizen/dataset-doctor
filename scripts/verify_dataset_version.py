
import argparse
import json
import sys
from pathlib import Path

from dataset_doctor.release.versioning import (
    verify_dataset_version,
)


def main():
    parser = argparse.ArgumentParser(
        description="Verify a robotics dataset version"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/filtered/pusht"),
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    result = verify_dataset_version(
        dataset_root=args.dataset,
        manifest_path=args.manifest,
    )

    print("\nDATASET VERSION VERIFICATION")
    print("=" * 50)
    print(json.dumps(result, indent=2))

    if not result["verified"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
