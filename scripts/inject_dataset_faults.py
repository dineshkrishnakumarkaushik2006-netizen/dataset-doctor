
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from dataset_doctor.fault_injection.injectors import (
    FAULT_PLAN,
    inject_fault,
)


def main():
    parser = argparse.ArgumentParser(
        description="Inject controlled faults into a robotics dataset."
    )

    parser.add_argument(
        "--source",
        default="datasets/raw/pusht",
        help="Original LeRobot dataset directory",
    )

    parser.add_argument(
        "--output",
        default="experiments/fault_detection/injected_dataset",
        help="Destination for the corrupted dataset",
    )

    args = parser.parse_args()

    source = Path(args.source).resolve()
    output = Path(args.output).resolve()

    source_data = source / "data"
    source_meta = source / "meta"

    if not source_data.exists():
        raise FileNotFoundError(
            f"Dataset data directory not found: {source_data}"
        )

    if not source_meta.exists():
        raise FileNotFoundError(
            f"Dataset metadata directory not found: {source_meta}"
        )

    if output == source or source in output.parents:
        raise ValueError(
            "Output must not be the source directory or inside it"
        )

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}\n"
            "Choose another --output directory or remove the old "
            "generated experiment directory yourself."
        )

    print("=" * 65)
    print("DATASET DOCTOR - DAY 14")
    print("CONTROLLED ROBOTICS DATA FAULT INJECTION")
    print("=" * 65)

    print("\n[1/4] Copying dataset data and metadata...")

    output.mkdir(parents=True)

    shutil.copytree(
        source_data,
        output / "data",
    )

    shutil.copytree(
        source_meta,
        output / "meta",
    )
    source_videos = source / "videos"

    if source_videos.exists():
        shutil.copytree(
        source_videos,
        output / "videos",
    )

    parquet_files = sorted(
        source_data.rglob("*.parquet")
    )

    if not parquet_files:
        raise FileNotFoundError(
            "No data Parquet files found"
        )

    print("Parquet files found:", len(parquet_files))

    print("\n[2/4] Injecting controlled faults...")

    processed_faults = set()
    ground_truth = []

    for source_file in parquet_files:
        relative_path = source_file.relative_to(source)
        output_file = output / relative_path

        dataframe = pd.read_parquet(source_file)

        changed = False

        for fault in FAULT_PLAN:
            episode_index = int(fault["episode_index"])

            if episode_index in processed_faults:
                continue

            if not (
                dataframe["episode_index"] == episode_index
            ).any():
                continue

            dataframe, record = inject_fault(
                dataframe,
                episode_index=episode_index,
                fault_type=fault["fault_type"],
            )

            record["description"] = fault["description"]

            ground_truth.append(record)
            processed_faults.add(episode_index)
            changed = True

            print(
                f"Injected {fault['fault_type']} "
                f"into episode {episode_index}"
            )

        if changed:
            output_file.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            dataframe.to_parquet(
                output_file,
                index=False,
            )

    expected_episodes = {
        int(fault["episode_index"])
        for fault in FAULT_PLAN
    }

    missing_episodes = sorted(
        expected_episodes - processed_faults
    )

    if missing_episodes:
        raise ValueError(
            f"Target episodes not found: {missing_episodes}"
        )

    print("\n[3/4] Saving ground-truth labels...")

    report = {
        "project": "Dataset Doctor",
        "day": 14,
        "source_dataset": str(source),
        "injected_dataset": str(output),
        "fault_count": len(ground_truth),
        "fault_types": sorted({
            item["fault_type"]
            for item in ground_truth
        }),
        "ground_truth": ground_truth,
    }

    report_path = (
        Path("experiments/fault_detection")
        / "ground_truth.json"
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False,
        )

    print("\n[4/4] Injection summary")

    print("Original dataset:", source)
    print("Injected dataset:", output)
    print("Faults injected:", len(ground_truth))
    print("Ground truth:", report_path)

    print("\n" + "=" * 65)
    print("DAY 14 FAULT INJECTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
