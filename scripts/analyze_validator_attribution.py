
import json
from pathlib import Path

import pandas as pd

from dataset_doctor.fault_injection.benchmark import (
    _has_findings,
    _run_episode_validators,
)
from dataset_doctor.fault_injection.calibration import (
    analyze_validator_attribution,
    build_validator_recommendations,
)


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "experiments" / "fault_detection" / "injected_dataset"
)

GROUND_TRUTH_PATH = (
    ROOT / "experiments" / "fault_detection" / "ground_truth.json"
)

OUTPUT_PATH = (
    ROOT / "reports" / "day16_validator_analysis.json"
)


def load_ground_truth(path: Path) -> dict[int, str]:
    """
    Supports common ground-truth formats:
      {"0": "timestamp_jump"}
      {"0": {"fault": "timestamp_jump"}}
      [{"episode_index": 0, "fault": "timestamp_jump"}]
      {"injections": [...]}
    """
    raw = json.loads(path.read_text())
    result = {}

    def visit(value):
        if isinstance(value, list):
            for item in value:
                visit(item)
            return

        if not isinstance(value, dict):
            return

        episode_key = value.get(
            "episode_index",
            value.get("episode_id"),
        )

        fault = (
            value.get("fault")
            or value.get("fault_type")
            or value.get("injected_fault")
            or value.get("ground_truth_fault")
        )

        if episode_key is not None and fault:
            result[int(episode_key)] = str(fault)

        for key, item in value.items():
            if str(key).isdigit():
                if isinstance(item, str):
                    result[int(key)] = item
                elif isinstance(item, dict):
                    nested_fault = (
                        item.get("fault")
                        or item.get("fault_type")
                        or item.get("injected_fault")
                    )
                    if nested_fault:
                        result[int(key)] = str(nested_fault)

            if isinstance(item, (dict, list)):
                visit(item)

    visit(raw)

    if not result:
        raise ValueError(
            "Could not identify injected episodes in ground_truth.json. "
            f"Top-level format: {type(raw).__name__}"
        )

    return result


def load_dataset() -> pd.DataFrame:
    parquet_files = sorted(
        (DATASET_PATH / "data").rglob("*.parquet")
    )

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found under {DATASET_PATH / 'data'}"
        )

    frames = [pd.read_parquet(path) for path in parquet_files]

    return pd.concat(frames, ignore_index=True)


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Injected dataset not found: {DATASET_PATH}"
        )

    ground_truth = load_ground_truth(GROUND_TRUTH_PATH)
    dataset = load_dataset()

    if "episode_index" not in dataset.columns:
        raise ValueError("Dataset is missing episode_index")

    episode_results = []

    grouped = dataset.groupby("episode_index", sort=True)

    for episode_id, episode_df in grouped:
        episode_id = int(episode_id)

        # Use the same validator execution path as Day 15.
        validator_results = _run_episode_validators(
            episode_df.sort_values("frame_index").reset_index(drop=True)
        )

        validator_findings = {
            name: _has_findings(result)
            for name, result in validator_results.items()
        }

        episode_results.append({
            "episode_index": episode_id,
            "ground_truth_fault": ground_truth.get(episode_id),
            "validator_results": validator_results,
            "validator_findings": validator_findings,
        })

    analysis = analyze_validator_attribution(episode_results)

    report = {
        "day": 16,
        "project": "Dataset Doctor",
        "purpose": "Validator-level false positive analysis",
        "analysis": analysis,
        "recommendations": build_validator_recommendations(analysis),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, default=str)
    )

    print("\nDAY 16 — VALIDATOR ATTRIBUTION")
    print("=" * 55)

    print(f"Total episodes: {analysis['dataset']['total_episodes']}")
    print(f"Clean episodes: {analysis['dataset']['clean_episodes']}")
    print(f"Injected episodes: {analysis['dataset']['injected_episodes']}")

    print("\nOVERALL")
    print("-" * 55)

    overall = analysis["overall"]

    print(
        "Clean episodes flagged: "
        f"{overall['clean_episodes_flagged']}"
    )
    print(
        "Injected episodes detected: "
        f"{overall['injected_episodes_detected']}"
    )
    print(
        "Clean episode flag rate: "
        f"{overall['clean_episode_flag_rate']:.4f}"
    )
    print(
        "Injected episode detection rate: "
        f"{overall['injected_episode_detection_rate']:.4f}"
    )

    print("\nPER-VALIDATOR RESULTS")
    print("-" * 75)

    for name, stats in analysis["validators"].items():
        print(f"\n{name}")
        print(f"  Clean episodes flagged: {stats['clean_episode_flags']}")
        print(f"  Injected episodes flagged: {stats['injected_episode_flags']}")
        print(f"  Validator errors: {stats['validator_errors']}")
        print(f"  Clean flag rate: {stats['clean_flag_rate']:.4f}")
        print(
            "  Injected detection rate: "
            f"{stats['injected_detection_rate']:.4f}"
        )

    print("\nRECOMMENDATIONS")
    print("-" * 55)

    for item in report["recommendations"]:
        print(
            f"[{item['priority'].upper()}] "
            f"{item['validator']}: {item['recommendation']}"
        )

    print("\nFALSE POSITIVE EPISODES")
    print(analysis["false_positive_episode_ids"])

    print("\nUNDETECTED INJECTED EPISODES")
    print(analysis["undetected_injected_episode_ids"])

    print(f"\nReport saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
