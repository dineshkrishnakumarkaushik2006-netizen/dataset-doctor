
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset_doctor.release.gate import build_release_candidate


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a quality-controlled robotics dataset release."
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "experiments/fault_detection/injected_dataset",
    )

    parser.add_argument(
        "--quality-report",
        type=Path,
        default=ROOT / "reports/day27_corrupted_quality.json",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "datasets/day28_release/pusht",
    )

    parser.add_argument(
        "--minimum-score",
        type=float,
        default=75.0,
    )

    parser.add_argument(
        "--allow-manual-review",
        action="store_true",
        help="Allow episodes requiring manual review. Not recommended.",
    )

    args = parser.parse_args()

    report = build_release_candidate(
        dataset_path=args.dataset,
        quality_report_path=args.quality_report,
        output_path=args.output,
        minimum_score=args.minimum_score,
        quarantine_manual_review=not args.allow_manual_review,
    )

    summary = report["summary"]

    print("\nDAY 28 — PRODUCTION RELEASE GATE")
    print("=" * 65)

    print(f"Input episodes:       {summary['total_episodes']}")
    print(f"Accepted episodes:    {summary['accepted_episodes']}")
    print(f"Quarantined episodes: {summary['quarantined_episodes']}")

    print(f"\nRetention rate:       {summary['retention_rate']:.2%}")

    print(f"Input rows:           {summary['input_rows']}")
    print(f"Processed rows:       {summary['processed_rows']}")
    print(f"Quarantined rows:     {summary['quarantined_rows']}")

    print(
        f"\nRows conserved:       "
        f"{summary['rows_conserved']}"
    )

    print(
        f"Episodes conserved:  "
        f"{summary['episodes_conserved']}"
    )

    print("\nRELEASE VERIFICATION")
    print("-" * 65)

    print(
        "Critical leaks:      "
        f"{report['verification']['critical_leaks']}"
    )

    print(
        "Missing episodes:    "
        f"{report['verification']['missing_episode_ids']}"
    )

    print(
        "Unexpected episodes: "
        f"{report['verification']['unexpected_episode_ids']}"
    )

    print("\nEPISODE DECISIONS")
    print("-" * 65)

    for episode in report["episodes"]:
        print(
            f"Episode {episode['episode_index']:06d} | "
            f"Score {episode['quality_score']:6.2f} | "
            f"{episode['destination']:10s} | "
            f"{', '.join(episode['reasons']) or 'No issues'}"
        )

    print("\nFINAL RELEASE STATUS")
    print("=" * 65)
    print(report["release_status"])

    print(
        f"\nReport: "
        f"{args.output / 'release_gate_report.json'}"
    )

    if report["release_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
