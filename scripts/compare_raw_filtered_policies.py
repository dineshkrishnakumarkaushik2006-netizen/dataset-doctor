
import argparse

from dataset_doctor.training.data_comparison import (
    train_raw_filtered_comparison,
)


def main():
    parser = argparse.ArgumentParser(
        description="Compare raw and filtered PushT policies."
    )

    parser.add_argument(
        "--raw-dataset",
        default="datasets/raw/pusht/data",
    )

    parser.add_argument(
        "--filtered-dataset",
        default="datasets/filtered/pusht/processed",
    )

    parser.add_argument(
        "--output-dir",
        default="experiments/pusht_training/day26",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.patience < 1:
        parser.error("Epochs and patience must be positive.")

    print("\nDAY 26 — RAW VS FILTERED POLICY COMPARISON")
    print("=" * 65)

    report = train_raw_filtered_comparison(
        raw_dataset_path=args.raw_dataset,
        filtered_dataset_path=args.filtered_dataset,
        output_dir=args.output_dir,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
    )

    accounting = report["episode_accounting"]
    splits = report["splits"]
    raw = report["raw_policy"]
    filtered = report["filtered_policy"]
    comparison = report["comparison"]

    print("\nDATASET ACCOUNTING")
    print("=" * 65)
    print(f"Raw episodes:                 {accounting['raw_episode_count']}")
    print(f"Filtered episodes:            {accounting['filtered_episode_count']}")
    print(f"Common episodes:              {accounting['common_episode_count']}")
    print(
        "Raw-only quarantined episodes: "
        f"{accounting['raw_only_quarantined_episode_count']}"
    )
    print(
        "Identical accepted episodes:  "
        f"{accounting['accepted_episodes_identical_count']}"
    )
    print(
        "Changed accepted episodes:    "
        f"{accounting['accepted_episodes_changed_count']}"
    )

    print("\nSHARED EVALUATION SPLIT")
    print("=" * 65)
    print(f"Validation episodes: {splits['validation_episode_count']}")
    print(f"Test episodes:       {splits['test_episode_count']}")
    print(f"Validation rows:     {splits['validation_rows']}")
    print(f"Test rows:           {splits['test_rows']}")
    print(f"Raw training rows:   {splits['raw_training_rows']}")
    print(f"Filtered training rows: {splits['filtered_training_rows']}")

    print("\nPOLICY TRAINING")
    print("=" * 65)
    print(
        f"Raw policy:      {raw['completed_epochs']} epochs, "
        f"best epoch {raw['best_epoch']}"
    )
    print(
        f"Filtered policy: {filtered['completed_epochs']} epochs, "
        f"best epoch {filtered['best_epoch']}"
    )

    print("\nHELD-OUT TEST RESULTS")
    print("=" * 65)

    print(
        f"{'Metric':<12}"
        f"{'Raw':>18}"
        f"{'Filtered':>18}"
    )

    for metric in ("mse", "mae", "rmse"):
        raw_value = raw["test_metrics"][metric]
        filtered_value = filtered["test_metrics"][metric]

        print(
            f"{metric.upper():<12}"
            f"{raw_value:>18.6f}"
            f"{filtered_value:>18.6f}"
        )

    improvement = comparison["filtered_mse_improvement_percent"]

    if improvement is not None:
        print(
            f"\nFiltered MSE improvement: {improvement:.2f}%"
        )
    else:
        print("\nFiltered MSE improvement: undefined")

    print(
        f"Lower test MSE: {comparison['lower_test_mse']}"
    )

    print("\nARTIFACTS")
    print("=" * 65)
    print(f"Raw policy: {raw['policy_path']}")
    print(f"Filtered policy: {filtered['policy_path']}")
    print(
        f"Report: {args.output_dir}/comparison_report.json"
    )


if __name__ == "__main__":
    main()
