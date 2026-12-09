
import argparse
import json

from dataset_doctor.training.behavior_cloning import (
    train_behavior_cloning,
)


def main():
    parser = argparse.ArgumentParser(
        description="Train a PushT behavior-cloning policy."
    )

    parser.add_argument(
        "--dataset",
        default="datasets/filtered/pusht",
        help="Filtered PushT dataset directory.",
    )

    parser.add_argument(
        "--output-dir",
        default="experiments/pusht_training/day25",
        help="Directory for policy and evaluation report.",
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

    print("\nDAY 25 — PUSHT BEHAVIOR CLONING")
    print("=" * 60)

    report = train_behavior_cloning(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
    )

    print("\nDATASET SPLITS")
    print("=" * 60)

    for name, values in report["splits"].items():
        print(
            f"{name.capitalize():12} "
            f"Episodes: {values['episode_count']:4} | "
            f"Rows: {values['row_count']:6}"
        )

    print("\nTRAINING")
    print("=" * 60)
    print(
        f"Completed epochs: "
        f"{report['training']['completed_epochs']}"
    )
    print(
        f"Best epoch:       "
        f"{report['training']['best_epoch']}"
    )

    print("\nHELD-OUT TEST RESULTS")
    print("=" * 60)

    model = report["test_metrics"]["behavior_cloning"]
    baseline = report["test_metrics"]["mean_action_baseline"]

    print(
        f"Behavior cloning MSE: {model['mse']:.8f}"
    )
    print(
        f"Mean-action baseline MSE: {baseline['mse']:.8f}"
    )
    print(
        f"Behavior cloning MAE: {model['mae']:.8f}"
    )
    print(
        f"Behavior cloning RMSE: {model['rmse']:.8f}"
    )

    improvement = report["test_metrics"][
        "mse_improvement_percent"
    ]

    if improvement is not None:
        print(f"MSE improvement: {improvement:.2f}%")
    else:
        print("MSE improvement: undefined (zero baseline MSE)")

    print("\nARTIFACTS")
    print("=" * 60)
    print(f"Policy: {report['policy_path']}")
    print(
        f"Metrics: "
        f"{args.output_dir}/metrics.json"
    )


if __name__ == "__main__":
    main()
