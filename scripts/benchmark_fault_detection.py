
import json

from dataset_doctor.fault_injection.benchmark import (
    run_fault_detection_benchmark,
)


def main():
    report = run_fault_detection_benchmark(
        dataset_path="experiments/fault_detection/injected_dataset",
        ground_truth_path="experiments/fault_detection/ground_truth.json",
        output_path="reports/day15_fault_detection_benchmark.json",
    )

    metrics = report["metrics"]

    print("=" * 65)
    print("DATASET DOCTOR — FAULT DETECTION BENCHMARK")
    print("=" * 65)

    print(f"Total episodes:       {metrics['total_episodes']}")
    print(f"Injected fault cases: {metrics['injected_fault_episodes']}")
    print(f"Predicted anomalies:  {metrics['predicted_anomalous_episodes']}")
    print()

    print("OVERALL METRICS")
    print("-" * 65)
    print(f"True positives:  {metrics['true_positive_count']}")
    print(f"False positives: {metrics['false_positive_count']}")
    print(f"False negatives: {metrics['false_negative_count']}")
    print(f"True negatives:  {metrics['true_negative_count']}")
    print(f"Precision:       {metrics['precision']:.4f}")
    print(f"Recall:          {metrics['recall']:.4f}")
    print(f"F1-score:        {metrics['f1_score']:.4f}")
    print()

    print("PER-FAULT DETECTION")
    print("-" * 65)

    for fault_type, result in report["per_fault_results"].items():
        print(
            f"{fault_type:20s} "
            f"{result['detected_count']}/{result['injected_count']} "
            f"detected "
            f"({result['detection_rate']:.1%})"
        )

    print()
    print("Report saved to:")
    print("reports/day15_fault_detection_benchmark.json")


if __name__ == "__main__":
    main()
