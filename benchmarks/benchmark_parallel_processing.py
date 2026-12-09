
import argparse
import json
import statistics
from pathlib import Path

from dataset_doctor.analytics.duckdb_engine import (
    analyze_with_duckdb,
    discover_parquet_files,
)
from dataset_doctor.analytics.parallel_engine import (
    analyze_with_parallel_duckdb,
)


def benchmark_sequential(files, repetitions):
    durations = []
    last_result = None

    print("\nRunning sequential DuckDB...")

    for run in range(repetitions):
        result = analyze_with_duckdb(files)
        durations.append(result["execution_seconds"])
        last_result = result

        print(
            f"  Run {run + 1}/{repetitions}: "
            f"{result['execution_seconds']:.6f} seconds"
        )

    return {
        "runs_seconds": durations,
        "median_seconds": statistics.median(durations),
        "mean_seconds": statistics.mean(durations),
        "total_rows": last_result["total_rows"],
        "total_episodes": last_result["total_episodes"],
    }


def benchmark_parallel(
    dataset_path,
    workers,
    batch_size,
    repetitions,
):
    durations = []
    last_result = None

    print(f"\nRunning parallel DuckDB with {workers} workers...")

    for run in range(repetitions):
        result = analyze_with_parallel_duckdb(
            dataset_path=dataset_path,
            workers=workers,
            batch_size=batch_size,
        )

        durations.append(result["execution_seconds"])
        last_result = result

        print(
            f"  Run {run + 1}/{repetitions}: "
            f"{result['execution_seconds']:.6f} seconds"
        )

    return {
        "workers": workers,
        "batch_size": batch_size,
        "runs_seconds": durations,
        "median_seconds": statistics.median(durations),
        "mean_seconds": statistics.mean(durations),
        "total_rows": last_result["total_rows"],
        "total_episodes": last_result["total_episodes"],
        "file_count": last_result["file_count"],
        "batch_count": last_result["batch_count"],
        "actual_workers": last_result["actual_workers"],
        "rows_per_second": last_result["rows_per_second"],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark sequential and parallel DuckDB processing."
    )

    parser.add_argument(
        "--dataset",
        default="datasets/filtered/pusht",
    )

    parser.add_argument(
        "--workers",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8],
        help="Worker counts to benchmark.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--output",
        default="reports/day23_parallel_benchmark.json",
    )

    args = parser.parse_args()

    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if not args.workers or any(worker < 1 for worker in args.workers):
        parser.error("All worker counts must be at least 1")

    if len(set(args.workers)) != len(args.workers):
        parser.error("Worker counts must not contain duplicates")

    files = discover_parquet_files(args.dataset)

    print("\nDAY 23 — PARALLEL PROCESSING BENCHMARK")
    print("=" * 60)
    print(f"Dataset:       {args.dataset}")
    print(f"Parquet files: {len(files)}")
    print(f"Workers:       {args.workers}")
    print(f"Batch size:    {args.batch_size}")
    print(f"Repetitions:   {args.repetitions}")

    sequential = benchmark_sequential(
        files,
        args.repetitions,
    )

    parallel_results = []

    for worker_count in args.workers:
        result = benchmark_parallel(
            dataset_path=args.dataset,
            workers=worker_count,
            batch_size=args.batch_size,
            repetitions=args.repetitions,
        )

        parallel_results.append(result)

    comparisons = []

    for result in parallel_results:
        sequential_time = sequential["median_seconds"]
        parallel_time = result["median_seconds"]

        results_match = (
            sequential["total_rows"] == result["total_rows"]
            and sequential["total_episodes"] == result["total_episodes"]
        )

        speedup = (
            sequential_time / parallel_time
            if parallel_time > 0
            else None
        )

        comparisons.append({
            "workers": result["workers"],
            "results_match": results_match,
            "speedup_over_sequential": speedup,
            "faster_than_sequential": (
                parallel_time < sequential_time
            ),
        })

    report = {
        "benchmark": "Sequential vs Parallel DuckDB Processing",
        "dataset": str(Path(args.dataset).resolve()),
        "parquet_file_count": len(files),
        "repetitions": args.repetitions,
        "batch_size": args.batch_size,
        "sequential": sequential,
        "parallel_results": parallel_results,
        "comparisons": comparisons,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, default=str)

    print("\nDAY 23 RESULTS")
    print("=" * 60)

    print(
        f"Sequential median: "
        f"{sequential['median_seconds']:.6f} seconds"
    )

    for comparison, result in zip(comparisons, parallel_results):
        speedup = comparison["speedup_over_sequential"]

        print(
            f"{result['workers']} workers: "
            f"{result['median_seconds']:.6f} seconds | "
            f"Speedup: {speedup:.3f}x | "
            f"Results match: {comparison['results_match']}"
        )

    print(f"\nReport saved: {output_path}")

    if not all(item["results_match"] for item in comparisons):
        raise RuntimeError(
            "Sequential and parallel aggregate results do not match."
        )


if __name__ == "__main__":
    main()
