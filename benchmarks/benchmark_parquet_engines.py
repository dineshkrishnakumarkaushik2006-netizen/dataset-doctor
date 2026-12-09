

import argparse
import json
import statistics
from pathlib import Path

from dataset_doctor.analytics.duckdb_engine import (
    analyze_with_duckdb,
    analyze_with_pandas,
    discover_parquet_files,
)


def benchmark_engine(function, files, repetitions):
    durations = []
    last_result = None

    for run in range(repetitions):
        result = function(files)

        durations.append(result["execution_seconds"])
        last_result = result

        print(
            f"  Run {run + 1}/{repetitions}: "
            f"{result['execution_seconds']:.6f} seconds"
        )

    median_time = statistics.median(durations)

    return {
        "runs_seconds": durations,
        "median_seconds": median_time,
        "mean_seconds": statistics.mean(durations),
        "minimum_seconds": min(durations),
        "maximum_seconds": max(durations),
        "total_rows": last_result["total_rows"],
        "total_episodes": last_result["total_episodes"],
        "summary": last_result["summary"],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark DuckDB and Pandas on robotics Parquet data."
    )

    parser.add_argument(
        "--dataset",
        default="datasets/filtered/pusht",
        help="Dataset root or processed directory.",
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
        help="Number of benchmark runs per engine.",
    )

    parser.add_argument(
        "--output",
        default="reports/day22_parquet_benchmark.json",
        help="Output JSON report path.",
    )

    args = parser.parse_args()

    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")

    files = discover_parquet_files(args.dataset)

    print("\nDAY 22 — PARQUET ENGINE BENCHMARK")
    print("=" * 55)
    print(f"Dataset:       {args.dataset}")
    print(f"Parquet files: {len(files)}")
    print(f"Repetitions:   {args.repetitions}")

    print("\nRunning DuckDB...")

    duckdb_result = benchmark_engine(
        analyze_with_duckdb,
        files,
        args.repetitions,
    )

    print("\nRunning Pandas...")

    pandas_result = benchmark_engine(
        analyze_with_pandas,
        files,
        args.repetitions,
    )

    duckdb_time = duckdb_result["median_seconds"]
    pandas_time = pandas_result["median_seconds"]

    speedup = (
        pandas_time / duckdb_time
        if duckdb_time > 0
        else None
    )

    results_match = (
        duckdb_result["total_rows"] == pandas_result["total_rows"]
        and duckdb_result["total_episodes"] == pandas_result["total_episodes"]
        and duckdb_result["summary"] == pandas_result["summary"]
    )

    report = {
        "benchmark": "DuckDB vs Pandas Parquet Analytics",
        "dataset": str(Path(args.dataset).resolve()),
        "parquet_file_count": len(files),
        "repetitions": args.repetitions,
        "duckdb": duckdb_result,
        "pandas": pandas_result,
        "comparison": {
            "results_match": results_match,
            "median_speedup_pandas_over_duckdb": speedup,
            "faster_engine": (
                "duckdb"
                if duckdb_time < pandas_time
                else "pandas"
                if pandas_time < duckdb_time
                else "tie"
            ),
            "duckdb_rows_per_second": (
                duckdb_result["total_rows"] / duckdb_time
                if duckdb_time > 0
                else None
            ),
            "pandas_rows_per_second": (
                pandas_result["total_rows"] / pandas_time
                if pandas_time > 0
                else None
            ),
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, default=str)

    print("\nBENCHMARK RESULTS")
    print("=" * 55)
    print(f"DuckDB median: {duckdb_time:.6f} seconds")
    print(f"Pandas median: {pandas_time:.6f} seconds")
    print(f"Results match: {results_match}")

    if speedup is not None:
        print(f"Pandas / DuckDB speed ratio: {speedup:.3f}x")

    print(f"Faster engine: {report['comparison']['faster_engine']}")
    print(f"Report saved: {output_path}")

    if not results_match:
        raise RuntimeError(
            "DuckDB and Pandas produced different analytics results."
        )


if __name__ == "__main__":
    main()
