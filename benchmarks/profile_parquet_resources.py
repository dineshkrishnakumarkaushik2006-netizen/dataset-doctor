
import argparse
import json
import subprocess
import sys
import time

from pathlib import Path

from dataset_doctor.analytics.resource_monitor import (
    get_cpu_time_seconds,
    get_peak_memory_mb,
    summarize_measurements,
)


def run_worker(engine, dataset, workers, batch_size):
    """Run one engine inside the current isolated process."""

    from dataset_doctor.analytics.duckdb_engine import (
        analyze_with_duckdb,
        analyze_with_pandas,
        discover_parquet_files,
    )

    started = time.perf_counter()

    files = discover_parquet_files(dataset)

    if engine == "sequential_duckdb":
        result = analyze_with_duckdb(files)

    elif engine == "pandas":
        result = analyze_with_pandas(files)

    elif engine == "parallel_duckdb":
        from dataset_doctor.analytics.parallel_engine import (
            analyze_with_parallel_duckdb,
        )

        result = analyze_with_parallel_duckdb(
            dataset_path=dataset,
            workers=workers,
            batch_size=batch_size,
        )

    else:
        raise ValueError(f"Unknown engine: {engine}")

    wall_time = time.perf_counter() - started

    return {
        "engine": engine,
        "total_rows": result["total_rows"],
        "total_episodes": result["total_episodes"],
        "wall_time_seconds": wall_time,
        "peak_memory_mb": get_peak_memory_mb(),
        "cpu_time_seconds": get_cpu_time_seconds(),
    }


def run_isolated_worker(
    engine,
    dataset,
    workers,
    batch_size,
):
    """Start a fresh Python process for one benchmark run."""

    script_path = Path(__file__).resolve()

    command = [
        sys.executable,
        str(script_path),
        "--worker",
        engine,
        "--dataset",
        str(dataset),
        "--workers",
        str(workers),
        "--batch-size",
        str(batch_size),
    ]

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
    )

    output_lines = [
        line.strip()
        for line in completed.stdout.splitlines()
        if line.strip()
    ]

    if not output_lines:
        raise RuntimeError(
            f"Worker {engine} returned no result."
        )

    return json.loads(output_lines[-1])


def benchmark_engine(
    engine,
    dataset,
    workers,
    batch_size,
    repetitions,
):
    """Run an engine repeatedly in isolated processes."""

    measurements = []

    print(f"\nProfiling {engine}...")

    for run in range(repetitions):
        result = run_isolated_worker(
            engine=engine,
            dataset=dataset,
            workers=workers,
            batch_size=batch_size,
        )

        measurements.append(result)

        print(
            f"  Run {run + 1}/{repetitions}: "
            f"Time={result['wall_time_seconds']:.6f}s | "
            f"Peak RAM={result['peak_memory_mb']:.2f} MB | "
            f"CPU={result['cpu_time_seconds']:.6f}s"
        )

    return {
        "engine": engine,
        "repetitions": repetitions,
        "wall_time": summarize_measurements([
            item["wall_time_seconds"]
            for item in measurements
        ]),
        "peak_memory_mb": summarize_measurements([
            item["peak_memory_mb"]
            for item in measurements
        ]),
        "cpu_time": summarize_measurements([
            item["cpu_time_seconds"]
            for item in measurements
        ]),
        "total_rows": measurements[-1]["total_rows"],
        "total_episodes": measurements[-1]["total_episodes"],
        "individual_runs": measurements,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Profile memory and CPU for Parquet analytics."
    )

    parser.add_argument(
        "--dataset",
        default="datasets/filtered/pusht",
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--output",
        default="reports/day24_resource_profile.json",
    )

    parser.add_argument(
        "--worker",
        choices=[
            "sequential_duckdb",
            "pandas",
            "parallel_duckdb",
        ],
        help=argparse.SUPPRESS,
    )

    args = parser.parse_args()

    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")

    if args.workers < 1 or args.batch_size < 1:
        parser.error("Workers and batch size must be positive.")

    if args.worker:
        result = run_worker(
            engine=args.worker,
            dataset=args.dataset,
            workers=args.workers,
            batch_size=args.batch_size,
        )

        print(json.dumps(result))
        return

    engines = [
        "sequential_duckdb",
        "pandas",
        "parallel_duckdb",
    ]

    print("\nDAY 24 — RESOURCE PROFILING")
    print("=" * 65)
    print(f"Dataset:       {args.dataset}")
    print(f"Repetitions:   {args.repetitions}")
    print(f"Parallel workers: {args.workers}")
    print(f"Batch size:    {args.batch_size}")

    results = []

    for engine in engines:
        result = benchmark_engine(
            engine=engine,
            dataset=args.dataset,
            workers=args.workers,
            batch_size=args.batch_size,
            repetitions=args.repetitions,
        )

        results.append(result)

    reference = results[0]

    comparisons = []

    for result in results:
        matches = (
            result["total_rows"] == reference["total_rows"]
            and result["total_episodes"] == reference["total_episodes"]
        )

        comparisons.append({
            "engine": result["engine"],
            "results_match": matches,
        })

    report = {
        "benchmark": "Robotics Parquet Resource Profiling",
        "dataset": str(Path(args.dataset).resolve()),
        "repetitions": args.repetitions,
        "parallel_workers": args.workers,
        "batch_size": args.batch_size,
        "results": results,
        "comparisons": comparisons,
        "measurement_notes": {
            "memory": (
                "Peak process resident memory (RSS), including "
                "Python interpreter and imported libraries."
            ),
            "wall_time": (
                "Includes dataset discovery and engine execution "
                "inside the worker process."
            ),
            "cpu_time": (
                "User CPU time plus system CPU time."
            ),
            "limitations": (
                "Peak RSS is total process peak memory, not incremental "
                "memory used only by the analytics operation."
            ),
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\nDAY 24 RESOURCE RESULTS")
    print("=" * 65)

    for result, comparison in zip(results, comparisons):
        print(f"\nEngine: {result['engine']}")
        print(
            f"Median wall time: "
            f"{result['wall_time']['median']:.6f} seconds"
        )
        print(
            f"Median peak RAM: "
            f"{result['peak_memory_mb']['median']:.2f} MB"
        )
        print(
            f"Median CPU time: "
            f"{result['cpu_time']['median']:.6f} seconds"
        )
        print(f"Results match: {comparison['results_match']}")

    print(f"\nReport saved: {output_path}")

    if not all(item["results_match"] for item in comparisons):
        raise RuntimeError(
            "Resource profiling engines produced different totals."
        )


if __name__ == "__main__":
    main()
