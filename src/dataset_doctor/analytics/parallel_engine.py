
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import time

from dataset_doctor.analytics.duckdb_engine import (
    analyze_with_duckdb,
    discover_parquet_files,
)


def _split_into_batches(items, batch_size):
    """Split a list into smaller batches."""
    return [
        items[index:index + batch_size]
        for index in range(0, len(items), batch_size)
    ]


def _analyze_batch(batch):
    """Analyze one batch using an independent DuckDB connection."""
    result = analyze_with_duckdb(batch)

    return {
        "files": [str(path) for path in batch],
        "file_count": len(batch),
        "total_rows": result["total_rows"],
        "total_episodes": result["total_episodes"],
        "summary": result["summary"],
    }


def analyze_with_parallel_duckdb(
    dataset_path,
    workers=None,
    batch_size=8,
):
    """
    Analyze Parquet files concurrently using DuckDB.

    Each worker processes a separate batch of Parquet files.
    The returned totals assume episodes are not split across files,
    as in the filtered PushT dataset created by Dataset Doctor.
    """
    started = time.perf_counter()

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    if workers is None:
        workers = min(4, os.cpu_count() or 1)

    if workers < 1:
        raise ValueError("workers must be at least 1")

    files = discover_parquet_files(dataset_path)

    if not files:
        raise ValueError("No Parquet files found.")

    batches = _split_into_batches(files, batch_size)
    actual_workers = min(workers, len(batches))

    with ThreadPoolExecutor(max_workers=actual_workers) as executor:
        batch_results = list(executor.map(_analyze_batch, batches))

    total_rows = sum(
        result["total_rows"] for result in batch_results
    )

    total_episodes = sum(
        result["total_episodes"] for result in batch_results
    )

    elapsed = time.perf_counter() - started

    return {
        "dataset_path": str(Path(dataset_path).resolve()),
        "file_count": len(files),
        "batch_count": len(batches),
        "requested_workers": workers,
        "actual_workers": actual_workers,
        "batch_size": batch_size,
        "total_rows": total_rows,
        "total_episodes": total_episodes,
        "execution_seconds": elapsed,
        "rows_per_second": (
            total_rows / elapsed if elapsed > 0 else None
        ),
        "batch_results": batch_results,
    }
