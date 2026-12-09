
from pathlib import Path
from typing import Any
import time

import duckdb
import pandas as pd


def discover_parquet_files(dataset_path: Path | str) -> list[Path]:
    """
    Discover Parquet files under a dataset directory.

    Accepts either a dataset root or its processed directory.
    """
    root = Path(dataset_path).resolve()

    if not root.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")

    processed = root / "processed"

    search_root = processed if processed.is_dir() else root

    files = sorted(search_root.rglob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found under: {search_root}"
        )

    return files


def _validate_columns(columns: set[str]) -> None:
    required = {"episode_index", "frame_index", "timestamp"}
    missing = required - columns

    if missing:
        raise ValueError(
            f"Parquet data is missing required columns: {sorted(missing)}"
        )


def _sql_file_list(files: list[Path]) -> str:
    """
    Build a safely quoted SQL list of file paths.
    """
    values = []

    for file_path in files:
        escaped = str(file_path.resolve()).replace("'", "''")
        values.append(f"'{escaped}'")

    return "[" + ", ".join(values) + "]"


def analyze_with_duckdb(
    parquet_files: list[Path | str],
) -> dict[str, Any]:
    """
    Analyze Parquet files directly with DuckDB.

    Returns dataset statistics and episode-level metrics.
    """
    files = [Path(path).resolve() for path in parquet_files]

    if not files:
        raise ValueError("At least one Parquet file is required")

    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)

    connection = duckdb.connect(database=":memory:")

    try:
        file_list = _sql_file_list(files)

        query = f"""
        DESCRIBE
        SELECT *
        FROM read_parquet({file_list}, union_by_name = true)
        """

        description = connection.execute(query).fetchall()
        columns = {row[0] for row in description}

        _validate_columns(columns)

        query = f"""
        WITH source AS (
            SELECT
                TRY_CAST(episode_index AS BIGINT) AS episode_index,
                TRY_CAST(frame_index AS BIGINT) AS frame_index,
                TRY_CAST(timestamp AS DOUBLE) AS timestamp
            FROM read_parquet(
                {file_list},
                union_by_name = true
            )
        ),
        valid AS (
            SELECT *
            FROM source
            WHERE episode_index IS NOT NULL
        ),
        ordered AS (
            SELECT
                episode_index,
                frame_index,
                timestamp,
                LAG(timestamp) OVER (
                    PARTITION BY episode_index
                    ORDER BY frame_index
                ) AS previous_timestamp
            FROM valid
        ),
        episode_stats AS (
            SELECT
                episode_index,
                COUNT(*) AS row_count,
                COUNT(DISTINCT frame_index) AS unique_frame_count,
                MIN(frame_index) AS min_frame_index,
                MAX(frame_index) AS max_frame_index,
                MIN(timestamp) AS min_timestamp,
                MAX(timestamp) AS max_timestamp,

                SUM(
                    CASE
                        WHEN frame_index IS NULL THEN 1
                        ELSE 0
                    END
                ) AS null_frame_count,

                SUM(
                    CASE
                        WHEN timestamp IS NULL THEN 1
                        ELSE 0
                    END
                ) AS null_timestamp_count,

                SUM(
                    CASE
                        WHEN previous_timestamp IS NOT NULL
                         AND timestamp = previous_timestamp
                        THEN 1
                        ELSE 0
                    END
                ) AS duplicate_timestamp_count,

                SUM(
                    CASE
                        WHEN previous_timestamp IS NOT NULL
                         AND timestamp < previous_timestamp
                        THEN 1
                        ELSE 0
                    END
                ) AS backward_timestamp_count,

                MAX(
                    CASE
                        WHEN previous_timestamp IS NOT NULL
                         AND timestamp > previous_timestamp
                        THEN timestamp - previous_timestamp
                        ELSE NULL
                    END
                ) AS max_timestamp_gap

            FROM ordered
            GROUP BY episode_index
        )
        SELECT
            *,
            GREATEST(
                COALESCE(
                    max_frame_index - min_frame_index + 1,
                    0
                ) - unique_frame_count,
                0
            ) AS missing_frame_estimate,

            row_count - unique_frame_count
                AS duplicate_frame_count,

            CASE
                WHEN max_timestamp IS NOT NULL
                 AND min_timestamp IS NOT NULL
                THEN max_timestamp - min_timestamp
                ELSE NULL
            END AS duration_seconds

        FROM episode_stats
        ORDER BY episode_index
        """

        started = time.perf_counter()

        rows = connection.execute(query).fetchdf()

        elapsed = time.perf_counter() - started

        episodes = rows.to_dict(orient="records")

        total_rows = int(rows["row_count"].sum())

        return {
            "engine": "duckdb",
            "execution_seconds": elapsed,
            "total_rows": total_rows,
            "total_episodes": len(episodes),
            "episodes": episodes,
            "summary": {
                "duplicate_frames": int(
                    rows["duplicate_frame_count"].sum()
                ),
                "missing_frame_estimate": int(
                    rows["missing_frame_estimate"].sum()
                ),
                "duplicate_timestamps": int(
                    rows["duplicate_timestamp_count"].sum()
                ),
                "backward_timestamps": int(
                    rows["backward_timestamp_count"].sum()
                ),
                "null_frames": int(
                    rows["null_frame_count"].sum()
                ),
                "null_timestamps": int(
                    rows["null_timestamp_count"].sum()
                ),
            },
        }

    finally:
        connection.close()


def analyze_with_pandas(
    parquet_files: list[Path | str],
) -> dict[str, Any]:
    """
    Pandas reference implementation of the same episode analytics.
    """
    files = [Path(path) for path in parquet_files]

    if not files:
        raise ValueError("At least one Parquet file is required")

    frames = [pd.read_parquet(path) for path in files]

    data = pd.concat(frames, ignore_index=True)

    _validate_columns(set(data.columns))

    started = time.perf_counter()

    data["episode_index"] = pd.to_numeric(
        data["episode_index"], errors="coerce"
    )

    data["frame_index"] = pd.to_numeric(
        data["frame_index"], errors="coerce"
    )

    data["timestamp"] = pd.to_numeric(
        data["timestamp"], errors="coerce"
    )

    data = data.dropna(subset=["episode_index"]).copy()

    records = []

    for episode_id, group in data.groupby("episode_index", sort=True):
        group = group.sort_values(
            "frame_index",
            kind="stable",
            na_position="last",
        )

        frames_column = group["frame_index"]
        timestamps = group["timestamp"]

        valid_frames = frames_column.dropna()
        valid_timestamps = timestamps.dropna()

        row_count = len(group)
        unique_frame_count = int(frames_column.nunique())

        if len(valid_frames):
            min_frame = int(valid_frames.min())
            max_frame = int(valid_frames.max())
            missing_frames = max(
                max_frame - min_frame + 1 - unique_frame_count,
                0,
            )
        else:
            min_frame = None
            max_frame = None
            missing_frames = 0

        deltas = timestamps.diff()

        duplicate_timestamps = int(
            (deltas == 0).sum()
        )

        backward_timestamps = int(
            (deltas < 0).sum()
        )

        positive_deltas = deltas[deltas > 0]

        if len(valid_timestamps):
            min_timestamp = float(valid_timestamps.min())
            max_timestamp = float(valid_timestamps.max())
            duration = max_timestamp - min_timestamp
        else:
            min_timestamp = None
            max_timestamp = None
            duration = None

        records.append({
            "episode_index": int(episode_id),
            "row_count": row_count,
            "unique_frame_count": unique_frame_count,
            "min_frame_index": min_frame,
            "max_frame_index": max_frame,
            "min_timestamp": min_timestamp,
            "max_timestamp": max_timestamp,
            "null_frame_count": int(frames_column.isna().sum()),
            "null_timestamp_count": int(timestamps.isna().sum()),
            "duplicate_timestamp_count": duplicate_timestamps,
            "backward_timestamp_count": backward_timestamps,
            "max_timestamp_gap": (
                float(positive_deltas.max())
                if len(positive_deltas)
                else None
            ),
            "missing_frame_estimate": missing_frames,
            "duplicate_frame_count": row_count - unique_frame_count,
            "duration_seconds": duration,
        })

    elapsed = time.perf_counter() - started

    result = pd.DataFrame(records)

    total_rows = int(result["row_count"].sum()) if len(result) else 0

    return {
        "engine": "pandas",
        "execution_seconds": elapsed,
        "total_rows": total_rows,
        "total_episodes": len(records),
        "episodes": records,
        "summary": {
            "duplicate_frames": int(
                result["duplicate_frame_count"].sum()
            ),
            "missing_frame_estimate": int(
                result["missing_frame_estimate"].sum()
            ),
            "duplicate_timestamps": int(
                result["duplicate_timestamp_count"].sum()
            ),
            "backward_timestamps": int(
                result["backward_timestamp_count"].sum()
            ),
            "null_frames": int(
                result["null_frame_count"].sum()
            ),
            "null_timestamps": int(
                result["null_timestamp_count"].sum()
            ),
        },
    }
