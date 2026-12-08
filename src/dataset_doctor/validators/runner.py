
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from dataset_doctor.validators.timestamps import validate_timestamps
from dataset_doctor.validators.frames import validate_frame_indices
from dataset_doctor.validators.values import validate_numeric_values
from dataset_doctor.validators.schema import validate_schema
from dataset_doctor.validators.sensors import validate_sensor_signal


def _flatten_numeric(values):
    flattened = []

    for value in values:
        if value is None:
            flattened.append(np.nan)

        elif isinstance(value, (list, tuple, np.ndarray)):
            flattened.extend(
                np.nan if item is None else item
                for item in value
            )

        else:
            flattened.append(value)

    return np.asarray(flattened, dtype=float)


def validate_dataset(dataset_path):
    root = Path(dataset_path).expanduser().resolve()

    data_dir = root / "data"

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}"
        )

    parquet_files = sorted(data_dir.rglob("*.parquet"))

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found in {data_dir}"
        )

    all_issues = []
    total_rows = 0
    total_episodes = 0

    for parquet_path in parquet_files:

        table = pq.read_table(parquet_path)

        schema_issues = validate_schema(table.column_names)

        if schema_issues:
            for issue in schema_issues:
                issue["file"] = str(parquet_path)
                all_issues.append(issue)

            continue

        frame = table.to_pandas()

        total_rows += len(frame)

        for episode_id, episode in frame.groupby("episode_index"):

            total_episodes += 1

            episode = episode.sort_values(
                "frame_index",
                kind="stable",
            )

            # 1. Validate frame indices
            frame_issues = validate_frame_indices(
                episode["frame_index"].to_numpy()
            )

            for issue in frame_issues:
                issue["episode"] = int(episode_id)
                issue["file"] = str(parquet_path)
                all_issues.append(issue)

            # 2. Validate timestamps
            timestamp_issues = validate_timestamps(
                episode["timestamp"].to_numpy(),
                expected_fps=None,
            )

            for issue in timestamp_issues:
                issue["episode"] = int(episode_id)
                issue["file"] = str(parquet_path)
                all_issues.append(issue)

            # 3. Validate numeric values
            for feature in [
                "observation.state",
                "action",
            ]:

                values = _flatten_numeric(
                    episode[feature].tolist()
                )

                value_issues = validate_numeric_values(
                    values,
                    feature,
                )

                for issue in value_issues:
                    issue["episode"] = int(episode_id)
                    issue["file"] = str(parquet_path)
                    all_issues.append(issue)

            # 4. Validate sensor signals
            sensor_issues = validate_sensor_signal(
                values=episode["observation.state"].tolist(),
                feature_name="observation.state",
                frame_indices=episode["frame_index"].to_numpy(),
                min_run_length=10,
            )

            for issue in sensor_issues:
                issue["episode"] = int(episode_id)
                issue["file"] = str(parquet_path)
                all_issues.append(issue)

    # 5. Return complete dataset report
    return {
        "dataset": str(root),
        "files_scanned": len(parquet_files),
        "rows_scanned": total_rows,
        "episodes_scanned": total_episodes,
        "issue_count": len(all_issues),
        "issues": all_issues,
    }


