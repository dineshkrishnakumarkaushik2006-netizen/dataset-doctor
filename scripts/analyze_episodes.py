
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "datasets" / "raw" / "pusht"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"
REPORT_PATH = PROJECT_ROOT / "reports" / "day3_analysis.txt"


def load_dataset(dataset_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load all available Parquet data shards and dataset metadata."""
    info_path = dataset_path / "meta" / "info.json"

    if not info_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {info_path}")

    with info_path.open("r", encoding="utf-8") as file:
        info = json.load(file)

    parquet_files = sorted((dataset_path / "data").rglob("*.parquet"))

    if not parquet_files:
        raise FileNotFoundError("No Parquet data files found.")

    frames = [pq.read_table(file).to_pandas() for file in parquet_files]
    dataframe = pd.concat(frames, ignore_index=True)

    return dataframe, info


def expand_vector_column(series: pd.Series, column_name: str) -> np.ndarray:
    """Convert fixed-size vector values into a numeric matrix."""
    try:
        matrix = np.stack(series.to_numpy())
        return matrix.astype(float)
    except (ValueError, TypeError) as error:
        raise ValueError(
            f"Could not convert '{column_name}' into a numeric matrix."
        ) from error


def analyze_episodes(dataframe: pd.DataFrame, expected_fps=None) -> dict:
    """Calculate episode, timestamp, frame and sensor statistics."""
    required = {
        "episode_index",
        "frame_index",
        "timestamp",
        "observation.state",
        "action",
    }

    missing_columns = required - set(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    df = dataframe.copy()
    df = df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)

    state = expand_vector_column(df["observation.state"], "observation.state")
    action = expand_vector_column(df["action"], "action")

    df["state_norm"] = np.linalg.norm(state, axis=1)
    df["action_norm"] = np.linalg.norm(action, axis=1)

    episode_lengths = df.groupby("episode_index").size().sort_index()

    frame_differences = df.groupby("episode_index")["frame_index"].diff()
    timestamp_differences = df.groupby("episode_index")["timestamp"].diff()

    valid_dt = timestamp_differences.dropna()
    valid_dt = valid_dt[valid_dt > 0]

    estimated_fps = (
        float(1.0 / valid_dt.median())
        if not valid_dt.empty
        else None
    )

    expected_dt = 1.0 / float(expected_fps) if expected_fps else None

    if expected_dt is not None and not valid_dt.empty:
        irregular_intervals = int(
            (~np.isclose(valid_dt, expected_dt, rtol=0.01, atol=1e-6)).sum()
        )
    else:
        irregular_intervals = None

    state_missing = int(np.isnan(state).sum())
    action_missing = int(np.isnan(action).sum())
    state_infinite = int(np.isinf(state).sum())
    action_infinite = int(np.isinf(action).sum())

    result = {
        "rows": len(df),
        "episodes": int(df["episode_index"].nunique()),
        "episode_lengths": episode_lengths,
        "shortest_episode": int(episode_lengths.min()),
        "longest_episode": int(episode_lengths.max()),
        "average_episode_length": float(episode_lengths.mean()),
        "duplicate_frame_rows": int(
            df.duplicated(["episode_index", "frame_index"]).sum()
        ),
        "nonconsecutive_frame_transitions": int(
            (frame_differences.dropna() != 1).sum()
        ),
        "nonmonotonic_timestamp_transitions": int(
            (timestamp_differences.dropna() <= 0).sum()
        ),
        "estimated_fps": estimated_fps,
        "expected_fps": float(expected_fps) if expected_fps else None,
        "irregular_timestamp_intervals": irregular_intervals,
        "state_nan_values": state_missing,
        "action_nan_values": action_missing,
        "state_infinite_values": state_infinite,
        "action_infinite_values": action_infinite,
        "state_min": np.nanmin(state, axis=0).tolist(),
        "state_max": np.nanmax(state, axis=0).tolist(),
        "state_mean": np.nanmean(state, axis=0).tolist(),
        "action_min": np.nanmin(action, axis=0).tolist(),
        "action_max": np.nanmax(action, axis=0).tolist(),
        "action_mean": np.nanmean(action, axis=0).tolist(),
        "state_matrix": state,
        "action_matrix": action,
        "dataframe": df,
        "episode_lengths_series": episode_lengths,
        "timestamp_differences": timestamp_differences,
    }

    return result


def create_plots(result: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    episode_lengths = result["episode_lengths_series"]
    df = result["dataframe"]
    state = result["state_matrix"]
    action = result["action_matrix"]

    # Plot 1: Episode lengths
    plt.figure(figsize=(11, 5))
    plt.bar(episode_lengths.index.astype(str), episode_lengths.values)
    plt.title("PushT Episode Lengths")
    plt.xlabel("Episode index")
    plt.ylabel("Number of frames")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "episode_lengths.png", dpi=150)
    plt.close()

    # Plot 2: Timestamp interval distribution
    dt = result["timestamp_differences"].dropna()
    dt = dt[dt > 0]

    plt.figure(figsize=(8, 5))
    if not dt.empty:
        plt.hist(dt, bins=30)
    plt.title("Timestamp Interval Distribution")
    plt.xlabel("Time interval (seconds)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "timestamp_intervals.png", dpi=150)
    plt.close()

    # Plot 3: State trajectory
    plt.figure(figsize=(9, 5))
    plt.plot(state[:, 0], label="State dimension 0")
    if state.shape[1] > 1:
        plt.plot(state[:, 1], label="State dimension 1")
    plt.title("Observation State Across Dataset Rows")
    plt.xlabel("Dataset row")
    plt.ylabel("State value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "state_trajectory.png", dpi=150)
    plt.close()

    # Plot 4: Action trajectory
    plt.figure(figsize=(9, 5))
    plt.plot(action[:, 0], label="Action dimension 0")
    if action.shape[1] > 1:
        plt.plot(action[:, 1], label="Action dimension 1")
    plt.title("Action Values Across Dataset Rows")
    plt.xlabel("Dataset row")
    plt.ylabel("Action value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "action_trajectory.png", dpi=150)
    plt.close()


def write_report(result: dict, info: dict) -> None:
    lines = [
        "DATASET DOCTOR - DAY 3 EXPLORATION",
        "=" * 45,
        f"Dataset: {DATASET_PATH}",
        f"Rows analyzed: {result['rows']}",
        f"Episodes in downloaded shards: {result['episodes']}",
        f"Dataset metadata FPS: {info.get('fps')}",
        f"Estimated FPS from timestamps: {result['estimated_fps']}",
        "",
        "EPISODE STATISTICS",
        f"Shortest episode: {result['shortest_episode']} frames",
        f"Longest episode: {result['longest_episode']} frames",
        f"Average episode length: {result['average_episode_length']:.2f} frames",
        "",
        "FRAME AND TIMESTAMP CHECKS",
        f"Duplicate episode/frame rows: {result['duplicate_frame_rows']}",
        f"Nonconsecutive frame transitions: {result['nonconsecutive_frame_transitions']}",
        f"Nonmonotonic timestamp transitions: {result['nonmonotonic_timestamp_transitions']}",
        f"Irregular timestamp intervals: {result['irregular_timestamp_intervals']}",
        "",
        "DATA QUALITY",
        f"State NaN values: {result['state_nan_values']}",
        f"Action NaN values: {result['action_nan_values']}",
        f"State infinite values: {result['state_infinite_values']}",
        f"Action infinite values: {result['action_infinite_values']}",
        "",
        "STATE STATISTICS",
        f"Min: {result['state_min']}",
        f"Max: {result['state_max']}",
        f"Mean: {result['state_mean']}",
        "",
        "ACTION STATISTICS",
        f"Min: {result['action_min']}",
        f"Max: {result['action_max']}",
        f"Mean: {result['action_mean']}",
        "",
        "NOTE: These statistics cover only the downloaded Parquet shards.",
    ]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    print("Loading PushT dataset...")
    dataframe, info = load_dataset(DATASET_PATH)

    expected_fps = info.get("fps")
    print(f"Loaded {len(dataframe):,} rows.")
    print(f"Metadata FPS: {expected_fps}")

    result = analyze_episodes(dataframe, expected_fps)

    print("\nEPISODE SUMMARY")
    print(f"Episodes: {result['episodes']}")
    print(f"Shortest episode: {result['shortest_episode']}")
    print(f"Longest episode: {result['longest_episode']}")
    print(f"Average episode length: {result['average_episode_length']:.2f}")

    print("\nTIMESTAMP SUMMARY")
    print(f"Estimated FPS: {result['estimated_fps']}")
    print(f"Irregular intervals: {result['irregular_timestamp_intervals']}")

    print("\nDATA QUALITY SUMMARY")
    print(f"Duplicate frame rows: {result['duplicate_frame_rows']}")
    print(f"Nonconsecutive frame transitions: {result['nonconsecutive_frame_transitions']}")
    print(f"Nonmonotonic timestamps: {result['nonmonotonic_timestamp_transitions']}")
    print(f"State NaNs: {result['state_nan_values']}")
    print(f"Action NaNs: {result['action_nan_values']}")
    print(f"State infinite values: {result['state_infinite_values']}")
    print(f"Action infinite values: {result['action_infinite_values']}")

    create_plots(result)
    write_report(result, info)

    print("\nGenerated files:")
    print(f"Report: {REPORT_PATH}")
    for image_path in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"Plot: {image_path}")


if __name__ == "__main__":
    main()
