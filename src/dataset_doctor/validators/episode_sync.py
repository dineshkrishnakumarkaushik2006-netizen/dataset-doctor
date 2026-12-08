
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def match_timestamps_one_to_one(
    reference_timestamps: list[float] | np.ndarray,
    stream_timestamps: list[float] | np.ndarray,
    tolerance_seconds: float = 0.02,
    stream_offset_seconds: float = 0.0,
) -> dict[str, Any]:
    """
    Match each reference timestamp to at most one stream timestamp.

    stream_offset_seconds is added to stream timestamps before matching.
    Both timestamp arrays must be finite and strictly increasing.
    """
    reference = np.asarray(reference_timestamps, dtype=np.float64)
    stream = np.asarray(stream_timestamps, dtype=np.float64)

    if reference.ndim != 1 or stream.ndim != 1:
        raise ValueError("Timestamp inputs must be one-dimensional.")

    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds cannot be negative.")

    if not np.isfinite(stream_offset_seconds):
        raise ValueError("stream_offset_seconds must be finite.")

    if not np.all(np.isfinite(reference)):
        raise ValueError("Reference timestamps must all be finite.")

    if not np.all(np.isfinite(stream)):
        raise ValueError("Stream timestamps must all be finite.")

    if len(reference) > 1 and np.any(np.diff(reference) <= 0):
        raise ValueError("Reference timestamps must be strictly increasing.")

    if len(stream) > 1 and np.any(np.diff(stream) <= 0):
        raise ValueError("Stream timestamps must be strictly increasing.")

    adjusted_stream = stream + stream_offset_seconds

    matches = []
    unmatched_reference = []
    matched_stream_indices = set()

    stream_cursor = 0

    for reference_index, reference_time in enumerate(reference):
        # Discard stream samples that are already too early to match.
        while (
            stream_cursor < len(adjusted_stream)
            and adjusted_stream[stream_cursor]
            < reference_time - tolerance_seconds
        ):
            stream_cursor += 1

        candidates = []

        if stream_cursor < len(adjusted_stream):
            candidates.append(stream_cursor)

        if stream_cursor + 1 < len(adjusted_stream):
            candidates.append(stream_cursor + 1)

        if not candidates:
            unmatched_reference.append(reference_index)
            continue

        best_index = min(
            candidates,
            key=lambda index: abs(
                adjusted_stream[index] - reference_time
            ),
        )

        signed_offset = float(
            adjusted_stream[best_index] - reference_time
        )

        if abs(signed_offset) <= tolerance_seconds:
            matches.append({
                "reference_index": int(reference_index),
                "stream_index": int(best_index),
                "reference_timestamp": float(reference_time),
                "stream_timestamp": float(adjusted_stream[best_index]),
                "offset_seconds": signed_offset,
                "absolute_error_seconds": abs(signed_offset),
            })

            matched_stream_indices.add(best_index)
            stream_cursor = best_index + 1

        else:
            unmatched_reference.append(reference_index)

    unmatched_stream = [
        index
        for index in range(len(stream))
        if index not in matched_stream_indices
    ]

    offsets = np.asarray(
        [item["offset_seconds"] for item in matches],
        dtype=np.float64,
    )

    absolute_errors = np.abs(offsets)

    drift_slope = None
    drift_ppm = None

    if len(matches) >= 2:
        matched_reference_times = np.asarray(
            [item["reference_timestamp"] for item in matches],
            dtype=np.float64,
        )

        drift_slope = float(
            np.polyfit(matched_reference_times, offsets, 1)[0]
        )
        drift_ppm = drift_slope * 1_000_000

    return {
        "reference_sample_count": len(reference),
        "stream_sample_count": len(stream),
        "matched_sample_count": len(matches),
        "unmatched_reference_count": len(unmatched_reference),
        "unmatched_stream_count": len(unmatched_stream),
        "match_rate": (
            len(matches) / len(reference) if len(reference) else 0.0
        ),
        "matches": matches,
        "unmatched_reference_indices": unmatched_reference,
        "unmatched_stream_indices": unmatched_stream,
        "median_offset_seconds": (
            float(np.median(offsets)) if len(offsets) else None
        ),
        "mean_absolute_error_seconds": (
            float(np.mean(absolute_errors))
            if len(absolute_errors) else None
        ),
        "max_absolute_error_seconds": (
            float(np.max(absolute_errors))
            if len(absolute_errors) else None
        ),
        "drift_slope_seconds_per_second": drift_slope,
        "drift_ppm": drift_ppm,
        "tolerance_seconds": tolerance_seconds,
        "stream_offset_seconds_applied": stream_offset_seconds,
    }


def extract_video_timestamps(video_path: str | Path) -> dict[str, Any]:
    """Decode a video and return its presentation timestamps."""
    import av

    path = Path(video_path)

    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    timestamps = []
    invalid_timestamp_frames = []
    decode_errors = []

    container = av.open(str(path))

    try:
        streams = [
            stream for stream in container.streams
            if stream.type == "video"
        ]

        if not streams:
            raise ValueError(f"No video stream found in {path}")

        stream = streams[0]

        for frame_index, frame in enumerate(container.decode(stream)):
            timestamp = None

            if frame.pts is not None and frame.time_base is not None:
                timestamp = float(frame.pts * frame.time_base)
            elif frame.time is not None:
                timestamp = float(frame.time)

            if timestamp is None or not np.isfinite(timestamp):
                invalid_timestamp_frames.append(frame_index)
                continue

            timestamps.append(timestamp)

    except Exception as exc:
        decode_errors.append(str(exc))

    finally:
        container.close()

    timestamp_array = np.asarray(timestamps, dtype=np.float64)

    if len(timestamp_array) > 1 and np.any(np.diff(timestamp_array) <= 0):
        raise ValueError(
            "Video presentation timestamps are not strictly increasing. "
            "Inspect the video before synchronization."
        )

    return {
        "video_path": str(path),
        "frame_count_with_valid_timestamps": len(timestamp_array),
        "invalid_timestamp_frame_indices": invalid_timestamp_frames,
        "decode_errors": decode_errors,
        "timestamps": timestamp_array.tolist(),
    }


def load_robot_episode_timestamps(
    parquet_path: str | Path,
    episode_index: int,
) -> dict[str, Any]:
    """Load and validate timestamps for one episode from a Parquet shard."""
    import pyarrow.parquet as pq

    path = Path(parquet_path)

    if not path.is_file():
        raise FileNotFoundError(f"Parquet file not found: {path}")

    table = pq.read_table(
        path,
        columns=["episode_index", "timestamp"],
    )

    data = table.to_pandas()

    episode = data.loc[
        data["episode_index"] == episode_index,
        ["timestamp"],
    ].copy()

    if episode.empty:
        raise ValueError(
            f"Episode {episode_index} was not found in {path}"
        )

    episode["timestamp"] = episode["timestamp"].astype("float64")

    if not np.all(np.isfinite(episode["timestamp"].to_numpy())):
        raise ValueError(
            f"Episode {episode_index} contains invalid robot timestamps."
        )

    episode = episode.sort_values("timestamp")

    timestamps = episode["timestamp"].to_numpy(dtype=np.float64)

    if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0):
        raise ValueError(
            f"Episode {episode_index} has duplicate or non-increasing "
            "robot timestamps."
        )

    return {
        "episode_index": int(episode_index),
        "parquet_path": str(path),
        "sample_count": len(timestamps),
        "timestamps": timestamps.tolist(),
    }


def synchronize_episode(
    parquet_path: str | Path,
    video_path: str | Path,
    episode_index: int,
    tolerance_seconds: float = 0.02,
    stream_offset_seconds: float = 0.0,
) -> dict[str, Any]:
    """Run end-to-end robot-to-video timestamp synchronization."""
    robot = load_robot_episode_timestamps(
        parquet_path,
        episode_index,
    )

    video = extract_video_timestamps(video_path)

    alignment = match_timestamps_one_to_one(
        robot["timestamps"],
        video["timestamps"],
        tolerance_seconds=tolerance_seconds,
        stream_offset_seconds=stream_offset_seconds,
    )

    return {
        "episode_index": int(episode_index),
        "robot": {
            "parquet_path": robot["parquet_path"],
            "sample_count": robot["sample_count"],
        },
        "video": {
            "video_path": video["video_path"],
            "frame_count": video["frame_count_with_valid_timestamps"],
            "invalid_timestamp_frame_indices": (
                video["invalid_timestamp_frame_indices"]
            ),
            "decode_errors": video["decode_errors"],
        },
        "synchronization": alignment,
    }
