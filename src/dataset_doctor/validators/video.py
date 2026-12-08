
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _normalize_frame(frame: np.ndarray, size: int = 64) -> np.ndarray:
    """Convert a frame to a small, comparable grayscale representation."""
    array = np.asarray(frame)

    if array.ndim == 3:
        # RGB-like image: approximate grayscale.
        array = array[..., :3].astype(np.float32).mean(axis=2)
    elif array.ndim != 2:
        raise ValueError("Frame must be a 2D grayscale or 3D color array.")

    if array.size == 0:
        raise ValueError("Frame is empty.")

    height, width = array.shape
    y_indices = np.linspace(0, height - 1, min(size, height)).astype(int)
    x_indices = np.linspace(0, width - 1, min(size, width)).astype(int)

    small = array[np.ix_(y_indices, x_indices)]
    return small.astype(np.float32)


def analyze_frame_sequence(
    frames: list[np.ndarray],
    timestamps: list[float],
    expected_fps: float | None = None,
    frozen_run_length: int = 10,
    near_duplicate_threshold: float = 0.5,
    timestamp_tolerance_ratio: float = 0.25,
) -> dict[str, Any]:
    """
    Analyze decoded frames for duplicates, frozen segments and timestamp gaps.

    near_duplicate_threshold is the mean absolute grayscale pixel difference
    on normalized 64x64 frames. It is a diagnostic threshold, not a universal
    definition of a frozen camera.
    """
    if len(frames) != len(timestamps):
        raise ValueError("frames and timestamps must have equal lengths.")

    if frozen_run_length < 2:
        raise ValueError("frozen_run_length must be at least 2.")

    if near_duplicate_threshold < 0:
        raise ValueError("near_duplicate_threshold cannot be negative.")

    if timestamp_tolerance_ratio < 0:
        raise ValueError("timestamp_tolerance_ratio cannot be negative.")

    if expected_fps is not None and expected_fps <= 0:
        raise ValueError("expected_fps must be positive.")

    normalized = [_normalize_frame(frame) for frame in frames]

    exact_duplicates = []
    frozen_segments = []
    timestamp_issues = []
    frame_differences = []

    # Compare consecutive frames.
    for index in range(1, len(normalized)):
        previous = normalized[index - 1]
        current = normalized[index]

        if previous.shape != current.shape:
            difference = float("inf")
        else:
            difference = float(np.mean(np.abs(current - previous)))

        frame_differences.append(difference)

        if np.array_equal(previous, current):
            exact_duplicates.append(index)

    # Find consecutive low-motion runs.
    # A run of N similar transitions spans N+1 frames.
    run_start = None

    for transition_index, difference in enumerate(frame_differences):
        is_frozen_transition = difference <= near_duplicate_threshold

        if is_frozen_transition:
            if run_start is None:
                run_start = transition_index
        else:
            if run_start is not None:
                transition_count = transition_index - run_start
                if transition_count >= frozen_run_length:
                    frozen_segments.append({
                        "start_frame": run_start,
                        "end_frame": transition_index,
                        "transition_count": transition_count,
                    })
                run_start = None

    if run_start is not None:
        transition_count = len(frame_differences) - run_start
        if transition_count >= frozen_run_length:
            frozen_segments.append({
                "start_frame": run_start,
                "end_frame": len(frames) - 1,
                "transition_count": transition_count,
            })

    # Timestamp validation.
    valid_timestamp_count = 0
    previous_valid = None
    expected_interval = (
        1.0 / expected_fps if expected_fps is not None else None
    )

    for index, timestamp in enumerate(timestamps):
        if not np.isfinite(timestamp):
            timestamp_issues.append({
                "frame": index,
                "type": "invalid_timestamp",
                "value": str(timestamp),
            })
            previous_valid = None
            continue

        valid_timestamp_count += 1

        if previous_valid is not None:
            previous_index, previous_timestamp = previous_valid
            delta = float(timestamp - previous_timestamp)

            if delta == 0:
                timestamp_issues.append({
                    "frame": index,
                    "type": "duplicate_timestamp",
                    "previous_frame": previous_index,
                    "delta_seconds": delta,
                })
            elif delta < 0:
                timestamp_issues.append({
                    "frame": index,
                    "type": "backwards_timestamp",
                    "previous_frame": previous_index,
                    "delta_seconds": delta,
                })
            elif expected_interval is not None:
                if delta > expected_interval * 1.5:
                    timestamp_issues.append({
                        "frame": index,
                        "type": "potential_dropped_frame",
                        "previous_frame": previous_index,
                        "delta_seconds": delta,
                        "expected_interval": expected_interval,
                    })
                elif abs(delta - expected_interval) > (
                    expected_interval * timestamp_tolerance_ratio
                ):
                    timestamp_issues.append({
                        "frame": index,
                        "type": "irregular_frame_interval",
                        "previous_frame": previous_index,
                        "delta_seconds": delta,
                        "expected_interval": expected_interval,
                    })

        previous_valid = (index, float(timestamp))

    return {
        "frame_count": len(frames),
        "valid_timestamp_count": valid_timestamp_count,
        "duplicate_frame_count": len(exact_duplicates),
        "duplicate_frame_indices": exact_duplicates,
        "frozen_segment_count": len(frozen_segments),
        "frozen_segments": frozen_segments,
        "timestamp_issue_count": len(timestamp_issues),
        "timestamp_issues": timestamp_issues,
        "expected_fps": expected_fps,
        "near_duplicate_threshold": near_duplicate_threshold,
        "frozen_run_length": frozen_run_length,
    }


def validate_video_file(
    video_path: str | Path,
    expected_fps: float | None = None,
    frozen_run_length: int = 10,
    near_duplicate_threshold: float = 0.5,
) -> dict[str, Any]:
    """Decode and analyze one video file using PyAV."""
    import av

    path = Path(video_path)

    result: dict[str, Any] = {
        "video_path": str(path),
        "status": "ok",
        "issues": [],
    }

    try:
        container = av.open(str(path))
    except Exception as exc:
        result["status"] = "decode_error"
        result["issues"].append({
            "type": "video_open_failed",
            "message": str(exc),
        })
        return result

    frames = []
    timestamps = []
    decode_errors = []

    try:
        video_streams = [
            stream for stream in container.streams
            if stream.type == "video"
        ]

        if not video_streams:
            result["status"] = "invalid_video"
            result["issues"].append({
                "type": "no_video_stream",
                "message": "No video stream found.",
            })
            return result

        stream = video_streams[0]

        if expected_fps is None and stream.average_rate:
            detected_fps = float(stream.average_rate)
        else:
            detected_fps = expected_fps

        result["detected_fps"] = (
            float(stream.average_rate)
            if stream.average_rate else None
        )
        result["codec"] = stream.codec_context.name
        result["width"] = stream.codec_context.width
        result["height"] = stream.codec_context.height

        try:
            for frame in container.decode(stream):
                try:
                    frames.append(frame.to_ndarray(format="rgb24"))

                    if frame.pts is not None and frame.time_base is not None:
                        timestamps.append(
                            float(frame.pts * frame.time_base)
                        )
                    elif frame.time is not None:
                        timestamps.append(float(frame.time))
                    else:
                        timestamps.append(float("nan"))

                except Exception as exc:
                    decode_errors.append({
                        "type": "frame_decode_error",
                        "frame": len(frames),
                        "message": str(exc),
                    })

        except Exception as exc:
            decode_errors.append({
                "type": "stream_decode_error",
                "message": str(exc),
            })

        if not frames:
            result["status"] = "empty_or_undecodable"
            result["issues"].extend(decode_errors)
            result["issues"].append({
                "type": "no_decodable_frames",
                "message": "The video produced no decodable frames.",
            })
            return result

        analysis = analyze_frame_sequence(
            frames=frames,
            timestamps=timestamps,
            expected_fps=detected_fps,
            frozen_run_length=frozen_run_length,
            near_duplicate_threshold=near_duplicate_threshold,
        )

        result["analysis"] = analysis
        result["issues"].extend(decode_errors)

        if analysis["duplicate_frame_count"]:
            result["issues"].append({
                "type": "duplicate_frames_detected",
                "count": analysis["duplicate_frame_count"],
            })

        if analysis["frozen_segment_count"]:
            result["issues"].append({
                "type": "frozen_video_segments_detected",
                "count": analysis["frozen_segment_count"],
            })

        if analysis["timestamp_issue_count"]:
            result["issues"].append({
                "type": "timestamp_integrity_problems",
                "count": analysis["timestamp_issue_count"],
            })

        if decode_errors:
            result["status"] = "completed_with_decode_errors"

        return result

    except Exception as exc:
        result["status"] = "analysis_error"
        result["issues"].append({
            "type": "video_analysis_failed",
            "message": str(exc),
        })
        return result

    finally:
        container.close()


def validate_video_directory(
    dataset_path: str | Path,
    expected_fps: float | None = None,
) -> dict[str, Any]:
    """Scan a dataset for video files and validate each one."""
    root = Path(dataset_path)

    extensions = {".mp4", ".mkv", ".avi", ".mov"}
    video_paths = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )

    results = [
        validate_video_file(
            path,
            expected_fps=expected_fps,
        )
        for path in video_paths
    ]

    return {
        "dataset_path": str(root),
        "video_count": len(results),
        "videos": results,
        "summary": {
            "success": sum(item["status"] == "ok" for item in results),
            "failed": sum(item["status"] != "ok" for item in results),
            "videos_with_issues": sum(
                bool(item["issues"]) for item in results
            ),
        },
        "message": (
            "No video files found."
            if not results else "Video scan completed."
        ),
    }
