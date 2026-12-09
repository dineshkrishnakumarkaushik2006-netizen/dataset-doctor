

from pathlib import Path

import av
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset_doctor.anomaly.isolation_forest import FEATURE_NAMES
from dataset_doctor.anomaly.statistical import load_episode_features


VIDEO_FEATURE_NAMES = [
    "video_brightness_mean",
    "video_brightness_std",
    "video_contrast_mean",
    "video_frame_change_mean",
    "video_frozen_frame_ratio",
]

MULTIMODAL_FEATURE_NAMES = FEATURE_NAMES + VIDEO_FEATURE_NAMES


def _load_video_metadata(dataset_path, video_key):
    """Load episode-to-video mappings from metadata files once."""
    dataset_path = Path(dataset_path)

    metadata_files = sorted(
        (dataset_path / "meta" / "episodes").rglob("*.parquet")
    )

    if not metadata_files:
        raise FileNotFoundError(
            "Episode metadata Parquet files not found"
        )

    mappings = {}

    chunk_column = f"videos/{video_key}/chunk_index"
    file_column = f"videos/{video_key}/file_index"
    start_column = f"videos/{video_key}/from_timestamp"
    end_column = f"videos/{video_key}/to_timestamp"

    required = [
        "episode_index",
        chunk_column,
        file_column,
        start_column,
        end_column,
    ]

    for metadata_path in metadata_files:
        metadata = pd.read_parquet(metadata_path)

        missing = [
            column for column in required
            if column not in metadata.columns
        ]

        if missing:
            raise ValueError(
                f"Video metadata columns missing: {missing}"
            )

        for _, row in metadata.iterrows():
            try:
                episode_index = int(row["episode_index"])

                chunk_index = int(row[chunk_column])
                file_index = int(row[file_column])

                start = float(row[start_column])
                end = float(row[end_column])

                if not np.isfinite(start) or not np.isfinite(end):
                    raise ValueError("Non-finite episode boundaries")

                if end < start:
                    raise ValueError("Episode end precedes start")

                video_path = (
                    dataset_path
                    / "videos"
                    / video_key
                    / f"chunk-{chunk_index:03d}"
                    / f"file-{file_index:03d}.mp4"
                )

                mappings[episode_index] = {
                    "video_path": video_path,
                    "from_timestamp": start,
                    "to_timestamp": end,
                }

            except (TypeError, ValueError, OverflowError):
                continue

    return mappings


def resolve_episode_video(
    dataset_path,
    episode_index,
    video_key="observation.image",
):
    """Find the video file and time segment belonging to one episode."""
    mappings = _load_video_metadata(dataset_path, video_key)

    episode_index = int(episode_index)

    if episode_index not in mappings:
        raise ValueError(
            f"Episode {episode_index} not found in video metadata"
        )

    result = mappings[episode_index]

    if not result["video_path"].exists():
        raise FileNotFoundError(
            f"Video file not found: {result['video_path']}"
        )

    return result


def _decode_video_once(video_path):
    """
    Decode one complete video and retain lightweight frame information.

    Each frame is converted to a small grayscale image.
    Original full-resolution frames are not retained.
    """
    timestamps = []
    brightness = []
    contrast = []
    small_frames = []

    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError("No video stream found")

        video_stream = container.streams.video[0]

        for frame in container.decode(video_stream):
            if frame.time is None:
                continue

            timestamp = float(frame.time)

            if not np.isfinite(timestamp):
                continue

            gray = frame.to_ndarray(format="gray")

            # Downsample to reduce memory and computation.
            small = gray[::4, ::4].copy()

            if small.size == 0:
                continue

            timestamps.append(timestamp)
            brightness.append(float(np.mean(small)))
            contrast.append(float(np.std(small)))
            small_frames.append(small)

    if not timestamps:
        raise ValueError("Video contains no usable frames")

    return {
        "timestamps": np.asarray(timestamps, dtype=float),
        "brightness": np.asarray(brightness, dtype=float),
        "contrast": np.asarray(contrast, dtype=float),
        "frames": small_frames,
    }


def _summarize_video_segment(
    decoded_video,
    from_timestamp,
    to_timestamp,
    frozen_threshold=1.0,
):
    """Calculate visual statistics for one episode's video segment."""
    timestamps = decoded_video["timestamps"]

    selected_indices = np.flatnonzero(
        (timestamps >= from_timestamp)
        & (timestamps <= to_timestamp)
    )

    selected_count = len(selected_indices)

    if selected_count < 2:
        raise ValueError(
            "Episode video segment contains fewer than two usable frames"
        )

    brightness = decoded_video["brightness"][selected_indices]
    contrast = decoded_video["contrast"][selected_indices]

    selected_frames = [
        decoded_video["frames"][index]
        for index in selected_indices
    ]

    # Compare consecutive frames within this episode only.
    frame_changes = []

    for previous, current in zip(
        selected_frames[:-1],
        selected_frames[1:],
    ):
        if previous.shape != current.shape:
            continue

        difference = float(
            np.mean(
                np.abs(
                    current.astype(np.float32)
                    - previous.astype(np.float32)
                )
            )
        )

        frame_changes.append(difference)

    if not frame_changes:
        raise ValueError(
            "Could not calculate video frame changes"
        )

    frame_changes = np.asarray(frame_changes, dtype=float)

    return {
        "video_frame_count": int(selected_count),
        "video_brightness_mean": float(np.mean(brightness)),
        "video_brightness_std": float(np.std(brightness)),
        "video_contrast_mean": float(np.mean(contrast)),
        "video_frame_change_mean": float(np.mean(frame_changes)),
        "video_frozen_frame_ratio": float(
            np.mean(frame_changes <= frozen_threshold)
        ),
    }


def extract_video_features(
    video_path,
    from_timestamp,
    to_timestamp,
    frozen_threshold=1.0,
):
    """
    Extract visual features from one episode.

    This standalone helper decodes the supplied video once.
    The dataset-level pipeline uses shared decoding instead.
    """
    decoded_video = _decode_video_once(video_path)

    return _summarize_video_segment(
        decoded_video,
        from_timestamp,
        to_timestamp,
        frozen_threshold=frozen_threshold,
    )


def extract_multimodal_features(
    dataset_path,
    video_key="observation.image",
):
    """
    Combine robot and video features for every episode.

    Important optimization:
    Each unique video file is decoded only once, even if
    hundreds of episodes reference that same file.
    """
    dataset_path = Path(dataset_path)

    robot_episodes = load_episode_features(dataset_path)

    # Read all episode-to-video metadata in one pass.
    video_mappings = _load_video_metadata(
        dataset_path,
        video_key,
    )

    results = []

    # Group episodes by their shared video file.
    episodes_by_video = {}

    for robot_episode in robot_episodes:
        episode_index = int(robot_episode["episode_index"])

        if "extraction_error" in robot_episode:
            results.append({
                "episode_index": episode_index,
                "extraction_error": robot_episode["extraction_error"],
            })
            continue

        if episode_index not in video_mappings:
            results.append({
                "episode_index": episode_index,
                "extraction_error": (
                    "Episode not found in video metadata"
                ),
            })
            continue

        metadata = video_mappings[episode_index]
        video_path = metadata["video_path"]

        if not video_path.exists():
            results.append({
                "episode_index": episode_index,
                "extraction_error": (
                    f"Video file not found: {video_path}"
                ),
            })
            continue

        video_key_path = str(video_path)

        episodes_by_video.setdefault(
            video_key_path,
            [],
        ).append({
            "robot_episode": robot_episode,
            "metadata": metadata,
        })

    # Decode every distinct video exactly once.
    decoded_videos = {}

    for video_path, episode_group in episodes_by_video.items():
        try:
            decoded_videos[video_path] = _decode_video_once(
                video_path
            )
        except Exception as error:
            for item in episode_group:
                episode_index = int(
                    item["robot_episode"]["episode_index"]
                )

                results.append({
                    "episode_index": episode_index,
                    "extraction_error": (
                        f"Video decoding failed: {error}"
                    ),
                })

    # Reuse decoded frame data for all episodes in that video.
    for video_path, episode_group in episodes_by_video.items():
        if video_path not in decoded_videos:
            continue

        decoded_video = decoded_videos[video_path]

        for item in episode_group:
            robot_episode = item["robot_episode"]
            metadata = item["metadata"]

            episode_index = int(
                robot_episode["episode_index"]
            )

            try:
                video_features = _summarize_video_segment(
                    decoded_video,
                    metadata["from_timestamp"],
                    metadata["to_timestamp"],
                )

                results.append({
                    **robot_episode,
                    **video_features,
                })

            except Exception as error:
                results.append({
                    "episode_index": episode_index,
                    "extraction_error": str(error),
                })

    results.sort(
        key=lambda item: int(item["episode_index"])
    )

    return results


def build_multimodal_matrix(episode_features):
    """Build a combined numerical matrix from valid episodes."""
    valid_episodes = []
    rows = []

    for episode in episode_features:
        if "extraction_error" in episode:
            continue

        try:
            row = [
                float(episode[name])
                for name in MULTIMODAL_FEATURE_NAMES
            ]
        except (KeyError, TypeError, ValueError):
            continue

        if not np.all(np.isfinite(row)):
            continue

        rows.append(row)
        valid_episodes.append(episode)

    if len(rows) < 3:
        raise ValueError(
            "At least three valid multimodal episodes are required"
        )

    return np.asarray(rows, dtype=float), valid_episodes


def detect_multimodal_anomalies(
    episode_features,
    contamination=0.05,
    n_estimators=300,
    random_state=42,
):
    """Detect unusual episodes using combined robot and video features."""
    if not 0 < contamination <= 0.5:
        raise ValueError(
            "contamination must be greater than 0 and at most 0.5"
        )

    if n_estimators < 1:
        raise ValueError("n_estimators must be at least 1")

    matrix, valid_episodes = build_multimodal_matrix(
        episode_features
    )

    model = make_pipeline(
        StandardScaler(),
        IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples="auto",
            random_state=random_state,
            n_jobs=-1,
        ),
    )

    model.fit(matrix)

    predictions = model.predict(matrix)
    decision_scores = model.decision_function(matrix)
    raw_scores = model.score_samples(matrix)

    results = []

    for index, episode in enumerate(valid_episodes):
        suspicious = int(predictions[index]) == -1

        results.append({
            "episode_index": int(episode["episode_index"]),
            "status": "suspicious" if suspicious else "normal",
            "prediction": int(predictions[index]),
            "decision_score": float(decision_scores[index]),
            "anomaly_score": float(-raw_scores[index]),
            "robot_features": {
                name: float(episode[name])
                for name in FEATURE_NAMES
            },
            "video_features": {
                name: float(episode[name])
                for name in VIDEO_FEATURE_NAMES
            },
        })

    results.sort(
        key=lambda item: item["anomaly_score"],
        reverse=True,
    )

    return {
        "method": "Multimodal Isolation Forest",
        "feature_count": len(MULTIMODAL_FEATURE_NAMES),
        "robot_feature_names": FEATURE_NAMES,
        "video_feature_names": VIDEO_FEATURE_NAMES,
        "model_parameters": {
            "contamination": contamination,
            "n_estimators": n_estimators,
            "random_state": random_state,
            "scaling": "StandardScaler",
        },
        "episodes_analyzed": len(results),
        "anomalous_episode_count": sum(
            item["status"] == "suspicious"
            for item in results
        ),
        "normal_episode_count": sum(
            item["status"] == "normal"
            for item in results
        ),
        "episodes": results,
        "extraction_errors": [
            {
                "episode_index": int(item["episode_index"]),
                "error": item["extraction_error"],
            }
            for item in episode_features
            if "extraction_error" in item
        ],
    }


def analyze_multimodal_dataset(
    dataset_path,
    video_key="observation.image",
    contamination=0.05,
    n_estimators=300,
    random_state=42,
):
    """Run video extraction, feature fusion and anomaly detection."""
    features = extract_multimodal_features(
        dataset_path,
        video_key=video_key,
    )

    return detect_multimodal_anomalies(
        features,
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
    )
