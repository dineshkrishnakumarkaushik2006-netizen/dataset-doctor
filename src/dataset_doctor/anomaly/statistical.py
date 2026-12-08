
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


DEFAULT_THRESHOLD = 3.5
EPSILON = 1e-12


def robust_z_scores(values):
    """
    Calculate robust Z-scores using median and MAD.
    Falls back to IQR when MAD is zero.
    """
    values = np.asarray(values, dtype=float)

    scores = np.zeros(len(values), dtype=float)
    finite_mask = np.isfinite(values)

    if finite_mask.sum() < 3:
        return scores.tolist()

    finite_values = values[finite_mask]

    median = float(np.median(finite_values))
    absolute_deviations = np.abs(finite_values - median)
    mad = float(np.median(absolute_deviations))

    if mad > EPSILON:
        scale = mad / 0.6745
    else:
        q25, q75 = np.percentile(finite_values, [25, 75])
        iqr = float(q75 - q25)
        scale = iqr / 1.349

    if scale > EPSILON:
        scores[finite_mask] = (finite_values - median) / scale
    else:
        differences = finite_values - median
        scores[finite_mask] = np.where(
            np.abs(differences) > EPSILON,
            np.sign(differences) * 1_000_000.0,
            0.0,
        )

    return scores.tolist()


def _vector_matrix(series):
    """Convert a Parquet vector column into a numeric matrix."""
    vectors = []

    for value in series:
        if value is None:
            vectors.append([])
            continue

        vector = np.asarray(value, dtype=float).reshape(-1)
        vectors.append(vector)

    if not vectors:
        return np.empty((0, 0), dtype=float)

    widths = {len(vector) for vector in vectors}

    if len(widths) != 1 or 0 in widths:
        raise ValueError("Inconsistent or empty vector dimensions")

    return np.vstack(vectors)


def _episode_features(episode):
    """Extract statistical features from one robot episode."""
    episode = episode.sort_values("frame_index")

    timestamps = pd.to_numeric(
        episode["timestamp"], errors="coerce"
    ).to_numpy(dtype=float)

    states = _vector_matrix(episode["observation.state"])
    actions = _vector_matrix(episode["action"])

    if len(timestamps) < 2:
        raise ValueError("Episode needs at least two timestamps")

    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Episode contains invalid timestamps")

    if not np.all(np.diff(timestamps) > 0):
        raise ValueError("Episode timestamps must be increasing")

    if len(states) != len(timestamps):
        raise ValueError("State and timestamp counts differ")

    if len(actions) != len(timestamps):
        raise ValueError("Action and timestamp counts differ")

    if not np.all(np.isfinite(states)):
        raise ValueError("Episode contains invalid state values")

    if not np.all(np.isfinite(actions)):
        raise ValueError("Episode contains invalid action values")

    state_changes = np.linalg.norm(np.diff(states, axis=0), axis=1)
    action_magnitudes = np.linalg.norm(actions, axis=1)
    action_changes = np.linalg.norm(np.diff(actions, axis=0), axis=1)

    state_ranges = np.ptp(states, axis=0)

    return {
        "frame_count": int(len(episode)),
        "duration_seconds": float(timestamps[-1] - timestamps[0]),
        "state_step_p95": float(np.percentile(state_changes, 95)),
        "state_step_max": float(np.max(state_changes)),
        "action_magnitude_p95": float(
            np.percentile(action_magnitudes, 95)
        ),
        "action_magnitude_max": float(np.max(action_magnitudes)),
        "action_change_p95": float(np.percentile(action_changes, 95)),
        "state_range_mean": float(np.mean(state_ranges)),
        "state_range_max": float(np.max(state_ranges)),
    }


def load_episode_features(dataset_path):
    """Load data Parquet files and extract one feature row per episode."""
    dataset_path = Path(dataset_path)
    parquet_files = sorted(
        (dataset_path / "data").rglob("*.parquet")
    )

    if not parquet_files:
        raise FileNotFoundError(
            f"No data Parquet files found under {dataset_path / 'data'}"
        )

    frames = [
        pq.read_table(path).to_pandas()
        for path in parquet_files
    ]

    dataset = pd.concat(frames, ignore_index=True)

    required = {
        "episode_index",
        "frame_index",
        "timestamp",
        "observation.state",
        "action",
    }

    missing = required - set(dataset.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    results = []

    for episode_index, episode in dataset.groupby(
        "episode_index", sort=True
    ):
        try:
            features = _episode_features(episode)
            features["episode_index"] = int(episode_index)
            results.append(features)
        except (ValueError, TypeError, IndexError) as error:
            results.append({
                "episode_index": int(episode_index),
                "extraction_error": str(error),
            })

    return results


def detect_statistical_anomalies(
    episode_features,
    threshold=DEFAULT_THRESHOLD,
):
    """
    Compare episodes using robust statistics.

    An episode is suspicious when at least one feature
    exceeds the configured robust Z-score threshold.
    """
    if threshold <= 0:
        raise ValueError("Threshold must be positive")

    valid_episodes = [
        item for item in episode_features
        if "extraction_error" not in item
    ]

    if len(valid_episodes) < 3:
        raise ValueError(
            "At least three valid episodes are required"
        )

    feature_names = [
        "frame_count",
        "duration_seconds",
        "state_step_p95",
        "state_step_max",
        "action_magnitude_p95",
        "action_magnitude_max",
        "action_change_p95",
        "state_range_mean",
        "state_range_max",
    ]

    feature_scores = {}

    for feature_name in feature_names:
        values = [
            item[feature_name] for item in valid_episodes
        ]

        feature_scores[feature_name] = robust_z_scores(values)

    results = []

    for index, episode in enumerate(valid_episodes):
        findings = []

        for feature_name in feature_names:
            score = feature_scores[feature_name][index]

            if abs(score) >= threshold:
                findings.append({
                    "feature": feature_name,
                    "value": episode[feature_name],
                    "robust_z_score": round(score, 4),
                    "direction": (
                        "unusually_high" if score > 0
                        else "unusually_low"
                    ),
                })

        max_score = max(
            (
                abs(feature_scores[name][index])
                for name in feature_names
            ),
            default=0.0,
        )

        results.append({
            "episode_index": episode["episode_index"],
            "status": (
                "suspicious" if findings else "normal"
            ),
            "anomaly_score": round(max_score, 4),
            "findings": findings,
            "features": {
                name: episode[name] for name in feature_names
            },
        })

    return {
        "method": "robust_z_score",
        "threshold": threshold,
        "episodes_analyzed": len(valid_episodes),
        "anomalous_episode_count": sum(
            item["status"] == "suspicious" for item in results
        ),
        "normal_episode_count": sum(
            item["status"] == "normal" for item in results
        ),
        "episodes": results,
        "extraction_errors": [
            {
                "episode_index": item["episode_index"],
                "error": item["extraction_error"],
            }
            for item in episode_features
            if "extraction_error" in item
        ],
    }
