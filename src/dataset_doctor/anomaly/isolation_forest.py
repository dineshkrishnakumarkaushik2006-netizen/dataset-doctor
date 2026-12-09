
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest

from dataset_doctor.anomaly.statistical import load_episode_features


FEATURE_NAMES = [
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


def build_feature_matrix(episode_features):
    """
    Convert episode feature dictionaries into a numeric matrix.
    Episodes with extraction errors or invalid values are excluded.
    """
    valid_episodes = []
    rows = []

    for episode in episode_features:
        if "extraction_error" in episode:
            continue

        try:
            row = [
                float(episode[name])
                for name in FEATURE_NAMES
            ]
        except (KeyError, TypeError, ValueError):
            continue

        if not np.all(np.isfinite(row)):
            continue

        rows.append(row)
        valid_episodes.append(episode)

    if len(rows) < 3:
        raise ValueError(
            "Isolation Forest requires at least three valid episodes"
        )

    return np.asarray(rows, dtype=float), valid_episodes


def detect_isolation_forest_anomalies(
    episode_features,
    contamination=0.05,
    n_estimators=300,
    random_state=42,
):
    """
    Detect unusual robot episodes using Isolation Forest.

    Isolation Forest does not require feature standardization.
    Lower decision_function values indicate more unusual episodes.
    """
    if not 0 < contamination <= 0.5:
        raise ValueError(
            "contamination must be greater than 0 and at most 0.5"
        )

    if n_estimators < 1:
        raise ValueError("n_estimators must be at least 1")

    matrix, valid_episodes = build_feature_matrix(
        episode_features
    )

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1,
    )

    model.fit(matrix)

    predictions = model.predict(matrix)
    decision_scores = model.decision_function(matrix)
    raw_scores = model.score_samples(matrix)

    results = []

    for index, episode in enumerate(valid_episodes):
        is_anomaly = int(predictions[index]) == -1

        results.append({
            "episode_index": int(episode["episode_index"]),
            "status": (
                "suspicious" if is_anomaly else "normal"
            ),
            "prediction": int(predictions[index]),
            "decision_score": float(decision_scores[index]),
            "anomaly_score": float(-raw_scores[index]),
            "features": {
                name: float(episode[name])
                for name in FEATURE_NAMES
            },
        })

    results.sort(
        key=lambda item: item["anomaly_score"],
        reverse=True,
    )

    return {
        "method": "IsolationForest",
        "model_parameters": {
            "contamination": contamination,
            "n_estimators": n_estimators,
            "max_samples": "auto",
            "random_state": random_state,
            "feature_names": FEATURE_NAMES,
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


def analyze_dataset(
    dataset_path,
    contamination=0.05,
    n_estimators=300,
    random_state=42,
):
    """Extract episode features and run Isolation Forest."""
    episode_features = load_episode_features(
        Path(dataset_path)
    )

    return detect_isolation_forest_anomalies(
        episode_features,
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
    )
