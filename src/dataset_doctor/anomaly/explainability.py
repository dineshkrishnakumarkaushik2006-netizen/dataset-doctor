
import numpy as np

from dataset_doctor.anomaly.isolation_forest import FEATURE_NAMES
from dataset_doctor.anomaly.multimodal import (
    VIDEO_FEATURE_NAMES,
    MULTIMODAL_FEATURE_NAMES,
    build_multimodal_matrix,
)


def calculate_robust_deviations(matrix):
    """
    Calculate robust deviation scores for every feature.

    Uses median and MAD, with IQR as a fallback when MAD is zero.
    """
    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2:
        raise ValueError("Feature matrix must be two-dimensional")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Feature matrix contains non-finite values")

    medians = np.median(matrix, axis=0)
    deviations = np.abs(matrix - medians)
    mads = np.median(deviations, axis=0)

    robust_scales = 1.4826 * mads
    scale_methods = []

    for column_index in range(matrix.shape[1]):
        if robust_scales[column_index] > 1e-12:
            scale_methods.append("MAD")
            continue

        q25, q75 = np.percentile(
            matrix[:, column_index],
            [25, 75],
        )

        iqr_scale = (q75 - q25) / 1.349

        if iqr_scale > 1e-12:
            robust_scales[column_index] = iqr_scale
            scale_methods.append("IQR")
        else:
            robust_scales[column_index] = 1.0
            scale_methods.append("zero_dispersion_fallback")

    signed_scores = (matrix - medians) / robust_scales

    for column_index, method in enumerate(scale_methods):
        if method == "zero_dispersion_fallback":
            signed_scores[:, column_index] = np.where(
                deviations[:, column_index] <= 1e-12,
                0.0,
                np.sign(
                    matrix[:, column_index] - medians[column_index]
                ) * 10.0,
            )

    return {
        "signed_scores": signed_scores,
        "absolute_scores": np.abs(signed_scores),
        "medians": medians,
        "scales": robust_scales,
        "scale_methods": scale_methods,
    }


def explain_multimodal_anomalies(
    episode_features,
    model_report,
    top_k=5,
):
    """
    Explain suspicious episodes using robust feature deviations.

    These explanations identify unusual measurements.
    They do not establish causality or reproduce the exact
    internal decision process of Isolation Forest.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    matrix, valid_episodes = build_multimodal_matrix(
        episode_features
    )

    deviation_data = calculate_robust_deviations(matrix)

    absolute_scores = deviation_data["absolute_scores"]
    signed_scores = deviation_data["signed_scores"]
    medians = deviation_data["medians"]
    scale_methods = deviation_data["scale_methods"]

    model_results = {
        int(item["episode_index"]): item
        for item in model_report["episodes"]
    }

    robot_indices = [
        index
        for index, name in enumerate(MULTIMODAL_FEATURE_NAMES)
        if name in FEATURE_NAMES
    ]

    video_indices = [
        index
        for index, name in enumerate(MULTIMODAL_FEATURE_NAMES)
        if name in VIDEO_FEATURE_NAMES
    ]

    explained_episodes = []

    for row_index, episode in enumerate(valid_episodes):
        episode_index = int(episode["episode_index"])

        model_result = model_results.get(
            episode_index,
            {},
        )

        feature_explanations = []

        for column_index, feature_name in enumerate(
            MULTIMODAL_FEATURE_NAMES
        ):
            value = float(matrix[row_index, column_index])
            median = float(medians[column_index])

            signed_score = float(
                signed_scores[row_index, column_index]
            )

            absolute_score = float(
                absolute_scores[row_index, column_index]
            )

            group = (
                "robot"
                if feature_name in FEATURE_NAMES
                else "video"
            )

            feature_explanations.append({
                "feature": feature_name,
                "group": group,
                "value": value,
                "dataset_median": median,
                "signed_robust_z_score": signed_score,
                "absolute_robust_z_score": absolute_score,
                "scale_method": scale_methods[column_index],
                "direction": (
                    "above_typical"
                    if signed_score > 0
                    else "below_typical"
                    if signed_score < 0
                    else "typical"
                ),
            })

        feature_explanations.sort(
            key=lambda item: item["absolute_robust_z_score"],
            reverse=True,
        )

        robot_score = float(
            np.mean(
                absolute_scores[row_index, robot_indices]
            )
        )

        video_score = float(
            np.mean(
                absolute_scores[row_index, video_indices]
            )
        )

        if robot_score > video_score * 1.2:
            strongest_group = "robot"
        elif video_score > robot_score * 1.2:
            strongest_group = "video"
        else:
            strongest_group = "both"

        top_features = feature_explanations[:top_k]

        explanations = [
            (
                f"{item['feature']} is "
                f"{item['direction'].replace('_', ' ')} "
                f"(robust deviation: "
                f"{item['absolute_robust_z_score']:.2f})"
            )
            for item in top_features
            if item["direction"] != "typical"
        ]

        explained_episodes.append({
            "episode_index": episode_index,
            "model_status": model_result.get(
                "status",
                "not_scored",
            ),
            "model_anomaly_score": model_result.get(
                "anomaly_score"
            ),
            "robot_deviation_score": robot_score,
            "video_deviation_score": video_score,
            "strongest_deviation_group": strongest_group,
            "top_unusual_features": top_features,
            "feature_deviations": feature_explanations,
            "explanation": explanations,
        })

    explained_episodes.sort(
        key=lambda item: (
            item["model_anomaly_score"]
            if item["model_anomaly_score"] is not None
            else float("-inf")
        ),
        reverse=True,
    )

    suspicious_episodes = [
        item
        for item in explained_episodes
        if item["model_status"] == "suspicious"
    ]

    # Summarize deviations across all features of suspicious episodes.
    feature_summary = []

    if suspicious_episodes:
        for feature_name in MULTIMODAL_FEATURE_NAMES:
            values = []

            for episode in suspicious_episodes:
                matching = next(
                    (
                        item
                        for item in episode["feature_deviations"]
                        if item["feature"] == feature_name
                    ),
                    None,
                )

                if matching is not None:
                    values.append(
                        matching["absolute_robust_z_score"]
                    )

            if values:
                feature_summary.append({
                    "feature": feature_name,
                    "mean_deviation_among_suspicious_episodes": float(
                        np.mean(values)
                    ),
                })

    feature_summary.sort(
        key=lambda item: item[
            "mean_deviation_among_suspicious_episodes"
        ],
        reverse=True,
    )

    return {
        "method": "Robust statistical explainability",
        "explanation_type": (
            "Feature deviation indicators, not causal attribution"
        ),
        "reference_population": "All valid episodes",
        "episode_count": len(explained_episodes),
        "suspicious_episode_count": len(suspicious_episodes),
        "feature_count": len(MULTIMODAL_FEATURE_NAMES),
        "scoring_method": {
            "primary": "Median absolute deviation (MAD)",
            "fallback": "Interquartile range (IQR)",
            "zero_dispersion": (
                "Non-median values receive a signed score of 10"
            ),
        },
        "feature_summary": feature_summary,
        "episodes": explained_episodes,
        "extraction_errors": model_report.get(
            "extraction_errors",
            [],
        ),
    }
