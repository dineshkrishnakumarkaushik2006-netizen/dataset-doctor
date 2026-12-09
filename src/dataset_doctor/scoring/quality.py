
from __future__ import annotations

from typing import Any


# Penalty applied when a validator detects a problem.
# Higher weights represent more serious data-quality risks.

VALIDATOR_WEIGHTS = {
    "schema": 30,
    "timestamp": 25,
    "frame": 25,
    "numeric": 20,
    "discontinu": 15,
    "frozen": 12,
    "video": 20,
}

QUALITY_CATEGORIES = [
    {
        "minimum_score": 90,
        "label": "excellent",
    },
    {
        "minimum_score": 75,
        "label": "acceptable",
    },
    {
        "minimum_score": 50,
        "label": "poor",
    },
    {
        "minimum_score": 0,
        "label": "rejected",
    },
]


def get_validator_weight(validator_name: str) -> int:
    """Find the penalty weight for a validator."""

    name = validator_name.lower()

    for keyword, weight in VALIDATOR_WEIGHTS.items():
        if keyword in name:
            return weight

    # Unknown validators receive a conservative default penalty.
    return 10


def get_quality_category(score: float) -> str:
    """Convert a numerical score into a quality category."""

    for category in QUALITY_CATEGORIES:
        if score >= category["minimum_score"]:
            return category["label"]

    return "rejected"


def calculate_episode_quality(
    validator_findings: dict[str, bool],
    validator_errors: list[str] | None = None,
) -> dict[str, Any]:
    """
    Calculate an explainable quality score for one episode.

    Score starts at 100.
    Each flagged validator deducts its configured penalty.
    Final score is bounded between 0 and 100.
    """

    validator_errors = validator_errors or []

    deductions = []
    total_penalty = 0

    for validator_name, flagged in validator_findings.items():
        if not flagged:
            continue

        weight = get_validator_weight(validator_name)
        total_penalty += weight

        deductions.append({
            "validator": validator_name,
            "penalty": weight,
            "reason": (
                f"{validator_name} detected a potential "
                "data-quality problem."
            ),
        })

    score = max(0.0, min(100.0, 100.0 - total_penalty))

    return {
        "quality_score": round(score, 2),
        "quality_category": get_quality_category(score),
        "total_penalty": total_penalty,
        "detected_problem_count": len(deductions),
        "deductions": deductions,
        "validator_errors": sorted(set(validator_errors)),
        "requires_manual_review": bool(validator_errors),
    }


def score_dataset(
    episode_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Calculate quality statistics across all episodes."""

    if not episode_records:
        raise ValueError("Cannot score an empty dataset.")

    scores = [
        float(record["quality_score"])
        for record in episode_records
    ]

    categories = {
        "excellent": 0,
        "acceptable": 0,
        "poor": 0,
        "rejected": 0,
    }

    manual_review_count = 0

    for record in episode_records:
        category = record["quality_category"]

        if category not in categories:
            raise ValueError(
                f"Unknown quality category: {category}"
            )

        categories[category] += 1

        if record.get("requires_manual_review", False):
            manual_review_count += 1

    total = len(episode_records)

    return {
        "total_episodes": total,
        "average_quality_score": round(
            sum(scores) / total,
            2,
        ),
        "minimum_quality_score": round(min(scores), 2),
        "maximum_quality_score": round(max(scores), 2),
        "category_counts": categories,
        "manual_review_count": manual_review_count,
        "manual_review_rate": round(
            manual_review_count / total,
            4,
        ),
    }
