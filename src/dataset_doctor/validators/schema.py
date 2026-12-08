
REQUIRED_COLUMNS = [
    "episode_index",
    "frame_index",
    "timestamp",
    "observation.state",
    "action",
]


def validate_schema(columns):
    available = set(columns)

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in available
    ]

    if missing:
        return [{
            "type": "missing_columns",
            "severity": "error",
            "count": len(missing),
            "missing_columns": missing,
            "message": "Required dataset columns are missing",
        }]

    return []
