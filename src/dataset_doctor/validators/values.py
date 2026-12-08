
import numpy as np


def validate_numeric_values(values, feature_name):
    array = np.asarray(values, dtype=float)

    issues = []

    nan_count = int(np.sum(np.isnan(array)))
    infinite_count = int(np.sum(np.isinf(array)))

    if nan_count:
        issues.append({
            "type": "nan_values",
            "severity": "error",
            "feature": feature_name,
            "count": nan_count,
            "message": f"{feature_name} contains NaN values",
        })

    if infinite_count:
        issues.append({
            "type": "infinite_values",
            "severity": "error",
            "feature": feature_name,
            "count": infinite_count,
            "message": f"{feature_name} contains infinite values",
        })

    return issues
