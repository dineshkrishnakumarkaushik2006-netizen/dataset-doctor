
from pathlib import Path
import copy
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from dataset_doctor.analytics.duckdb_engine import (
    discover_parquet_files,
)


REQUIRED_COLUMNS = [
    "episode_index",
    "observation.state",
    "action",
]


def _to_vector(value, column_name):
    """Convert a Parquet vector value into a one-dimensional float array."""
    try:
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None

    if vector.size == 0:
        return None

    if not np.all(np.isfinite(vector)):
        return None

    return vector


def load_episode_arrays(dataset_path):
    """
    Load state/action pairs grouped by episode.

    Returns:
        {
            episode_id: (state_matrix, action_matrix)
        }
    """
    files = discover_parquet_files(dataset_path)

    episode_rows = {}
    state_dimension = None
    action_dimension = None

    for file_path in files:
        frame = pd.read_parquet(file_path)

        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"{file_path} is missing required columns: {missing}"
            )

        for episode_id, state_value, action_value in zip(
            frame["episode_index"],
            frame["observation.state"],
            frame["action"],
        ):
            if pd.isna(episode_id):
                continue

            state = _to_vector(
                state_value,
                "observation.state",
            )
            action = _to_vector(
                action_value,
                "action",
            )

            if state is None or action is None:
                continue

            if state_dimension is None:
                state_dimension = state.size
                action_dimension = action.size

            if state.size != state_dimension:
                raise ValueError(
                    "Inconsistent observation.state dimensions."
                )

            if action.size != action_dimension:
                raise ValueError(
                    "Inconsistent action dimensions."
                )

            episode_key = int(episode_id)

            episode_rows.setdefault(
                episode_key,
                {"states": [], "actions": []},
            )

            episode_rows[episode_key]["states"].append(state)
            episode_rows[episode_key]["actions"].append(action)

    if len(episode_rows) < 3:
        raise ValueError(
            "At least three valid episodes are required "
            "for train/validation/test splitting."
        )

    result = {}

    for episode_id in sorted(episode_rows):
        states = np.stack(
            episode_rows[episode_id]["states"]
        ).astype(np.float32)

        actions = np.stack(
            episode_rows[episode_id]["actions"]
        ).astype(np.float32)

        result[episode_id] = (states, actions)

    return result


def split_episode_ids(
    episode_ids,
    seed=42,
    validation_fraction=0.15,
    test_fraction=0.15,
):
    """Split complete episodes, not individual rows."""
    episode_ids = list(episode_ids)

    if len(episode_ids) < 3:
        raise ValueError(
            "At least three episodes are required."
        )

    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError(
            "Validation and test fractions must be positive."
        )

    if validation_fraction + test_fraction >= 1:
        raise ValueError(
            "Validation and test fractions must sum to less than 1."
        )

    rng = np.random.default_rng(seed)
    shuffled = list(
        rng.permutation(episode_ids)
    )

    test_count = max(
        1,
        round(len(shuffled) * test_fraction),
    )

    validation_count = max(
        1,
        round(len(shuffled) * validation_fraction),
    )

    train_count = (
        len(shuffled) - test_count - validation_count
    )

    if train_count < 1:
        raise ValueError(
            "Not enough episodes for all three splits."
        )

    train_ids = shuffled[:train_count]

    validation_ids = shuffled[
        train_count:train_count + validation_count
    ]

    test_ids = shuffled[
        train_count + validation_count:
    ]

    return {
        "train": sorted(train_ids),
        "validation": sorted(validation_ids),
        "test": sorted(test_ids),
    }


def _combine_episodes(episode_arrays, episode_ids):
    """Combine selected episodes into state/action matrices."""
    states = []
    actions = []

    for episode_id in episode_ids:
        episode_states, episode_actions = episode_arrays[episode_id]

        states.append(episode_states)
        actions.append(episode_actions)

    return (
        np.concatenate(states, axis=0),
        np.concatenate(actions, axis=0),
    )


def prepare_episode_splits(episode_arrays, seed=42):
    """Create train, validation and test arrays without episode leakage."""
    episode_splits = split_episode_ids(
        episode_arrays.keys(),
        seed=seed,
    )

    result = {}

    for split_name, episode_ids in episode_splits.items():
        states, actions = _combine_episodes(
            episode_arrays,
            episode_ids,
        )

        result[split_name] = {
            "states": states,
            "actions": actions,
            "episode_ids": episode_ids,
        }

    return result


def _calculate_metrics(actual, predicted):
    """Calculate action prediction errors in original action units."""
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    errors = actual - predicted

    return {
        "mse": float(np.mean(errors ** 2)),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
    }


def train_behavior_cloning(
    dataset_path,
    output_dir,
    epochs=100,
    patience=12,
    seed=42,
):
    """Train and evaluate an MLP behavior-cloning policy."""
    if epochs < 1 or patience < 1:
        raise ValueError(
            "Epochs and patience must be positive."
        )

    episode_arrays = load_episode_arrays(dataset_path)

    splits = prepare_episode_splits(
        episode_arrays,
        seed=seed,
    )

    x_train = splits["train"]["states"]
    y_train = splits["train"]["actions"]

    x_validation = splits["validation"]["states"]
    y_validation = splits["validation"]["actions"]

    x_test = splits["test"]["states"]
    y_test = splits["test"]["actions"]

    # Fit normalization only on training data.
    state_scaler = StandardScaler()
    action_scaler = StandardScaler()

    x_train_scaled = state_scaler.fit_transform(x_train)
    y_train_scaled = action_scaler.fit_transform(y_train)

    x_validation_scaled = state_scaler.transform(
        x_validation
    )

    y_validation_scaled = action_scaler.transform(
        y_validation
    )

    model = MLPRegressor(
        hidden_layer_sizes=(128, 128),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size=min(256, len(x_train)),
        learning_rate_init=0.001,
        max_iter=1,
        shuffle=True,
        random_state=seed,
        tol=0.0,
    )

    best_model = None
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.partial_fit(
            x_train_scaled,
            y_train_scaled,
        )

        validation_predictions = model.predict(
            x_validation_scaled
        )

        validation_loss = float(
            np.mean(
                (
                    validation_predictions
                    - y_validation_scaled
                ) ** 2
            )
        )

        history.append({
            "epoch": epoch,
            "training_loss": float(model.loss_),
            "validation_loss": validation_loss,
        })

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_model = copy.deepcopy(model)
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    if best_model is None:
        raise RuntimeError(
            "Training did not produce a valid model."
        )

    # Evaluate the best validation checkpoint on held-out episodes.
    x_test_scaled = state_scaler.transform(x_test)

    predicted_test_scaled = best_model.predict(
        x_test_scaled
    )

    predicted_test = action_scaler.inverse_transform(
        np.asarray(predicted_test_scaled).reshape(
            -1,
            y_train.shape[1],
        )
    )

    model_metrics = _calculate_metrics(
        y_test,
        predicted_test,
    )

    # Baseline: always predict the mean training action.
    baseline_prediction = np.tile(
        np.mean(y_train, axis=0),
        (len(y_test), 1),
    )

    baseline_metrics = _calculate_metrics(
        y_test,
        baseline_prediction,
    )

    baseline_mse = baseline_metrics["mse"]

    improvement_percent = (
        (baseline_mse - model_metrics["mse"])
        / baseline_mse
        * 100
        if baseline_mse > 0
        else None
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    policy_path = output_dir / "pusht_bc_policy.joblib"
    metrics_path = output_dir / "metrics.json"

    bundle = {
        "model": best_model,
        "state_scaler": state_scaler,
        "action_scaler": action_scaler,
        "state_dimension": int(x_train.shape[1]),
        "action_dimension": int(y_train.shape[1]),
        "input_name": "observation.state",
        "output_name": "action",
        "architecture": [128, 128],
        "seed": seed,
    }

    joblib.dump(bundle, policy_path)

    report = {
        "project": "Dataset Doctor",
        "experiment": "PushT low-dimensional behavior cloning",
        "dataset": str(Path(dataset_path).resolve()),
        "policy_path": str(policy_path),
        "state_dimension": int(x_train.shape[1]),
        "action_dimension": int(y_train.shape[1]),
        "architecture": {
            "type": "MLP",
            "hidden_layers": [128, 128],
            "activation": "relu",
            "optimizer": "adam",
        },
        "training": {
            "requested_epochs": epochs,
            "completed_epochs": len(history),
            "best_epoch": best_epoch,
            "patience": patience,
            "seed": seed,
        },
        "splits": {
            name: {
                "episode_count": len(values["episode_ids"]),
                "row_count": int(len(values["states"])),
                "episode_ids": [
                    int(value)
                    for value in values["episode_ids"]
                ],
            }
            for name, values in splits.items()
        },
        "test_metrics": {
            "behavior_cloning": model_metrics,
            "mean_action_baseline": baseline_metrics,
            "mse_improvement_percent": (
                float(improvement_percent)
                if improvement_percent is not None
                else None
            ),
        },
        "training_history": history,
    }

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    return report
