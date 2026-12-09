
from pathlib import Path
import copy
import json

import joblib
import numpy as np

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from dataset_doctor.training.behavior_cloning import (
    load_episode_arrays,
    split_episode_ids,
)


def _combine_episodes(episode_arrays, episode_ids):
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


def _metrics(actual, predicted):
    errors = np.asarray(actual, dtype=np.float64) - np.asarray(
        predicted,
        dtype=np.float64,
    )

    mse = float(np.mean(errors ** 2))

    return {
        "mse": mse,
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(mse)),
    }


def _train_one_policy(
    train_states,
    train_actions,
    validation_states,
    validation_actions,
    test_states,
    test_actions,
    output_path,
    epochs,
    patience,
    seed,
):
    # Each policy fits its own scalers using training data only.
    state_scaler = StandardScaler()
    action_scaler = StandardScaler()

    x_train = state_scaler.fit_transform(train_states)
    y_train = action_scaler.fit_transform(train_actions)

    x_validation = state_scaler.transform(validation_states)
    y_validation = action_scaler.transform(validation_actions)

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
    best_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.partial_fit(x_train, y_train)

        predictions = model.predict(x_validation)

        validation_loss = float(
            np.mean((predictions - y_validation) ** 2)
        )

        history.append({
            "epoch": epoch,
            "training_loss": float(model.loss_),
            "validation_loss": validation_loss,
        })

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_model = copy.deepcopy(model)
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    if best_model is None:
        raise RuntimeError("No valid model checkpoint was produced.")

    # Test only after selecting the best validation checkpoint.
    x_test = state_scaler.transform(test_states)
    scaled_predictions = best_model.predict(x_test)

    predictions = action_scaler.inverse_transform(
        np.asarray(scaled_predictions).reshape(
            -1,
            train_actions.shape[1],
        )
    )

    model_metrics = _metrics(test_actions, predictions)

    # Baseline: always predict the training-set mean action.
    baseline_predictions = np.tile(
        np.mean(train_actions, axis=0),
        (len(test_actions), 1),
    )

    baseline_metrics = _metrics(
        test_actions,
        baseline_predictions,
    )

    bundle = {
        "model": best_model,
        "state_scaler": state_scaler,
        "action_scaler": action_scaler,
        "state_dimension": int(train_states.shape[1]),
        "action_dimension": int(train_actions.shape[1]),
        "input_name": "observation.state",
        "output_name": "action",
        "architecture": [128, 128],
        "seed": seed,
    }

    joblib.dump(bundle, output_path)

    return {
        "policy_path": str(output_path),
        "best_epoch": best_epoch,
        "completed_epochs": len(history),
        "best_validation_mse_scaled": best_loss,
        "test_metrics": model_metrics,
        "mean_action_baseline": baseline_metrics,
        "training_history": history,
    }


def train_raw_filtered_comparison(
    raw_dataset_path,
    filtered_dataset_path,
    output_dir,
    epochs=100,
    patience=12,
    seed=42,
):
    """
    Compare policies trained on raw and filtered demonstrations.

    Both policies use identical validation and test episodes.
    Raw-only episodes are added to the raw policy's training set.
    """
    if epochs < 1 or patience < 1:
        raise ValueError("Epochs and patience must be positive.")

    raw_episodes = load_episode_arrays(raw_dataset_path)
    filtered_episodes = load_episode_arrays(filtered_dataset_path)

    raw_ids = set(raw_episodes)
    filtered_ids = set(filtered_episodes)

    common_ids = sorted(raw_ids & filtered_ids)
    raw_only_ids = sorted(raw_ids - filtered_ids)
    filtered_only_ids = sorted(filtered_ids - raw_ids)

    if len(common_ids) < 3:
        raise ValueError(
            "At least three episode IDs must exist in both datasets."
        )

    if filtered_only_ids:
        raise ValueError(
            "Filtered dataset contains episode IDs missing from raw data: "
            f"{filtered_only_ids[:10]}"
        )

    # Split only common accepted episodes. This guarantees the same
    # validation and test episode IDs for both policies.
    splits = split_episode_ids(
        common_ids,
        seed=seed,
    )

    raw_train_ids = sorted(
        set(splits["train"]) | set(raw_only_ids)
    )

    filtered_train_ids = splits["train"]

    # Use the filtered accepted versions for validation and testing
    # for BOTH policies.
    validation_ids = splits["validation"]
    test_ids = splits["test"]

    raw_train_states, raw_train_actions = _combine_episodes(
        raw_episodes,
        raw_train_ids,
    )

    filtered_train_states, filtered_train_actions = _combine_episodes(
        filtered_episodes,
        filtered_train_ids,
    )

    validation_states, validation_actions = _combine_episodes(
        filtered_episodes,
        validation_ids,
    )

    test_states, test_actions = _combine_episodes(
        filtered_episodes,
        test_ids,
    )

    # Verify whether accepted episodes are unchanged by filtering.
    identical_episode_count = 0
    changed_episode_ids = []

    for episode_id in common_ids:
        raw_states, raw_actions = raw_episodes[episode_id]
        filtered_states, filtered_actions = filtered_episodes[episode_id]

        identical = (
            np.array_equal(raw_states, filtered_states)
            and np.array_equal(raw_actions, filtered_actions)
        )

        if identical:
            identical_episode_count += 1
        else:
            changed_episode_ids.append(int(episode_id))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_result = _train_one_policy(
        train_states=raw_train_states,
        train_actions=raw_train_actions,
        validation_states=validation_states,
        validation_actions=validation_actions,
        test_states=test_states,
        test_actions=test_actions,
        output_path=output_dir / "raw_policy.joblib",
        epochs=epochs,
        patience=patience,
        seed=seed,
    )

    filtered_result = _train_one_policy(
        train_states=filtered_train_states,
        train_actions=filtered_train_actions,
        validation_states=validation_states,
        validation_actions=validation_actions,
        test_states=test_states,
        test_actions=test_actions,
        output_path=output_dir / "filtered_policy.joblib",
        epochs=epochs,
        patience=patience,
        seed=seed,
    )

    raw_mse = raw_result["test_metrics"]["mse"]
    filtered_mse = filtered_result["test_metrics"]["mse"]

    relative_improvement = (
        (raw_mse - filtered_mse) / raw_mse * 100
        if raw_mse > 0
        else None
    )

    report = {
        "experiment": "Raw versus filtered PushT behavior cloning",
        "seed": seed,
        "architecture": {
            "type": "MLPRegressor",
            "hidden_layers": [128, 128],
            "activation": "relu",
            "optimizer": "adam",
        },
        "datasets": {
            "raw_path": str(Path(raw_dataset_path).resolve()),
            "filtered_path": str(
                Path(filtered_dataset_path).resolve()
            ),
        },
        "episode_accounting": {
            "raw_episode_count": len(raw_ids),
            "filtered_episode_count": len(filtered_ids),
            "common_episode_count": len(common_ids),
            "raw_only_quarantined_episode_count": len(raw_only_ids),
            "raw_only_episode_ids": raw_only_ids,
            "filtered_only_episode_ids": filtered_only_ids,
            "accepted_episodes_identical_count": identical_episode_count,
            "accepted_episodes_changed_count": len(changed_episode_ids),
            "changed_episode_ids": changed_episode_ids,
        },
        "splits": {
            "train_common_episode_ids": splits["train"],
            "validation_episode_ids": validation_ids,
            "test_episode_ids": test_ids,
            "raw_training_episode_ids": raw_train_ids,
            "filtered_training_episode_ids": filtered_train_ids,
            "validation_episode_count": len(validation_ids),
            "test_episode_count": len(test_ids),
            "raw_training_rows": int(len(raw_train_states)),
            "filtered_training_rows": int(len(filtered_train_states)),
            "validation_rows": int(len(validation_states)),
            "test_rows": int(len(test_states)),
        },
        "raw_policy": raw_result,
        "filtered_policy": filtered_result,
        "comparison": {
            "raw_test_mse": raw_mse,
            "filtered_test_mse": filtered_mse,
            "filtered_mse_improvement_percent": (
                float(relative_improvement)
                if relative_improvement is not None
                else None
            ),
            "lower_test_mse": (
                "filtered"
                if filtered_mse < raw_mse
                else "raw"
                if raw_mse < filtered_mse
                else "equal"
            ),
        },
    }

    report_path = output_dir / "comparison_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
        report,
        file,
        indent=2,
        default=lambda value: (
        value.item()
        if isinstance(value, np.generic)
        else str(value)
    ),
)

    return report
