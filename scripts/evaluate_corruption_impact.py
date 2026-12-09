
from pathlib import Path
import argparse
import copy
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def load_episodes(dataset_path):
    """Load state/action data, grouped by episode."""
    root = Path(dataset_path)

    if not root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}"
        )

    files = sorted(root.rglob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {root}"
        )

    episodes = {}

    state_dimension = None
    action_dimension = None

    for file_path in files:
        frame = pd.read_parquet(file_path)

        required = [
            "episode_index",
            "observation.state",
            "action",
        ]

        missing = [
            column for column in required
            if column not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"{file_path} is missing columns: {missing}"
            )

        for episode_id, state_value, action_value in zip(
            frame["episode_index"],
            frame["observation.state"],
            frame["action"],
        ):
            if pd.isna(episode_id):
                continue

            try:
                state = np.asarray(
                    state_value,
                    dtype=np.float32,
                ).reshape(-1)

                action = np.asarray(
                    action_value,
                    dtype=np.float32,
                ).reshape(-1)
            except (TypeError, ValueError):
                continue

            if (
                state.size == 0
                or action.size == 0
                or not np.all(np.isfinite(state))
                or not np.all(np.isfinite(action))
            ):
                continue

            if state_dimension is None:
                state_dimension = state.size
                action_dimension = action.size

            if (
                state.size != state_dimension
                or action.size != action_dimension
            ):
                raise ValueError(
                    "Inconsistent state/action dimensions."
                )

            episode_id = int(episode_id)

            record = episodes.setdefault(
                episode_id,
                {"states": [], "actions": []},
            )

            record["states"].append(state)
            record["actions"].append(action)

    result = {}

    for episode_id, record in episodes.items():
        if not record["states"]:
            continue

        result[episode_id] = (
            np.stack(record["states"]).astype(np.float32),
            np.stack(record["actions"]).astype(np.float32),
        )

    return result


def make_split(episode_ids, seed=42):
    """Create one deterministic episode-level split."""
    episode_ids = sorted(episode_ids)

    if len(episode_ids) < 3:
        raise ValueError(
            "At least three clean episodes are required."
        )

    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(episode_ids))

    test_count = max(1, round(len(shuffled) * 0.15))
    validation_count = max(1, round(len(shuffled) * 0.15))

    train_count = (
        len(shuffled) - test_count - validation_count
    )

    if train_count < 1:
        raise ValueError("Insufficient episodes for splitting.")

    return {
        "train": [int(x) for x in shuffled[:train_count]],
        "validation": [
            int(x)
            for x in shuffled[
                train_count:train_count + validation_count
            ]
        ],
        "test": [
            int(x)
            for x in shuffled[
                train_count + validation_count:
            ]
        ],
    }


def combine(episodes, episode_ids):
    """Combine selected episodes into model arrays."""
    states = []
    actions = []

    for episode_id in episode_ids:
        if episode_id not in episodes:
            continue

        x, y = episodes[episode_id]

        states.append(x)
        actions.append(y)

    if not states:
        raise ValueError(
            "No usable samples in the selected episodes."
        )

    return (
        np.concatenate(states, axis=0),
        np.concatenate(actions, axis=0),
    )


def metrics(actual, predicted):
    errors = (
        np.asarray(actual, dtype=np.float64)
        - np.asarray(predicted, dtype=np.float64)
    )

    mse = float(np.mean(errors ** 2))

    return {
        "mse": mse,
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(mse)),
    }


def train_policy(
    name,
    training_episodes,
    clean_episodes,
    split,
    output_dir,
    epochs=100,
    patience=12,
    seed=42,
):
    """Train on one condition, validate and test on clean data."""

    train_ids = [
        episode_id
        for episode_id in split["train"]
        if episode_id in training_episodes
    ]

    if len(train_ids) < 3:
        raise ValueError(
            f"{name} has fewer than three usable training episodes."
        )

    x_train, y_train = combine(
        training_episodes,
        train_ids,
    )

    x_validation, y_validation = combine(
        clean_episodes,
        split["validation"],
    )

    x_test, y_test = combine(
        clean_episodes,
        split["test"],
    )

    # Fit scalers using training data only.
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
    best_loss = float("inf")
    best_epoch = 0
    waiting = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.partial_fit(
            x_train_scaled,
            y_train_scaled,
        )

        validation_prediction = model.predict(
            x_validation_scaled
        )

        validation_loss = float(
            np.mean(
                (
                    validation_prediction
                    - y_validation_scaled
                ) ** 2
            )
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
            waiting = 0
        else:
            waiting += 1

        if waiting >= patience:
            break

    if best_model is None:
        raise RuntimeError(
            f"{name} failed to produce a model."
        )

    # All models are evaluated on exactly the same clean test set.
    test_prediction_scaled = best_model.predict(
        state_scaler.transform(x_test)
    )

    test_prediction = action_scaler.inverse_transform(
        np.asarray(test_prediction_scaled).reshape(
            -1,
            y_train.shape[1],
        )
    )

    test_metrics = metrics(
        y_test,
        test_prediction,
    )

    baseline_prediction = np.tile(
        np.mean(y_train, axis=0),
        (len(y_test), 1),
    )

    baseline_metrics = metrics(
        y_test,
        baseline_prediction,
    )

    policy_dir = Path(output_dir)
    policy_dir.mkdir(parents=True, exist_ok=True)

    policy_path = policy_dir / f"{name}_policy.joblib"

    joblib.dump(
        {
            "model": best_model,
            "state_scaler": state_scaler,
            "action_scaler": action_scaler,
            "architecture": [128, 128],
            "seed": seed,
            "training_episodes": train_ids,
            "input_name": "observation.state",
            "output_name": "action",
        },
        policy_path,
    )

    return {
        "training_episode_count": len(train_ids),
        "training_row_count": int(len(x_train)),
        "validation_episode_count": len(split["validation"]),
        "test_episode_count": len(split["test"]),
        "test_row_count": int(len(x_test)),
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "test_metrics": test_metrics,
        "mean_action_baseline": baseline_metrics,
        "policy_path": str(policy_path),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare clean, corrupted and filtered "
            "PushT behavior-cloning policies."
        )
    )

    parser.add_argument(
        "--clean",
        default="datasets/raw/pusht/data",
    )

    parser.add_argument(
        "--corrupted",
        default="experiments/fault_detection/injected_dataset/data",
    )

    parser.add_argument(
        "--filtered",
        default="datasets/day27_filtered/pusht/processed",
    )

    parser.add_argument(
        "--output",
        default="experiments/pusht_training/day27",
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.epochs < 1 or args.patience < 1:
        parser.error("Epochs and patience must be positive.")

    print("\nDAY 27 — CLEAN VS CORRUPTED VS FILTERED")
    print("=" * 65)

    clean = load_episodes(args.clean)
    corrupted = load_episodes(args.corrupted)
    filtered = load_episodes(args.filtered)

    clean_ids = set(clean)
    corrupted_ids = set(corrupted)
    filtered_ids = set(filtered)

    # Use a single split derived from the clean dataset.
    split = make_split(
        clean_ids,
        seed=args.seed,
    )

    # Require every validation and test episode to exist in all
    # three datasets. These episodes are evaluated using clean data.
    evaluation_ids = (
        set(split["validation"])
        | set(split["test"])
    )

    missing_corrupted = evaluation_ids - corrupted_ids
    missing_filtered = evaluation_ids - filtered_ids

    if missing_corrupted or missing_filtered:
        raise ValueError(
            "A shared evaluation episode is missing. "
            f"Missing corrupted: {sorted(missing_corrupted)}; "
            f"missing filtered: {sorted(missing_filtered)}. "
            "Do not silently change the evaluation split."
        )

    print("\nDATASET ACCOUNTING")
    print("=" * 65)
    print(f"Clean episodes:      {len(clean_ids)}")
    print(f"Corrupted episodes:  {len(corrupted_ids)}")
    print(f"Filtered episodes:   {len(filtered_ids)}")
    print(
        "Filtered-only missing episodes: "
        f"{len(clean_ids - filtered_ids)}"
    )

    print("\nSHARED CLEAN EVALUATION SPLIT")
    print("=" * 65)
    for name, ids in split.items():
        print(f"{name.capitalize():12} Episodes: {len(ids):4}")

    print("\nPOLICY TRAINING")
    print("=" * 65)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    policies = {}

    for name, dataset in [
        ("clean", clean),
        ("corrupted", corrupted),
        ("filtered", filtered),
    ]:
        print(f"\nTraining {name} policy...")

        policies[name] = train_policy(
            name=name,
            training_episodes=dataset,
            clean_episodes=clean,
            split=split,
            output_dir=output_dir,
            epochs=args.epochs,
            patience=args.patience,
            seed=args.seed,
        )

        result = policies[name]

        print(
            f"Training episodes: {result['training_episode_count']}"
        )
        print(
            f"Training rows: {result['training_row_count']}"
        )
        print(
            f"Best epoch: {result['best_epoch']}"
        )
        print(
            f"Clean test MSE: "
            f"{result['test_metrics']['mse']:.8f}"
        )

    clean_mse = policies["clean"]["test_metrics"]["mse"]

    comparison = {}

    for name, result in policies.items():
        model_mse = result["test_metrics"]["mse"]

        improvement = (
            (clean_mse - model_mse) / clean_mse * 100
            if clean_mse > 0
            else None
        )

        comparison[name] = {
            "test_mse": model_mse,
            "test_mae": result["test_metrics"]["mae"],
            "test_rmse": result["test_metrics"]["rmse"],
            "mse_change_vs_clean_percent": (
                float(improvement)
                if improvement is not None
                else None
            ),
        }

    report = {
        "experiment": (
            "Clean vs corrupted vs filtered PushT "
            "behavior-cloning evaluation"
        ),
        "seed": args.seed,
        "architecture": [128, 128],
        "evaluation_source": "Original clean PushT data",
        "dataset_episode_counts": {
            "clean": len(clean_ids),
            "corrupted": len(corrupted_ids),
            "filtered": len(filtered_ids),
        },
        "split": split,
        "policies": policies,
        "comparison": comparison,
        "interpretation": (
            "Offline action prediction on identical clean "
            "held-out episodes. This does not establish "
            "closed-loop robot execution performance."
        ),
    }

    report_path = output_dir / "day27_report.json"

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

    print("\nFINAL CLEAN TEST COMPARISON")
    print("=" * 65)
    print(
        f"{'Policy':15} {'MSE':>15} "
        f"{'MAE':>15} {'RMSE':>15}"
    )

    for name, result in comparison.items():
        print(
            f"{name:15} "
            f"{result['test_mse']:15.6f} "
            f"{result['test_mae']:15.6f} "
            f"{result['test_rmse']:15.6f}"
        )

    print("\nARTIFACTS")
    print("=" * 65)

    for name, result in policies.items():
        print(f"{name}: {result['policy_path']}")

    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
