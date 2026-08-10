"""Train a Random Forest replica-demand model."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model_registry import MODEL_PATH, save_model
from predictor.features import FEATURE_COLUMNS


DATASET_PATH = Path("data/processed/autoscaler_training.csv")


def train_model(dataset_path: Path = DATASET_PATH, model_path: Path = MODEL_PATH) -> dict:
    dataset = pd.read_csv(dataset_path)
    split_index = int(len(dataset) * 0.8)
    train = dataset.iloc[:split_index]
    test = dataset.iloc[split_index:]

    model = RandomForestRegressor(
        n_estimators=250,
        max_depth=14,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train[FEATURE_COLUMNS], train["target_replicas"])

    predictions = model.predict(test[FEATURE_COLUMNS])
    metrics = {
        "test_mae": round(float(mean_absolute_error(test["target_replicas"], predictions)), 4),
        "test_rmse": round(float(root_mean_squared_error(test["target_replicas"], predictions)), 4),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
    }

    bundle = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": metrics,
        "model_type": "RandomForestRegressor",
        "target": "replicas_5_minutes_ahead",
    }
    save_model(bundle, model_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    metrics = train_model(args.dataset, args.model)
    print(f"saved model to {args.model}")
    print(metrics)


if __name__ == "__main__":
    main()
