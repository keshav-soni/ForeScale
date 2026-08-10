"""Evaluate Random Forest autoscaling against an HPA-style baseline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

Path("reports/.mplconfig").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("reports/.mplconfig").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model_registry import MODEL_PATH, load_model
from predictor.features import FEATURE_COLUMNS, hpa_desired_replicas


DATASET_PATH = Path("data/processed/autoscaler_training.csv")
REPORT_PATH = Path("reports/evaluation.json")
PLOT_PATH = Path("reports/prediction_vs_actual.png")


def evaluate(dataset_path: Path = DATASET_PATH, model_path: Path = MODEL_PATH) -> dict:
    dataset = pd.read_csv(dataset_path)
    split_index = int(len(dataset) * 0.8)
    test = dataset.iloc[split_index:].copy()
    bundle = load_model(model_path)
    model = bundle["model"]

    rf_predictions = model.predict(test[FEATURE_COLUMNS]).round().astype(int)
    hpa_predictions = hpa_desired_replicas(test["current_replicas"], test["cpu_utilization"]).astype(int).reset_index(drop=True)
    actual = test["target_replicas"].astype(int).reset_index(drop=True)
    current_replicas = test["current_replicas"].astype(int).reset_index(drop=True)

    report = {
        "random_forest": {
            "mae": round(float(mean_absolute_error(actual, rf_predictions)), 4),
            "rmse": round(float(root_mean_squared_error(actual, rf_predictions)), 4),
            "late_scale_ups": int(((rf_predictions < actual.to_numpy()) & (actual.to_numpy() > current_replicas.to_numpy())).sum()),
            "over_provisioned_steps": int((rf_predictions > actual).sum()),
        },
        "hpa_baseline": {
            "mae": round(float(mean_absolute_error(actual, hpa_predictions)), 4),
            "rmse": round(float(root_mean_squared_error(actual, hpa_predictions)), 4),
            "late_scale_ups": int(((hpa_predictions < actual) & (actual > current_replicas)).sum()),
            "over_provisioned_steps": int((hpa_predictions > actual).sum()),
        },
        "samples": int(len(test)),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    plot_count = min(240, len(test))
    plt.figure(figsize=(12, 5))
    plt.plot(actual.iloc[:plot_count].to_numpy(), label="actual future replicas", linewidth=2)
    plt.plot(rf_predictions[:plot_count], label="random forest", linewidth=1.5)
    plt.plot(hpa_predictions.iloc[:plot_count].to_numpy(), label="hpa baseline", linewidth=1.2)
    plt.xlabel("replay step")
    plt.ylabel("replicas")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    plt.close()

    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    report = evaluate(args.dataset, args.model)
    print(json.dumps(report, indent=2))
    print(f"wrote report to {REPORT_PATH}")
    print(f"wrote plot to {PLOT_PATH}")


if __name__ == "__main__":
    main()
