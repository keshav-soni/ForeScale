"""Offline replay showing Random Forest autoscaling versus HPA baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoscaler.scaling_policy import ScalingPolicy
from ml.model_registry import MODEL_PATH, load_model
from predictor.features import FEATURE_COLUMNS, build_feature_frame, hpa_desired_replicas


RAW_PATH = Path("data/raw/workload_metrics.csv")


def replay(metrics_path: Path = RAW_PATH, model_path: Path = MODEL_PATH) -> dict:
    raw = pd.read_csv(metrics_path)
    features = build_feature_frame(raw)
    bundle = load_model(model_path)
    model = bundle["model"]

    policy = ScalingPolicy(cooldown_seconds=0)
    rf_late_scale_ups = 0
    hpa_late_scale_ups = 0
    rf_actions = {"scale_up": 0, "scale_down": 0, "hold": 0, "cooldown": 0}

    for index in range(12, len(features) - 5):
        row = features.iloc[index]
        future = features.iloc[index + 5]
        current = int(row["current_replicas"])
        actual_future = hpa_desired_replicas(int(future["current_replicas"]), float(future["cpu_utilization"]))

        rf_prediction = int(round(model.predict(features.iloc[[index]][FEATURE_COLUMNS])[0]))
        hpa_prediction = hpa_desired_replicas(current, float(row["cpu_utilization"]))
        _, action = policy.apply(current, rf_prediction)
        rf_actions[action] = rf_actions.get(action, 0) + 1

        if rf_prediction < actual_future and actual_future > current:
            rf_late_scale_ups += 1
        if hpa_prediction < actual_future and actual_future > current:
            hpa_late_scale_ups += 1

    reduction = 0.0
    if hpa_late_scale_ups:
        reduction = 100 * (hpa_late_scale_ups - rf_late_scale_ups) / hpa_late_scale_ups

    return {
        "random_forest_late_scale_ups": int(rf_late_scale_ups),
        "hpa_late_scale_ups": int(hpa_late_scale_ups),
        "late_scale_up_reduction_percent": round(float(reduction), 2),
        "random_forest_actions": rf_actions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=RAW_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    print(json.dumps(replay(args.metrics, args.model), indent=2))


if __name__ == "__main__":
    main()
