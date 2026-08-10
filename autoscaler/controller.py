"""Autoscaler controller loop.

This can run as a dry-run local process or inside Kubernetes with patch permissions.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import sys

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoscaler.kubernetes_client import DeploymentScaler
from autoscaler.scaling_policy import ScalingPolicy


def load_local_metric_windows(path: Path, window_size: int = 12) -> list[list[dict]]:
    frame = pd.read_csv(path)
    windows = []
    for index in range(window_size, len(frame)):
        windows.append(frame.iloc[index - window_size : index].to_dict(orient="records"))
    return windows


def call_predictor(api_url: str, metrics: list[dict], min_replicas: int, max_replicas: int) -> dict:
    response = requests.post(
        f"{api_url.rstrip('/')}/predict",
        json={"metrics": metrics, "min_replicas": min_replicas, "max_replicas": max_replicas},
        timeout=5,
    )
    response.raise_for_status()
    return response.json()


def run_local_replay(args: argparse.Namespace) -> None:
    policy = ScalingPolicy(args.min_replicas, args.max_replicas, args.cooldown_seconds)
    for metrics in load_local_metric_windows(args.metrics_file):
        current = int(metrics[-1]["current_replicas"])
        prediction = call_predictor(args.predictor_url, metrics, args.min_replicas, args.max_replicas)
        desired, action = policy.apply(current, int(prediction["bounded_replicas"]), datetime.now(timezone.utc))
        print(
            json.dumps(
                {
                    "current_replicas": current,
                    "predicted_replicas": prediction["bounded_replicas"],
                    "desired_replicas": desired,
                    "action": action,
                    "confidence": prediction["confidence"],
                }
            )
        )
        time.sleep(args.sync_period_seconds)


def run_kubernetes_loop(args: argparse.Namespace) -> None:
    scaler = DeploymentScaler(args.namespace, args.deployment)
    policy = ScalingPolicy(args.min_replicas, args.max_replicas, args.cooldown_seconds)
    windows = load_local_metric_windows(args.metrics_file)
    index = 0
    while True:
        metrics = windows[index % len(windows)]
        metrics[-1]["current_replicas"] = scaler.current_replicas()
        prediction = call_predictor(args.predictor_url, metrics, args.min_replicas, args.max_replicas)
        current = scaler.current_replicas()
        desired, action = policy.apply(current, int(prediction["bounded_replicas"]))
        if desired != current:
            scaler.scale(desired)
        print(f"current={current} predicted={prediction['bounded_replicas']} desired={desired} action={action}")
        index += 1
        time.sleep(args.sync_period_seconds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictor-url", default="http://localhost:8000")
    parser.add_argument("--metrics-file", type=Path, default=Path("data/raw/workload_metrics.csv"))
    parser.add_argument("--min-replicas", type=int, default=1)
    parser.add_argument("--max-replicas", type=int, default=20)
    parser.add_argument("--cooldown-seconds", type=int, default=60)
    parser.add_argument("--sync-period-seconds", type=float, default=2)
    parser.add_argument("--mode", choices=["local", "kubernetes"], default="local")
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--deployment", default="demo-api")
    args = parser.parse_args()

    if args.mode == "local":
        run_local_replay(args)
    else:
        run_kubernetes_loop(args)


if __name__ == "__main__":
    main()
