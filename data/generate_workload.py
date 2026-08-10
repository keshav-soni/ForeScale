"""Generate realistic Kubernetes workload telemetry for model training."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predictor.features import hpa_desired_replicas


RAW_PATH = Path("data/raw/workload_metrics.csv")


def generate_workload(samples: int = 2880, interval_minutes: int = 1, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01", periods=samples, freq=f"{interval_minutes}min", tz="UTC")

    minute_of_day = timestamps.hour.to_numpy() * 60 + timestamps.minute.to_numpy()
    daily_peak = np.exp(-((minute_of_day - 13 * 60) ** 2) / (2 * 180**2))
    evening_peak = 0.7 * np.exp(-((minute_of_day - 20 * 60) ** 2) / (2 * 90**2))
    weekly_factor = np.where(timestamps.dayofweek.to_numpy() < 5, 1.0, 0.7)

    base_rps = 120 + 460 * daily_peak + 280 * evening_peak
    noise = rng.normal(0, 28, samples)
    rps = np.maximum(20, (base_rps * weekly_factor) + noise)

    if samples > 240:
        candidate_centers = np.arange(120, samples - 120)
        burst_count = min(len(candidate_centers), max(4, samples // 480))
        burst_centers = rng.choice(candidate_centers, size=burst_count, replace=False)
        for center in burst_centers:
            width = int(rng.integers(12, 45))
            magnitude = float(rng.uniform(180, 420))
            indexes = np.arange(samples)
            rps += magnitude * np.exp(-((indexes - center) ** 2) / (2 * width**2))

    current_replicas = np.zeros(samples, dtype=int)
    cpu = np.zeros(samples)
    memory = np.zeros(samples)
    latency = np.zeros(samples)
    current_replicas[0] = 2

    for idx in range(samples):
        capacity_per_pod = 115
        utilization = 100 * rps[idx] / max(current_replicas[idx - 1] if idx else current_replicas[0], 1) / capacity_per_pod
        cpu[idx] = np.clip(utilization + rng.normal(0, 4), 8, 98)
        memory[idx] = np.clip(35 + (rps[idx] / 22) + rng.normal(0, 3), 25, 95)
        latency[idx] = np.clip(45 + (cpu[idx] ** 1.7 / 35) + max(cpu[idx] - 70, 0) * 2.2 + rng.normal(0, 8), 35, 650)

        if idx < samples - 1:
            desired = hpa_desired_replicas(current_replicas[idx], cpu[idx], target_cpu_utilization=60)
            # Simulate conservative production autoscaling: quick up, slow down.
            if desired > current_replicas[idx]:
                current_replicas[idx + 1] = min(current_replicas[idx] + 2, desired)
            elif idx % 8 == 0:
                current_replicas[idx + 1] = max(current_replicas[idx] - 1, desired)
            else:
                current_replicas[idx + 1] = current_replicas[idx]

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "cpu_utilization": np.round(cpu, 2),
            "memory_utilization": np.round(memory, 2),
            "requests_per_second": np.round(rps, 2),
            "p95_latency_ms": np.round(latency, 2),
            "current_replicas": current_replicas,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=2880)
    parser.add_argument("--interval-minutes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=RAW_PATH)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_workload(args.samples, args.interval_minutes, args.seed)
    frame.to_csv(args.output, index=False)
    print(f"wrote {len(frame):,} rows to {args.output}")


if __name__ == "__main__":
    main()
