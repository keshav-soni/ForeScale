"""HPA baseline helper used by evaluation and replay."""

from __future__ import annotations

from predictor.features import hpa_desired_replicas


def desired_replicas(current_replicas: int, cpu_utilization: float, target_cpu_utilization: float = 60.0) -> int:
    return hpa_desired_replicas(current_replicas, cpu_utilization, target_cpu_utilization)
