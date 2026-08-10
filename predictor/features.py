"""Shared feature engineering for training, serving, and simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


BASE_COLUMNS = [
    "timestamp",
    "cpu_utilization",
    "memory_utilization",
    "requests_per_second",
    "p95_latency_ms",
    "current_replicas",
]

FEATURE_COLUMNS = [
    "cpu_utilization",
    "memory_utilization",
    "requests_per_second",
    "p95_latency_ms",
    "current_replicas",
    "hour",
    "day_of_week",
    "is_business_hour",
    "cpu_roll_3",
    "cpu_roll_6",
    "cpu_roll_12",
    "cpu_max_6",
    "memory_roll_6",
    "rps_roll_3",
    "rps_roll_6",
    "rps_roll_12",
    "rps_trend_3",
    "rps_trend_6",
    "latency_roll_6",
    "latency_trend_3",
    "replicas_lag_1",
    "replicas_lag_3",
    "cpu_lag_1",
    "rps_lag_1",
]


@dataclass(frozen=True)
class FeatureConfig:
    """Controls how labels are created for predictive autoscaling."""

    target_cpu_utilization: float = 60.0
    forecast_horizon_steps: int = 5
    min_replicas: int = 1
    max_replicas: int = 20


def validate_metrics_frame(frame: pd.DataFrame) -> None:
    missing = sorted(set(BASE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"metrics frame is missing required columns: {missing}")


def hpa_desired_replicas(
    current_replicas: pd.Series | np.ndarray | float,
    cpu_utilization: pd.Series | np.ndarray | float,
    target_cpu_utilization: float = 60.0,
    min_replicas: int = 1,
    max_replicas: int = 20,
) -> pd.Series | int:
    """Approximate Kubernetes HPA replica math for CPU utilization."""

    desired = np.ceil(np.asarray(current_replicas, dtype=float) * np.asarray(cpu_utilization, dtype=float) / target_cpu_utilization)
    desired = np.clip(desired, min_replicas, max_replicas)
    if desired.ndim == 0:
        return int(desired) if not np.isnan(desired) else min_replicas
    return pd.Series(desired)


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    timestamps = pd.to_datetime(enriched["timestamp"], utc=True)
    enriched["timestamp"] = timestamps
    enriched["hour"] = timestamps.dt.hour
    enriched["day_of_week"] = timestamps.dt.dayofweek
    enriched["is_business_hour"] = ((enriched["hour"] >= 9) & (enriched["hour"] <= 17)).astype(int)
    return enriched


def build_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Create rolling and lagged features from raw metrics."""

    validate_metrics_frame(frame)
    enriched = add_time_features(frame).sort_values("timestamp").reset_index(drop=True)

    enriched["cpu_roll_3"] = enriched["cpu_utilization"].rolling(3, min_periods=1).mean()
    enriched["cpu_roll_6"] = enriched["cpu_utilization"].rolling(6, min_periods=1).mean()
    enriched["cpu_roll_12"] = enriched["cpu_utilization"].rolling(12, min_periods=1).mean()
    enriched["cpu_max_6"] = enriched["cpu_utilization"].rolling(6, min_periods=1).max()

    enriched["memory_roll_6"] = enriched["memory_utilization"].rolling(6, min_periods=1).mean()

    enriched["rps_roll_3"] = enriched["requests_per_second"].rolling(3, min_periods=1).mean()
    enriched["rps_roll_6"] = enriched["requests_per_second"].rolling(6, min_periods=1).mean()
    enriched["rps_roll_12"] = enriched["requests_per_second"].rolling(12, min_periods=1).mean()
    enriched["rps_trend_3"] = enriched["requests_per_second"] - enriched["requests_per_second"].shift(3)
    enriched["rps_trend_6"] = enriched["requests_per_second"] - enriched["requests_per_second"].shift(6)

    enriched["latency_roll_6"] = enriched["p95_latency_ms"].rolling(6, min_periods=1).mean()
    enriched["latency_trend_3"] = enriched["p95_latency_ms"] - enriched["p95_latency_ms"].shift(3)

    enriched["replicas_lag_1"] = enriched["current_replicas"].shift(1)
    enriched["replicas_lag_3"] = enriched["current_replicas"].shift(3)
    enriched["cpu_lag_1"] = enriched["cpu_utilization"].shift(1)
    enriched["rps_lag_1"] = enriched["requests_per_second"].shift(1)

    numeric_columns = [column for column in FEATURE_COLUMNS if column in enriched.columns]
    enriched[numeric_columns] = enriched[numeric_columns].ffill().bfill()
    return enriched


def add_training_labels(frame: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Add future desired replicas as the supervised-learning target."""

    labeled = build_feature_frame(frame)
    future_cpu = labeled["cpu_utilization"].shift(-config.forecast_horizon_steps)
    future_replicas = labeled["current_replicas"].shift(-config.forecast_horizon_steps)
    labeled["target_replicas"] = hpa_desired_replicas(
        future_replicas,
        future_cpu,
        config.target_cpu_utilization,
        config.min_replicas,
        config.max_replicas,
    )
    labeled = labeled.dropna(subset=["target_replicas"]).reset_index(drop=True)
    labeled["target_replicas"] = labeled["target_replicas"].astype(int)
    return labeled


def features_and_target(frame: pd.DataFrame, config: FeatureConfig) -> tuple[pd.DataFrame, pd.Series]:
    labeled = add_training_labels(frame, config)
    return labeled[FEATURE_COLUMNS], labeled["target_replicas"]


def latest_feature_row(metrics: Iterable[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(metrics)
    features = build_feature_frame(frame)
    return features[FEATURE_COLUMNS].tail(1)
