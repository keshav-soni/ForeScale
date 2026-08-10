"""Request and response schemas for the prediction API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class MetricPoint(BaseModel):
    timestamp: datetime
    cpu_utilization: float = Field(ge=0, le=100)
    memory_utilization: float = Field(ge=0, le=100)
    requests_per_second: float = Field(ge=0)
    p95_latency_ms: float = Field(ge=0)
    current_replicas: int = Field(ge=1)


class PredictionRequest(BaseModel):
    metrics: list[MetricPoint] = Field(min_length=6)
    min_replicas: int = Field(default=1, ge=1)
    max_replicas: int = Field(default=20, ge=1)


class PredictionResponse(BaseModel):
    predicted_replicas: int
    bounded_replicas: int
    confidence: float
    decision: str
    model_type: str
    feature_count: int
