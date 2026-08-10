"""FastAPI service for Random Forest replica predictions."""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI

from predictor.features import latest_feature_row
from predictor.model_loader import ReplicaPredictor
from predictor.schemas import PredictionRequest, PredictionResponse


app = FastAPI(title="Random Forest Predictive Autoscaler", version="0.1.0")


@lru_cache
def get_predictor() -> ReplicaPredictor:
    return ReplicaPredictor()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model/info")
def model_info() -> dict:
    predictor = get_predictor()
    return {
        "model_type": predictor.bundle.get("model_type"),
        "target": predictor.bundle.get("target"),
        "metrics": predictor.bundle.get("metrics"),
        "features": predictor.feature_columns,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    predictor = get_predictor()
    metrics = [point.model_dump(mode="json") for point in request.metrics]
    feature_row = latest_feature_row(metrics)
    predicted, confidence = predictor.predict(feature_row)

    bounded = max(request.min_replicas, min(request.max_replicas, predicted))
    current_replicas = request.metrics[-1].current_replicas
    if bounded > current_replicas:
        decision = "scale_up"
    elif bounded < current_replicas:
        decision = "scale_down"
    else:
        decision = "hold"

    return PredictionResponse(
        predicted_replicas=predicted,
        bounded_replicas=bounded,
        confidence=confidence,
        decision=decision,
        model_type=predictor.bundle.get("model_type", "unknown"),
        feature_count=len(predictor.feature_columns),
    )
