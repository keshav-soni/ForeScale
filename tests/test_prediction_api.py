from fastapi.testclient import TestClient

from data.generate_workload import generate_workload
from ml.train import train_model
from predictor.main import app, get_predictor
from predictor.features import FeatureConfig, add_training_labels


def test_prediction_api_returns_scaling_decision(tmp_path, monkeypatch) -> None:
    raw = generate_workload(samples=160, seed=11)
    prepared = add_training_labels(raw, FeatureConfig())
    dataset = tmp_path / "training.csv"
    model_path = tmp_path / "model.joblib"
    prepared.to_csv(dataset, index=False)
    train_model(dataset, model_path)

    monkeypatch.setattr("ml.model_registry.MODEL_PATH", model_path)
    monkeypatch.setattr("predictor.model_loader.load_model", lambda: __import__("joblib").load(model_path))
    get_predictor.cache_clear()

    client = TestClient(app)
    metrics = raw.tail(12).copy()
    metrics["timestamp"] = metrics["timestamp"].astype(str)
    response = client.post(
        "/predict",
        json={"metrics": metrics.to_dict(orient="records"), "min_replicas": 1, "max_replicas": 20},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["bounded_replicas"] >= 1
    assert payload["decision"] in {"scale_up", "scale_down", "hold"}
