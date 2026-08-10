# Random Forest Predictive Kubernetes Autoscaler

A portfolio-grade ML + infrastructure project that predicts future Kubernetes replica demand before a workload is already overloaded.

The project trains a Random Forest model on workload telemetry, serves predictions through a FastAPI service, and includes both a simulation mode and Kubernetes manifests for a full autoscaling demo.

## What It Does

- Generates realistic workload telemetry with daily seasonality, burst traffic, CPU pressure, memory usage, latency, and replica history.
- Builds time-series features from rolling windows, lag values, calendar signals, and traffic trends.
- Trains a `RandomForestRegressor` to predict the desired replica count several minutes into the future.
- Compares the ML autoscaler against an HPA-style baseline.
- Serves predictions through a REST API.
- Includes an autoscaler loop that can patch Kubernetes Deployment replicas.
- Provides local simulation so the project can be demoed without a cluster.

## Architecture

```mermaid
flowchart LR
  A[Workload Metrics] --> B[Feature Builder]
  B --> C[Random Forest Model]
  C --> D[FastAPI Prediction API]
  D --> E[Autoscaler Controller]
  E --> F[Kubernetes Deployment]
  B --> G[Simulator + Evaluation]
```

## Quick Start

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Generate data, train the model, and evaluate it:

```bash
python data/generate_workload.py
python data/prepare_dataset.py
python ml/train.py
python ml/evaluate.py
python simulator/replay.py
```

Run the prediction API:

```bash
uvicorn predictor.main:app --reload
```

Test a prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/predict_request.json
```

Run tests:

```bash
pytest
```

## Demo Modes

### 1. Local ML Demo

Use this when you want a fast interview demo:

```bash
python data/generate_workload.py
python data/prepare_dataset.py
python ml/train.py
python ml/evaluate.py
```

This produces a trained model in `models/random_forest_autoscaler.joblib` and an evaluation report in `reports/evaluation.json`.

### 2. API Demo

Start the API and send example metrics. The API returns predicted replicas, bounded replicas, a confidence estimate, and a scale decision.

### 3. Kubernetes Demo

Build/push images, apply manifests in `demo/k8s/`, and watch the autoscaler update a deployment.

```bash
kubectl apply -f demo/k8s/
kubectl logs deployment/rf-autoscaler -f
kubectl get deployment demo-api -w
```

## Resume Bullet

Built a Random Forest-based predictive autoscaler for Kubernetes workloads, forecasting replica demand from CPU, memory, request rate, latency, and replica history; exposed predictions through FastAPI and implemented bounded scaling policies with cooldown and stabilization windows.

## Project Layout

```text
data/          Synthetic telemetry generation and dataset preparation
ml/            Training, evaluation, and model metadata
predictor/     FastAPI model-serving service
autoscaler/    Scaling policy and Kubernetes controller loop
simulator/     Offline replay against HPA baseline
demo/          Demo app and Kubernetes manifests
tests/         Focused unit tests
```
