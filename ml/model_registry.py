"""Helpers for saving and loading model artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib


MODEL_PATH = Path("models/random_forest_autoscaler.joblib")


def save_model(bundle: dict[str, Any], path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_model(path: Path = MODEL_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"model artifact not found at {path}. Run `python ml/train.py` before serving predictions."
        )
    return joblib.load(path)
