"""Model loading and prediction helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.model_registry import load_model
from predictor.features import FEATURE_COLUMNS


class ReplicaPredictor:
    def __init__(self) -> None:
        self.bundle = load_model()
        self.model = self.bundle["model"]
        self.feature_columns = self.bundle.get("feature_columns", FEATURE_COLUMNS)

    def predict(self, feature_row: pd.DataFrame) -> tuple[int, float]:
        raw_prediction = float(self.model.predict(feature_row[self.feature_columns])[0])
        predicted = max(1, int(round(raw_prediction)))

        feature_values = feature_row[self.feature_columns].to_numpy()
        tree_predictions = np.array([tree.predict(feature_values)[0] for tree in self.model.estimators_])
        disagreement = float(np.std(tree_predictions))
        confidence = max(0.0, min(1.0, 1.0 - disagreement / max(predicted, 1)))
        return predicted, round(confidence, 4)
