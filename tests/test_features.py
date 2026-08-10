from data.generate_workload import generate_workload
from predictor.features import FEATURE_COLUMNS, FeatureConfig, add_training_labels, latest_feature_row


def test_training_features_have_expected_columns() -> None:
    raw = generate_workload(samples=80, seed=7)
    prepared = add_training_labels(raw, FeatureConfig(forecast_horizon_steps=5))

    assert set(FEATURE_COLUMNS).issubset(prepared.columns)
    assert prepared["target_replicas"].min() >= 1
    assert not prepared[FEATURE_COLUMNS].isna().any().any()


def test_latest_feature_row_shape() -> None:
    raw = generate_workload(samples=12, seed=3)
    row = latest_feature_row(raw.to_dict(orient="records"))

    assert list(row.columns) == FEATURE_COLUMNS
    assert len(row) == 1
