"""Prepare model-ready autoscaling dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predictor.features import FEATURE_COLUMNS, FeatureConfig, add_training_labels


RAW_PATH = Path("data/raw/workload_metrics.csv")
PROCESSED_PATH = Path("data/processed/autoscaler_training.csv")


def prepare_dataset(input_path: Path = RAW_PATH, output_path: Path = PROCESSED_PATH) -> pd.DataFrame:
    raw = pd.read_csv(input_path)
    config = FeatureConfig()
    prepared = add_training_labels(raw, config)
    columns = ["timestamp", *FEATURE_COLUMNS, "target_replicas"]
    prepared = prepared[columns]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(output_path, index=False)
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=RAW_PATH)
    parser.add_argument("--output", type=Path, default=PROCESSED_PATH)
    args = parser.parse_args()

    prepared = prepare_dataset(args.input, args.output)
    print(f"wrote {len(prepared):,} rows with {len(FEATURE_COLUMNS)} features to {args.output}")


if __name__ == "__main__":
    main()
