"""Predict traffic demand for a CSV shaped like the challenge test.csv.

    python scripts/predict.py --input examples/sample_input.csv --output predictions.csv

Uses models/ when the weights are there, otherwise downloads them from the Hugging Face Hub.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gridlock import TrafficDemandModel  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--model-dir", default=str(ROOT / "models"))
args = ap.parse_args()

model_dir = Path(args.model_dir)
model = (TrafficDemandModel.load(model_dir) if any(model_dir.glob("catboost_fold*.cbm"))
         else TrafficDemandModel.from_hub())
df = pd.read_csv(args.input)
df["demand"] = model.predict(df)
df.to_csv(args.output, index=False)
print(f"wrote {len(df):,} predictions -> {args.output}")
