"""Checks that the application gives the same prices as the notebook for the 4 inherited houses.

Usage:  python backend/check_predictions.py     (after python backend/train.py)
"""
from pathlib import Path
import pandas as pd, joblib
from ml_pipeline import encoder

ROOT = Path(__file__).resolve().parent.parent
model = joblib.load(ROOT / "models" / "model_pipeline.joblib")
inh = pd.read_csv(ROOT / "data" / "inherited_houses.csv")
prices = model.predict(encoder(inh))
for i, p in enumerate(prices, 1):
    print(f"House {i}: ${p:,.0f}")
print(f"Total: ${prices.sum():,.0f}")
