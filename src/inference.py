#!/usr/bin/env python3
"""
Inference script for the AI Decision Support System.
Loads trained artifacts and returns a decision for a single input.
"""

import sys
from pathlib import Path
import joblib
import numpy as np

# ---- path-safe imports ----
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from recommender import decision_support


# Feature order MUST match training
FEATURE_COLUMNS = [
    "cost",
    "duration_days",
    "resource_usage",
    "uncertainty",
    "past_success_rate",
    "expected_return",
    "complexity",
    "stakeholder_count",
    "vendor_reliability",
]


def load_artifacts():
    artifacts_dir = BASE_DIR / "artifacts"
    model = joblib.load(artifacts_dir / "risk_model.joblib")
    scaler = joblib.load(artifacts_dir / "scaler.joblib")
    return model, scaler


def predict_single(input_dict: dict) -> dict:
    model, scaler = load_artifacts()

    # Convert input dict → ordered feature array
    import pandas as pd

    x_df = pd.DataFrame([input_dict], columns=FEATURE_COLUMNS)
    x_scaled = scaler.transform(x_df)


    prob = model.predict_proba(x_scaled)[0, 1]
    return decision_support(prob)


if __name__ == "__main__":
    # Example input (can be replaced by real data)
    sample_input = {
        "cost": 42000,
        "duration_days": 180,
        "resource_usage": 0.55,
        "uncertainty": 0.42,
        "past_success_rate": 0.72,
        "expected_return": 0.14,
        "complexity": 6,
        "stakeholder_count": 18,
        "vendor_reliability": 0.81,
    }

    result = predict_single(sample_input)

    print("\n=== DECISION OUTPUT ===")
    for k, v in result.items():
        print(f"{k:<16}: {v}")
