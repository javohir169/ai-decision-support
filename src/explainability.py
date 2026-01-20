#!/usr/bin/env python3
"""
Model explainability utilities for logistic regression.
"""

import sys
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

# ---- path-safe imports ----
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from inference import FEATURE_COLUMNS


def load_model():
    artifacts_dir = BASE_DIR / "artifacts"
    model = joblib.load(artifacts_dir / "risk_model.joblib")
    return model


def global_feature_importance():
    model = load_model()

    coefs = model.coef_[0]

    importance_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "coefficient": coefs,
        "abs_importance": np.abs(coefs),
    }).sort_values("abs_importance", ascending=False)

    return importance_df

def explain_single(input_dict: dict):
    model = load_model()
    coef = model.coef_[0]

    explanation = []
    for feature, value, weight in zip(FEATURE_COLUMNS, input_dict.values(), coef):
        contribution = value * weight
        explanation.append((feature, contribution))

    explanation.sort(key=lambda x: abs(x[1]), reverse=True)
    return explanation



if __name__ == "__main__":
    df = global_feature_importance()

    print("\n=== GLOBAL FEATURE IMPORTANCE ===")
    for _, row in df.iterrows():
        direction = "↑ increases risk" if row["coefficient"] > 0 else "↓ decreases risk"
        print(
            f"{row['feature']:<20} "
            f"{row['coefficient']:+.4f}  ({direction})"
        )
