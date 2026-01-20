#!/usr/bin/env python3
"""
Visualize logistic regression feature importance.
"""

import sys
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---- path-safe imports ----
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from inference import FEATURE_COLUMNS


def load_model():
    artifacts_dir = BASE_DIR / "artifacts"
    return joblib.load(artifacts_dir / "risk_model.joblib")


def plot_feature_importance():
    model = load_model()
    coefficients = model.coef_[0]

    df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "coefficient": coefficients
    }).sort_values("coefficient")

    plt.figure(figsize=(8, 5))
    plt.barh(df["feature"], df["coefficient"])
    plt.axvline(0)

    plt.title("Logistic Regression Feature Importance")
    plt.xlabel("Coefficient Value (Risk Impact)")
    plt.ylabel("Feature")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_feature_importance()
