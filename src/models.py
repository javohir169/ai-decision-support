#!/usr/bin/env python3
"""
Model training and evaluation.
Trains multiple classifiers and compares performance.
"""

from typing import Dict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from preprocessing import (
    load_dataset,
    split_data,
    scale_features,
)
from pathlib import Path


# -------------------------
# Model factory
# -------------------------
def get_models(random_state: int = 42):
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_state,
        ),
    }


# -------------------------
# Evaluation
# -------------------------
def evaluate_model(model, X, y) -> Dict[str, float]:
    y_pred = model.predict(X)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X)[:, 1]
    else:
        y_prob = None

    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
    }

    if y_prob is not None:
        metrics["roc_auc"] = roc_auc_score(y, y_prob)

    return metrics


# -------------------------
# Training loop
# -------------------------
def train_and_evaluate():
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_PATH = BASE_DIR / "data" / "synthetic_data.csv"

    df = load_dataset(DATA_PATH)
    train_df, val_df, test_df = split_data(df)

    Xtr, ytr, Xv, yv, Xte, yte, scaler = scale_features(
        train_df, val_df, test_df
    )

    models = get_models()
    results = {}

    for name, model in models.items():
        print(f"\nTraining model: {name}")
        model.fit(Xtr, ytr)

        val_metrics = evaluate_model(model, Xv, yv)
        results[name] = val_metrics

        for metric, value in val_metrics.items():
            print(f"  {metric:<10}: {value:.4f}")

    return results


# -------------------------
# Entry point
# -------------------------
if __name__ == "__main__":
    results = train_and_evaluate()

    print("\n=== Validation Summary ===")
    for model_name, metrics in results.items():
        print(model_name)
        for k, v in metrics.items():
            print(f"  {k:<10}: {v:.4f}")
