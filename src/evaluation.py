#!/usr/bin/env python3
"""
Final evaluation on the test set and model freezing.
"""

import sys
from pathlib import Path
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# ---- path-safe imports ----
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from preprocessing import load_dataset, split_data, scale_features


def main():
    data_path = BASE_DIR / "data" / "synthetic_data.csv"

    df = load_dataset(data_path)
    train_df, val_df, test_df = split_data(df)

    Xtr, ytr, Xv, yv, Xte, yte, scaler = scale_features(
        train_df, val_df, test_df
    )

    # ---- train final model on TRAIN + VAL ----
    X_final = list(Xtr) + list(Xv)
    y_final = list(ytr) + list(yv)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )

    model.fit(X_final, y_final)

    # ---- test evaluation ----
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]

    print("\n=== FINAL TEST METRICS ===")
    print("accuracy :", round(accuracy_score(yte, y_pred), 4))
    print("precision:", round(precision_score(yte, y_pred), 4))
    print("recall   :", round(recall_score(yte, y_pred), 4))
    print("f1       :", round(f1_score(yte, y_pred), 4))
    print("roc_auc  :", round(roc_auc_score(yte, y_prob), 4))

    # ---- save artifacts ----
    artifacts_dir = BASE_DIR / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    joblib.dump(model, artifacts_dir / "risk_model.joblib")
    joblib.dump(scaler, artifacts_dir / "scaler.joblib")

    print("\nSaved artifacts:")
    print(" - artifacts/risk_model.joblib")
    print(" - artifacts/scaler.joblib")


if __name__ == "__main__":
    main()
