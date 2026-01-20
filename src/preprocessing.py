#!/usr/bin/env python3
"""
Preprocessing utilities:
- load data
- train/val/test split
- feature scaling
"""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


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

TARGET_COLUMN = "risk_label"


from typing import Union

def load_dataset(csv_path: Union[str, Path]) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # First split: train + temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=test_size + val_size,
        stratify=y,
        random_state=random_state,
    )

    # Second split: val + test
    relative_test_size = test_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        stratify=y_temp,
        random_state=random_state,
    )

    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train

    val_df = X_val.copy()
    val_df[TARGET_COLUMN] = y_val

    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test

    return train_df, val_df, test_df


def scale_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
):
    scaler = StandardScaler()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]

    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df[TARGET_COLUMN]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return (
        X_train_scaled,
        y_train.values,
        X_val_scaled,
        y_val.values,
        X_test_scaled,
        y_test.values,
        scaler,
    )


if __name__ == "__main__":
    from pathlib import Path

    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_PATH = BASE_DIR / "data" / "synthetic_data.csv"

    df = load_dataset(DATA_PATH)

    train_df, val_df, test_df = split_data(df)

    Xtr, ytr, Xv, yv, Xte, yte, scaler = scale_features(
        train_df, val_df, test_df
    )

    print("Train shape:", Xtr.shape, "Positive rate:", ytr.mean())
    print("Val shape:", Xv.shape, "Positive rate:", yv.mean())
    print("Test shape:", Xte.shape, "Positive rate:", yte.mean())
