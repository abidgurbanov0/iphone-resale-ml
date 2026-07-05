"""Shared preprocessing for regression and classification tasks."""

import pandas as pd
from sklearn.preprocessing import LabelEncoder

CATEGORICAL_COLS = ["model", "condition"]
NUMERIC_COLS = [
    "storage_gb",
    "age_months",
    "battery_health_pct",
    "has_original_box",
    "screen_cracked",
    "unlocked",
    "num_previous_owners",
]


def load_data(path="data/iphone_resale_data.csv"):
    return pd.read_csv(path)


def encode_features(df: pd.DataFrame):
    df = df.copy()
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col])
        encoders[col] = le

    feature_cols = [c + "_enc" for c in CATEGORICAL_COLS] + NUMERIC_COLS
    X = df[feature_cols]
    return X, encoders, feature_cols
