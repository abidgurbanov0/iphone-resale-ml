"""
Random Forest Regression: predict resale price (USD) from device attributes.
5-fold cross-validation, as in the original project.

Run: python src/train_regression.py
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score

from preprocessing import load_data, encode_features


def main():
    df = load_data()
    X, _, feature_cols = encode_features(df)
    y = df["price_usd"]

    model = RandomForestRegressor(
        n_estimators=300, max_depth=12, min_samples_leaf=3, random_state=42
    )

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    mae_scores = -cross_val_score(model, X, y, cv=kf, scoring="neg_mean_absolute_error")
    r2_scores = cross_val_score(model, X, y, cv=kf, scoring="r2")

    print("5-Fold CV Results — Random Forest Regressor")
    print(f"  MAE: ${mae_scores.mean():.2f} (+/- ${mae_scores.std():.2f})")
    print(f"  R^2: {r2_scores.mean():.3f} (+/- {r2_scores.std():.3f})")

    model.fit(X, y)
    importances = sorted(
        zip(feature_cols, model.feature_importances_), key=lambda x: -x[1]
    )
    print("\nFeature importances:")
    for name, imp in importances:
        print(f"  {name:<22} {imp:.3f}")


if __name__ == "__main__":
    main()
