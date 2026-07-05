"""
Random Forest Classification: predict price bracket (Budget/Mid-range/Premium/Flagship).
Uses SMOTE to address class imbalance, and 5-fold stratified CV.

Run: python src/train_classification.py
"""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from preprocessing import load_data, encode_features


def main():
    df = load_data()
    X, _, feature_cols = encode_features(df)
    y = df["price_bracket"]

    pipeline = ImbPipeline(
        steps=[
            ("smote", SMOTE(random_state=42, k_neighbors=3)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300, max_depth=10, random_state=42
                ),
            ),
        ]
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f1_scores = cross_val_score(pipeline, X, y, cv=skf, scoring="f1_macro")
    print("5-Fold Stratified CV — Random Forest + SMOTE")
    print(f"  Macro F1: {f1_scores.mean():.3f} (+/- {f1_scores.std():.3f})")

    # Hold-out report for a readable confusion picture
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    print("\nHold-out classification report:")
    print(classification_report(y_test, preds, zero_division=0))


if __name__ == "__main__":
    main()
