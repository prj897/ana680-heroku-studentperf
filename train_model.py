import argparse
import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

FEATURES = ["math score", "reading score", "writing score"]
TARGET = "race/ethnicity"


def train(csv_path: str, out_path: str) -> dict:
    df = pd.read_csv(csv_path)

    # Basic cleaning: keep only what we need and drop missing
    df = df[FEATURES + [TARGET]].dropna()

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, n_jobs=None)),
    ])

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, zero_division=0)

    payload = {
        "model": pipe,
        "feature_order": FEATURES,
        "target_name": TARGET,
    }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    joblib.dump(payload, out_path)

    return {"accuracy": acc, "report": report}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to StudentsPerformance.csv")
    ap.add_argument("--out", default="model/model.pkl", help="Output .pkl path")
    args = ap.parse_args()

    metrics = train(args.csv, args.out)
    print(f"Saved model to: {args.out}")
    print(f"Holdout accuracy: {metrics['accuracy']:.4f}")
    print(metrics["report"])


if __name__ == "__main__":
    main()
