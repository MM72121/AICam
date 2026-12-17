"""Phase 4: train the gesture classifier on data/gestures.csv.

Prints accuracy and a confusion matrix, then saves the model to
models/gesture_model.joblib for the live app.

Tune behavior by editing the settings below.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from gesture.classifier import MODEL_PATH, build_model, save_model
from gesture.features import LABELS, model_features

# --- Settings ---
DATA_PATH = Path(__file__).resolve().parent / "data" / "gestures.csv"
MODEL_TYPE = "random_forest"   # "random_forest" or "mlp"
TEST_FRACTION = 0.2            # share of each gesture's samples held out for testing


def chronological_split(df: pd.DataFrame, test_fraction: float):
    """Hold out the *most recent* samples of each gesture for testing.

    Samples are video frames ~0.1 s apart, so neighbors are near-copies. A
    random split would put near-copies of training samples in the test set
    and overstate accuracy. Testing on the last part of each gesture's
    recordings is closer to "how does it do on poses it hasn't seen?".
    """
    train_parts, test_parts = [], []
    for _, group in df.groupby("label", sort=False):  # rows stay in recording order
        cut = int(len(group) * (1 - test_fraction))
        train_parts.append(group.iloc[:cut])
        test_parts.append(group.iloc[cut:])
    return pd.concat(train_parts), pd.concat(test_parts)


def other_day_split(df: pd.DataFrame):
    """Test set = your first recording session of each gesture (recorded on a
    different day); train set = everything else.

    A harder, more honest test than chronological_split: it checks the model
    works when lighting, posture and hand angle differ from training.
    Sessions are found as runs of consecutive rows with the same label.
    """
    run = (df["label"] != df["label"].shift()).cumsum()
    first = run == run.groupby(df["label"]).transform("min")
    return df[~first], df[first]


def to_xy(df: pd.DataFrame):
    """CSV rows (label + 63 coordinates) -> (model features, labels)."""
    coords = df.drop(columns="label").to_numpy()
    return np.array([model_features(c) for c in coords]), df["label"].to_numpy()


def print_confusion(y_true, y_pred, labels: list[str]) -> None:
    """Rows = the true gesture, columns = what the model said."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    width = max(len(l) for l in labels) + 2
    print(" " * width + "predicted ->")
    print(" " * width + "".join(f"{l[:9]:>10}" for l in labels))
    for label, row in zip(labels, cm):
        print(f"{label:<{width}}" + "".join(f"{n:>10}" for n in row))


def main() -> int:
    if not DATA_PATH.exists():
        print(f"No data at {DATA_PATH}. Run collect.py first.", file=sys.stderr)
        return 1

    df = pd.read_csv(DATA_PATH)
    counts = df["label"].value_counts()
    print(f"Loaded {len(df)} samples:")
    for label in LABELS:
        print(f"  {label:<12} {counts.get(label, 0)}")
    labels = [l for l in LABELS if l in counts]  # gestures actually present

    train_df, test_df = chronological_split(df, TEST_FRACTION)
    X_train, y_train = to_xy(train_df)
    X_test, y_test = to_xy(test_df)

    # 1. Train on the earlier samples, test on the held-out recent ones.
    model = build_model(MODEL_TYPE)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nModel: {MODEL_TYPE}   trained on {len(X_train)}, tested on {len(X_test)}")
    print(f"Test accuracy: {acc:.1%}\n")
    print(classification_report(y_test, y_pred, labels=labels, digits=3))
    print("Confusion matrix:")
    print_confusion(y_test, y_pred, labels)

    # The harder test: train without your first session, test on it.
    day_train, day_test = other_day_split(df)
    if len(day_train) and len(day_test):
        Xa, ya = to_xy(day_train)
        Xb, yb = to_xy(day_test)
        day_acc = accuracy_score(yb, build_model(MODEL_TYPE).fit(Xa, ya).predict(Xb))
        print(f"\nOther-day accuracy (first session held out, {len(Xb)} samples): {day_acc:.1%}")

    # 2. Retrain on *all* the data for the saved model. The test above told us
    #    how well this recipe works; the final model shouldn't waste 20% of
    #    your recordings.
    final = build_model(MODEL_TYPE)
    final.fit(*to_xy(df))
    save_model(final, MODEL_TYPE, acc)
    print(f"\nSaved model to {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
