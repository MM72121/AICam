"""Gesture classifier: building, saving and loading the trained model.

train.py builds and saves a model; the live app (Phase 5) loads it with
GestureClassifier and asks "which gesture is this hand making?".
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from gesture.features import NUM_MODEL_FEATURES, hand_features, model_features
from gesture.tracking import Hand

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "gesture_model.joblib"


def build_model(kind: str) -> Pipeline:
    """A fresh, untrained model. To try another algorithm, add a branch here.

    Each is a Pipeline: StandardScaler first (rescales every feature to mean 0,
    spread 1), then the classifier. The MLP needs scaling to train well; the
    random forest doesn't care, but keeping one shape makes them swappable.
    """
    if kind == "random_forest":
        # Many decision trees, each trained on a random slice of the data,
        # voting on the answer. Robust, fast, and hard to get badly wrong.
        clf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)
    elif kind == "mlp":
        # A small neural network: 63 inputs -> 64 -> 32 -> one output per gesture.
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000,
                            early_stopping=True, random_state=0)
    else:
        raise ValueError(f"Unknown model type {kind!r} (use 'random_forest' or 'mlp')")
    return make_pipeline(StandardScaler(), clf)


def save_model(model: Pipeline, kind: str, test_accuracy: float, path: Path = MODEL_PATH) -> None:
    """Save the model with a little metadata so the app can sanity-check it on load."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "labels": list(model.classes_),
        "num_features": NUM_MODEL_FEATURES,
        "model_type": kind,
        "test_accuracy": test_accuracy,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }, path)


class GestureClassifier:
    """Loads a saved model and classifies live hands."""

    def __init__(self, path: Path = MODEL_PATH) -> None:
        if not path.exists():
            raise FileNotFoundError(f"No trained model at {path}. Run train.py first.")
        bundle = joblib.load(path)
        if bundle["num_features"] != NUM_MODEL_FEATURES:
            # Features changed since training (e.g. features.py was edited):
            # the model would get numbers it doesn't understand.
            raise ValueError("Model was trained on different features. Re-run train.py.")
        self.model: Pipeline = bundle["model"]
        self.labels: list[str] = bundle["labels"]
        self.info = {k: v for k, v in bundle.items() if k != "model"}

    def predict(self, hand: Hand) -> tuple[str, float]:
        """(gesture name, confidence 0-1) for one hand.

        Confidence is the model's probability for its top answer. Phase 5 will
        ignore low-confidence predictions instead of acting on a guess.
        """
        probs = self.model.predict_proba(model_features(hand_features(hand)).reshape(1, -1))[0]
        best = int(np.argmax(probs))
        return self.labels[best], float(probs[best])
