"""Score one set of answers with the saved random forest.

The Streamlit page and the prediction tests both call this, so an answer
on the page is the same score vector the saved model returns.
"""
from pathlib import Path

import joblib
import pandas as pd

from diabetes_risk.evaluate import LABELS
from diabetes_risk.train import FEATURES

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "random_forest.joblib"


def load_model(path=None):
    """Load the chosen model. `train` is imported above so its boolean
    transformer can be unpickled with the pipeline."""
    path = MODEL_PATH if path is None else Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Saved model not found at {path}. "
            "Run: PYTHONPATH=src python -m diabetes_risk.train"
        )
    return joblib.load(path)


def predict_scores(inputs, model=None):
    """Return one score per class, in `LABELS` order, for a single answer set."""
    missing = [name for name in FEATURES if name not in inputs]
    if missing:
        raise KeyError(f"missing model inputs: {', '.join(missing)}")
    model = load_model() if model is None else model
    row = pd.DataFrame([{name: inputs[name] for name in FEATURES}])
    probabilities = model.predict_proba(row)[0]
    by_class = {
        str(label): float(value)
        for label, value in zip(model.classes_, probabilities)
    }
    absent = [label for label in LABELS if label not in by_class]
    if absent:
        raise ValueError(f"model is missing classes: {', '.join(absent)}")
    return {label: by_class[label] for label in LABELS}
