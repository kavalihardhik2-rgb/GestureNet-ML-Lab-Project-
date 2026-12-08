"""Classify a single image with the final ML model and print the mapped HCI command.

Usage:  python predict.py path/to/hand.jpg
"""
import sys

import joblib
import numpy as np

import models  # noqa: F401  (silences a harmless scikit-learn FutureWarning)
from config import GESTURE_ACTIONS, MODEL_DIR
from data import load_image
from features import extract_one


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python predict.py <image_path>")
    model = joblib.load(MODEL_DIR / "final_model.joblib")
    x = extract_one(load_image(sys.argv[1]))[None, :]
    probs = model.predict_proba(x)[0]
    top = np.argsort(probs)[::-1][:3]
    print(f"Predicted gesture: {top[0]}  ({probs[top[0]]:.1%})")
    print(f"Command:           {GESTURE_ACTIONS[top[0]]}")
    print("Top-3:", ", ".join(f"{c} ({probs[c]:.1%})" for c in top))


if __name__ == "__main__":
    main()
