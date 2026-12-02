"""
train_gesture_model.py

Trains a RandomForestClassifier on hand-landmark features to recognize the
six ISL gesture stand-ins (Hello / Thank You / Yes / No / Please / Help).

Data priority:
  1. data/gesture_landmarks.csv  (real samples from collect_gesture_data.py)
  2. data/gesture_synthetic.csv  (auto-generated bootstrap)

Saves: models/gesture_rf.joblib
"""

import os
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

sys.path.insert(0, os.path.dirname(__file__))
from utils import HAND_FEATURE_NAMES

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE, "data")
MODEL_DIR = os.path.join(BASE, "models")
REAL_CSV = os.path.join(DATA_DIR, "gesture_landmarks.csv")
SYNTH_CSV = os.path.join(DATA_DIR, "gesture_synthetic.csv")


def load_dataset():
    if os.path.exists(REAL_CSV) and len(pd.read_csv(REAL_CSV)) >= 60:
        print(f"Training on REAL collected data: {REAL_CSV}")
        return pd.read_csv(REAL_CSV)
    if not os.path.exists(SYNTH_CSV):
        print("No dataset found yet - generating synthetic bootstrap data...")
        import generate_synthetic_data
        generate_synthetic_data.main()
    print(f"Training on SYNTHETIC bootstrap data: {SYNTH_CSV}")
    print("(Run collect_gesture_data.py to record real samples and improve real-world accuracy.)")
    return pd.read_csv(SYNTH_CSV)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = load_dataset()
    X = df[HAND_FEATURE_NAMES].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nHold-out accuracy: {acc*100:.1f}%\n")
    print(classification_report(y_test, y_pred))

    out_path = os.path.join(MODEL_DIR, "gesture_rf.joblib")
    joblib.dump(clf, out_path)
    print(f"Saved model -> {out_path}")


if __name__ == "__main__":
    main()
