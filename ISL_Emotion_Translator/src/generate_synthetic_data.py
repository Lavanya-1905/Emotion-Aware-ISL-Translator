"""
generate_synthetic_data.py

Bootstraps two labeled datasets so the Random Forest models can be trained
and used immediately, before any real webcam data has been collected:

  data/gesture_synthetic.csv   -> 7 hand features x 6 gesture classes
  data/emotion_synthetic.csv   -> 10 blendshape features x 6 emotion classes

Each class is generated from a mean/std profile that encodes the geometric
(hand) or FACS/ARKit action-unit (face) definition of that class, plus
Gaussian noise, so the Random Forest sees realistic within-class variation.

This is a bootstrap, not a substitute for real data: accuracy on this
synthetic set will look near-perfect because the classes are constructed to
be separable. Once you collect real samples with collect_gesture_data.py /
collect_emotion_data.py, retrain on the real data for real-world accuracy.
"""

import os
import numpy as np
import pandas as pd

from utils import HAND_FEATURE_NAMES, EMOTION_FEATURE_NAMES, GESTURES, EMOTIONS

RNG = np.random.default_rng(42)
SAMPLES_PER_CLASS = 300
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

# ---------------------------------------------------------------------------
# Hand gesture profiles: (mean, std) per feature, per class
# order: thumb_ext, index_ext, middle_ext, ring_ext, pinky_ext, thumb_vertical, spread
# ---------------------------------------------------------------------------
GESTURE_PROFILES = {
    "Hello":    [(1.60, .15), (1.80, .15), (1.85, .15), (1.75, .15), (1.60, .15), (0.00, .30), (1.60, .20)],
    "ThankYou": [(0.90, .10), (0.85, .10), (0.85, .10), (0.85, .10), (0.85, .10), (0.00, .20), (0.50, .10)],
    "Yes":      [(1.70, .15), (0.85, .10), (0.85, .10), (0.85, .10), (0.85, .10), (1.00, .20), (0.50, .10)],
    "No":       [(1.70, .15), (0.85, .10), (0.85, .10), (0.85, .10), (0.85, .10), (-1.00, .20), (0.50, .10)],
    "Please":   [(0.90, .15), (1.80, .15), (1.80, .15), (0.85, .10), (0.85, .10), (0.00, .30), (1.00, .15)],
    "Help":     [(0.90, .15), (1.80, .15), (0.85, .10), (0.85, .10), (0.85, .10), (0.00, .30), (0.60, .15)],
}

# ---------------------------------------------------------------------------
# Emotion profiles (blendshape scores, 0..1)
# order: mouthSmileL, mouthSmileR, mouthFrownL, mouthFrownR,
#        browDownL, browDownR, browInnerUp, eyeWideL, eyeWideR, jawOpen
# ---------------------------------------------------------------------------
EMOTION_PROFILES = {
    "happy":    [(.75, .15), (.75, .15), (.05, .05), (.05, .05), (.10, .10), (.10, .10), (.10, .10), (.20, .10), (.20, .10), (.15, .10)],
    "sad":      [(.05, .05), (.05, .05), (.55, .15), (.55, .15), (.15, .10), (.15, .10), (.50, .15), (.10, .08), (.10, .08), (.05, .05)],
    "angry":    [(.05, .05), (.05, .05), (.35, .15), (.35, .15), (.70, .15), (.70, .15), (.05, .05), (.15, .10), (.15, .10), (.10, .10)],
    "fear":     [(.10, .08), (.10, .08), (.20, .10), (.20, .10), (.10, .10), (.10, .10), (.60, .15), (.70, .15), (.70, .15), (.35, .15)],
    "surprise": [(.10, .08), (.10, .08), (.05, .05), (.05, .05), (.05, .05), (.05, .05), (.55, .15), (.75, .15), (.75, .15), (.55, .15)],
    "neutral":  [(.08, .06), (.08, .06), (.08, .06), (.08, .06), (.08, .06), (.08, .06), (.08, .06), (.10, .06), (.10, .06), (.08, .06)],
}


def _clip_ratio(v):
    return max(0.05, v)


def _clip_unit(v):
    return min(1.0, max(0.0, v))


def build_gesture_dataset():
    rows = []
    for label in GESTURES:
        profile = GESTURE_PROFILES[label]
        for _ in range(SAMPLES_PER_CLASS):
            feats = [RNG.normal(m, s) for (m, s) in profile]
            feats[:5] = [_clip_ratio(f) for f in feats[:5]]
            feats[6] = _clip_ratio(feats[6])
            rows.append(feats + [label])
    df = pd.DataFrame(rows, columns=HAND_FEATURE_NAMES + ["label"])
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def build_emotion_dataset():
    rows = []
    for label in EMOTIONS:
        profile = EMOTION_PROFILES[label]
        for _ in range(SAMPLES_PER_CLASS):
            feats = [_clip_unit(RNG.normal(m, s)) for (m, s) in profile]
            rows.append(feats + [label])
    df = pd.DataFrame(rows, columns=EMOTION_FEATURE_NAMES + ["label"])
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    g_path = os.path.join(DATA_DIR, "gesture_synthetic.csv")
    e_path = os.path.join(DATA_DIR, "emotion_synthetic.csv")
    build_gesture_dataset().to_csv(g_path, index=False)
    build_emotion_dataset().to_csv(e_path, index=False)
    print(f"Wrote {g_path}")
    print(f"Wrote {e_path}")


if __name__ == "__main__":
    main()
