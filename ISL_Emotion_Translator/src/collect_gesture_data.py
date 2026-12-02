"""
collect_gesture_data.py

Opens your webcam, runs MediaPipe's pretrained HandLandmarker, and lets you
label your own hand pose in real time by pressing a number key. Each
labeled frame is appended to data/gesture_landmarks.csv as a 7-feature row.

Controls:
    1 Hello   2 Thank You   3 Yes   4 No   5 Please   6 Help
    q  quit

Aim for 60-150+ samples per class (vary hand position, distance, and
rotation slightly between captures) then run train_gesture_model.py to
retrain on your real data.
"""

import os
import csv
import time
import cv2

from utils import HAND_FEATURE_NAMES, GESTURES, GESTURE_LABEL, GESTURE_DESCRIPTION, extract_hand_features
from mp_pipeline import create_hand_landmarker, bgr_frame_to_mp_image, get_hand_points

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CSV_PATH = os.path.join(DATA_DIR, "gesture_landmarks.csv")
KEY_TO_LABEL = {ord(str(i + 1)): GESTURES[i] for i in range(6)}


def ensure_csv():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="") as f:
            csv.writer(f).writerow(HAND_FEATURE_NAMES + ["label"])


def main():
    ensure_csv()
    landmarker = create_hand_landmarker()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Check camera permissions/index.")
        return

    counts = {g: 0 for g in GESTURES}
    last_ts = 0
    print("Recording hand-gesture samples. Press 1-6 to label, q to quit.\n")
    for i, g in enumerate(GESTURES, start=1):
        print(f"  {i}: {GESTURE_LABEL[g]:10s} - {GESTURE_DESCRIPTION[g]}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        ts = max(last_ts + 1, int(time.time() * 1000))
        last_ts = ts
        mp_image = bgr_frame_to_mp_image(frame)
        result = landmarker.detect_for_video(mp_image, ts)
        points = get_hand_points(result)

        status = "Hand: detected" if points else "Hand: not detected"
        cv2.putText(frame, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 180, 0) if points else (0, 0, 220), 2)
        y = 50
        for i, g in enumerate(GESTURES, start=1):
            cv2.putText(frame, f"{i}:{GESTURE_LABEL[g]}({counts[g]})", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y += 20
        cv2.putText(frame, "q: quit", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("Collect Gesture Data", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in KEY_TO_LABEL and points:
            label = KEY_TO_LABEL[key]
            feats = extract_hand_features(points)
            with open(CSV_PATH, "a", newline="") as f:
                csv.writer(f).writerow(feats + [label])
            counts[label] += 1
            print(f"Saved sample for {label} (total {counts[label]})")

    cap.release()
    cv2.destroyAllWindows()
    print("\nDone. Sample counts:", counts)
    print(f"Data saved to {CSV_PATH}")
    print("Run train_gesture_model.py to retrain on this real data.")


if __name__ == "__main__":
    main()
