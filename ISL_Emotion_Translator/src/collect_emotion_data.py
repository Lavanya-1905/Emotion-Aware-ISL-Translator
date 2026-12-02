"""
collect_emotion_data.py

Opens your webcam, runs MediaPipe's pretrained FaceLandmarker (with
blendshapes), and lets you label your own expression in real time by
pressing a number key. Each labeled frame is appended to
data/emotion_landmarks.csv as a 10-feature row.

Controls:
    1 Happy   2 Sad   3 Angry   4 Fear   5 Surprise   6 Neutral
    q  quit

Aim for 60-150+ samples per class (vary intensity slightly) then run
train_emotion_model.py to retrain on your real data.
"""

import os
import csv
import time
import cv2

from utils import EMOTION_FEATURE_NAMES, EMOTIONS, EMOTION_LABEL, extract_emotion_features
from mp_pipeline import create_face_landmarker, bgr_frame_to_mp_image, get_blendshape_dict

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CSV_PATH = os.path.join(DATA_DIR, "emotion_landmarks.csv")
KEY_TO_LABEL = {ord(str(i + 1)): EMOTIONS[i] for i in range(6)}


def ensure_csv():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="") as f:
            csv.writer(f).writerow(EMOTION_FEATURE_NAMES + ["label"])


def main():
    ensure_csv()
    landmarker = create_face_landmarker()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Check camera permissions/index.")
        return

    counts = {e: 0 for e in EMOTIONS}
    last_ts = 0
    print("Recording facial-emotion samples. Press 1-6 to label, q to quit.\n")
    for i, e in enumerate(EMOTIONS, start=1):
        print(f"  {i}: {EMOTION_LABEL[e]}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        ts = max(last_ts + 1, int(time.time() * 1000))
        last_ts = ts
        mp_image = bgr_frame_to_mp_image(frame)
        result = landmarker.detect_for_video(mp_image, ts)
        blendshapes = get_blendshape_dict(result)

        status = "Face: detected" if blendshapes else "Face: not detected"
        cv2.putText(frame, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 180, 0) if blendshapes else (0, 0, 220), 2)
        y = 50
        for i, e in enumerate(EMOTIONS, start=1):
            cv2.putText(frame, f"{i}:{EMOTION_LABEL[e]}({counts[e]})", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y += 20
        cv2.putText(frame, "q: quit", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("Collect Emotion Data", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in KEY_TO_LABEL and blendshapes:
            label = KEY_TO_LABEL[key]
            feats = extract_emotion_features(blendshapes)
            with open(CSV_PATH, "a", newline="") as f:
                csv.writer(f).writerow(feats + [label])
            counts[label] += 1
            print(f"Saved sample for {label} (total {counts[label]})")

    cap.release()
    cv2.destroyAllWindows()
    print("\nDone. Sample counts:", counts)
    print(f"Data saved to {CSV_PATH}")
    print("Run train_emotion_model.py to retrain on this real data.")


if __name__ == "__main__":
    main()
