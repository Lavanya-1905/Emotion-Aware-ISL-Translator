"""
translator.py

Emotion-Aware ISL Translator - live application.

Pipeline per frame:
  webcam frame
    -> MediaPipe HandLandmarker  -> 21 hand landmarks -> 7 engineered features -> RF -> gesture
    -> MediaPipe FaceLandmarker  -> 52 blendshapes    -> 10 selected features  -> RF -> emotion
  gesture + emotion -> phrase in the selected language, spoken with emotion-matched prosody

Run:
    python translator.py                  # live camera mode
    python translator.py --demo           # no camera needed, manual keyboard demo
    python translator.py --lang hi        # start in Hindi
    python translator.py --no-voice       # text only, no speech
"""

import os
import sys
import time
import argparse
import joblib
import cv2

from utils import (
    GESTURES, GESTURE_LABEL, EMOTIONS, EMOTION_LABEL, EMOTION_EMOJI,
    PHRASES, SPEECH_LANG, EMOTION_TONE,
    HAND_FEATURE_NAMES, EMOTION_FEATURE_NAMES,
    extract_hand_features, extract_emotion_features,
)

BASE = os.path.join(os.path.dirname(__file__), "..")
MODEL_DIR = os.path.join(BASE, "models")
GESTURE_MODEL_PATH = os.path.join(MODEL_DIR, "gesture_rf.joblib")
EMOTION_MODEL_PATH = os.path.join(MODEL_DIR, "emotion_rf.joblib")

STABLE_FRAMES_REQUIRED = 4     # frames a combo must persist before we accept it
CONFIDENCE_THRESHOLD = 0.45    # minimum RF probability to accept a prediction

LANG_CYCLE = ["en", "hi", "ta", "te"]

# ---------------------------------------------------------------------------
# Text-to-speech (optional; app still works with text-only output if missing)
# ---------------------------------------------------------------------------
class Speaker:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.engine = None
        if not enabled:
            return
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
        except Exception as e:
            print(f"[voice] pyttsx3 unavailable ({e}). Falling back to text-only output.")
            self.engine = None

    def speak(self, text, lang, emotion):
        print(f'  -> "{text}"')
        if not self.enabled or not self.engine:
            return
        tone = EMOTION_TONE.get(emotion, EMOTION_TONE["neutral"])
        try:
            self.engine.setProperty("rate", tone["rate"])
            self.engine.setProperty("volume", tone["volume"])
            voices = self.engine.getProperty("voices")
            match = next((v for v in voices if lang in (v.languages[0].decode() if v.languages else "") or lang in v.id.lower()), None)
            if match:
                self.engine.setProperty("voice", match.id)
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as e:
            print(f"[voice] speech failed: {e}")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def ensure_models_trained():
    if not os.path.exists(GESTURE_MODEL_PATH):
        print("Gesture model not found - training now (synthetic bootstrap)...")
        import train_gesture_model
        train_gesture_model.main()
    if not os.path.exists(EMOTION_MODEL_PATH):
        print("Emotion model not found - training now (synthetic bootstrap)...")
        import train_emotion_model
        train_emotion_model.main()


def predict_with_confidence(clf, feats):
    proba = clf.predict_proba([feats])[0]
    idx = proba.argmax()
    return clf.classes_[idx], float(proba[idx])


# ---------------------------------------------------------------------------
# Shared phrase rendering
# ---------------------------------------------------------------------------
def render_phrase(gesture, emotion, lang):
    phrase = PHRASES[lang][gesture]
    return (f"Gesture: {GESTURE_LABEL[gesture]} | Emotion: {EMOTION_LABEL[emotion]} {EMOTION_EMOJI[emotion]}", phrase)


# ---------------------------------------------------------------------------
# Manual demo mode (no camera required) - guaranteed-working fallback
# ---------------------------------------------------------------------------
def run_demo_mode(lang, speaker):
    print("\n=== Manual demo mode (no camera) ===")
    print("Gestures: " + ", ".join(f"{i+1}={GESTURE_LABEL[g]}" for i, g in enumerate(GESTURES)))
    print("Emotions: " + ", ".join(f"{i+1}={EMOTION_LABEL[e]}" for i, e in enumerate(EMOTIONS)))
    print("Type e.g.  '1 3'  for Hello+Angry. Type 'lang hi' to switch language. 'q' to quit.\n")
    while True:
        raw = input(f"[{lang}] gesture emotion > ").strip().lower()
        if raw == "q":
            break
        if raw.startswith("lang"):
            parts = raw.split()
            if len(parts) == 2 and parts[1] in LANG_CYCLE:
                lang = parts[1]
                print(f"Language set to {lang}")
            else:
                print(f"Usage: lang <{'|'.join(LANG_CYCLE)}>")
            continue
        parts = raw.split()
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            print("Enter two numbers, e.g. '1 3'")
            continue
        gi, ei = int(parts[0]) - 1, int(parts[1]) - 1
        if not (0 <= gi < 6 and 0 <= ei < 6):
            print("Numbers must be 1-6.")
            continue
        gesture, emotion = GESTURES[gi], EMOTIONS[ei]
        meta, phrase = render_phrase(gesture, emotion, lang)
        print(meta)
        speaker.speak(phrase, lang, emotion)


# ---------------------------------------------------------------------------
# Live camera mode
# ---------------------------------------------------------------------------
def run_live_mode(lang, speaker):
    from mp_pipeline import (
        create_hand_landmarker, create_face_landmarker,
        bgr_frame_to_mp_image, get_hand_points, get_blendshape_dict,
    )

    print("Loading MediaPipe models (downloads them on first run)...")
    try:
        hand_landmarker = create_hand_landmarker()
        face_landmarker = create_face_landmarker()
    except Exception as e:
        print(f"\nCould not load MediaPipe models: {e}")
        print("Falling back to manual demo mode instead.\n")
        run_demo_mode(lang, speaker)
        return

    gesture_clf = joblib.load(GESTURE_MODEL_PATH)
    emotion_clf = joblib.load(EMOTION_MODEL_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Falling back to manual demo mode.\n")
        run_demo_mode(lang, speaker)
        return

    last_ts = 0
    last_combo = None
    stable_count = 0
    spoken_combo = None
    fps_t0 = time.time()
    fps_frames = 0
    fps = 0

    print("\nLive. Keys:  l = cycle language   v = toggle voice   q = quit\n")
    voice_on = speaker.enabled

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        ts = max(last_ts + 1, int(time.time() * 1000))
        last_ts = ts
        mp_image = bgr_frame_to_mp_image(frame)

        hand_result = hand_landmarker.detect_for_video(mp_image, ts)
        face_result = face_landmarker.detect_for_video(mp_image, ts)

        points = get_hand_points(hand_result)
        blendshapes = get_blendshape_dict(face_result)

        gesture, gconf = None, 0.0
        emotion, econf = "neutral", 0.0

        if points:
            feats = extract_hand_features(points)
            gesture, gconf = predict_with_confidence(gesture_clf, feats)
            if gconf < CONFIDENCE_THRESHOLD:
                gesture = None
        if blendshapes:
            feats = extract_emotion_features(blendshapes)
            emotion, econf = predict_with_confidence(emotion_clf, feats)

        # HUD
        cv2.putText(frame, f"FPS {fps}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Lang: {lang}  Voice: {'ON' if voice_on else 'OFF'}", (10, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(frame, f"Emotion: {EMOTION_LABEL[emotion]} {EMOTION_EMOJI[emotion]} ({econf*100:.0f}%)",
                    (10, frame.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)

        if gesture:
            cv2.putText(frame, f"Gesture: {GESTURE_LABEL[gesture]} ({gconf*100:.0f}%)",
                        (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 150, 255), 2)

            combo = (gesture, emotion)
            if combo == last_combo:
                stable_count += 1
            else:
                stable_count = 0
                last_combo = combo

            if stable_count == STABLE_FRAMES_REQUIRED and combo != spoken_combo:
                spoken_combo = combo
                meta, phrase = render_phrase(gesture, emotion, lang)
                print(meta)
                cv2.putText(frame, phrase[:60], (10, frame.shape[0] - 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                if voice_on:
                    speaker.speak(phrase, lang, emotion)
        else:
            cv2.putText(frame, "Gesture: no hand sign", (10, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 2)
            last_combo, stable_count = None, 0

        cv2.imshow("Emotion-Aware ISL Translator", frame)
        fps_frames += 1
        if time.time() - fps_t0 >= 1.0:
            fps = fps_frames
            fps_frames = 0
            fps_t0 = time.time()

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("l"):
            lang = LANG_CYCLE[(LANG_CYCLE.index(lang) + 1) % len(LANG_CYCLE)]
            print(f"Language -> {lang}")
        elif key == ord("v"):
            voice_on = not voice_on
            print(f"Voice -> {'ON' if voice_on else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Emotion-Aware ISL Translator")
    parser.add_argument("--lang", default="en", choices=LANG_CYCLE)
    parser.add_argument("--demo", action="store_true", help="run without a camera")
    parser.add_argument("--no-voice", action="store_true", help="disable speech output")
    args = parser.parse_args()

    ensure_models_trained()
    speaker = Speaker(enabled=not args.no_voice)

    if args.demo:
        run_demo_mode(args.lang, speaker)
    else:
        run_live_mode(args.lang, speaker)


if __name__ == "__main__":
    main()
