# Emotion-Aware Mobile-Based Indian Sign Language Translation System

A desktop/Python prototype for **Emotion-Aware ISL Translation**: it reads a
hand gesture *and* a facial expression from a webcam at the same time, and
speaks/displays the combined meaning in English, Hindi, Tamil, or Telugu.

Most existing ISL translators only look at hand shape. This project adds the
second, usually-ignored channel — facial emotion — and lets it change *how*
the translated sentence is delivered (tone/prosody), not just what gesture
was shown.

```
 Webcam frame
     │
     ├── MediaPipe HandLandmarker (Google, pretrained) ──► 21 hand landmarks
     │                                                          │
     │                                            7 engineered features
     │                                       (finger-extension ratios, thumb
     │                                        direction, finger spread)
     │                                                          │
     │                                          Random Forest ──► gesture
     │                                        (Hello/ThankYou/Yes/No/Please/Help)
     │
     └── MediaPipe FaceLandmarker (Google, pretrained) ──► 52 blendshapes
                                                                  │
                                                10 selected blendshapes
                                              (smile, frown, brow, eye, jaw)
                                                                  │
                                                Random Forest ──► emotion
                                          (Happy/Sad/Angry/Fear/Surprise/Neutral)

     gesture + emotion ──► phrase in chosen language ──► spoken with
                                                          emotion-matched
                                                          rate/volume
```

**Why MediaPipe + Random Forest instead of a big end-to-end deep net?**
MediaPipe's hand/face landmark models are already pretrained on millions of
images (we reuse them as-is, no retraining needed for landmark detection).
On top of that, a small Random Forest over a handful of engineered features
is fast, runs on a CPU, trains in seconds, and is easy to explain in a
report/viva — a good fit for a prototype and for a mobile-bound project
where a heavy CNN would be overkill.

---

## Project layout

```
ISL_Emotion_Translator/
├── run.py                      <- start here
├── requirements.txt
├── README.md
├── data/
│   ├── gesture_synthetic.csv   <- auto-generated bootstrap (see below)
│   ├── emotion_synthetic.csv
│   ├── gesture_landmarks.csv   <- created once you collect real samples
│   └── emotion_landmarks.csv
├── models/
│   ├── gesture_rf.joblib       <- pretrained Random Forest (bundled)
│   ├── emotion_rf.joblib       <- pretrained Random Forest (bundled)
│   ├── hand_landmarker.task    <- downloaded on first run (Google's model)
│   └── face_landmarker.task    <- downloaded on first run (Google's model)
└── src/
    ├── utils.py                 <- shared constants + feature extraction
    ├── mp_pipeline.py            <- MediaPipe HandLandmarker/FaceLandmarker wrapper
    ├── download_models.py        <- fetches the two .task model files
    ├── generate_synthetic_data.py
    ├── train_gesture_model.py
    ├── train_emotion_model.py
    ├── collect_gesture_data.py   <- record your own labeled samples
    ├── collect_emotion_data.py   <- record your own labeled samples
    └── translator.py             <- the live application
```

---

## Setup

Requires Python 3.9–3.12.

```bash
cd ISL_Emotion_Translator
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run it

```bash
python run.py
```

Pick **option 1** (live camera) or **option 2** (no-camera manual demo — good
for a quick sanity check, a stage demo, or if a camera isn't available).

The first time you run the live mode, it will:
1. Download the two pretrained MediaPipe model bundles into `models/`
   (needs internet, ~15 MB total, one-time).
2. Use the **already-trained, bundled** `gesture_rf.joblib` /
   `emotion_rf.joblib` — nothing else to configure.

In the camera window: **`l`** cycles language, **`v`** toggles voice,
**`q`** quits.

---

## The six gestures (single-hand, static — see Scope below)

| Key | Word | Pose |
|---|---|---|
| — | Hello | Open palm, all fingers spread |
| — | Thank You | Closed fist |
| — | Yes | Thumbs up |
| — | No | Thumbs down |
| — | Please | Index + middle finger extended (V) |
| — | Help | Index finger only, pointing up |

Emotions: Happy 😊 Sad 😢 Angry 😠 Fear 😨 Surprise 😲 Neutral 😐

---

## Where the models come from

- **Landmark detection** (hand skeleton, face mesh + blendshapes) is
  **Google's pretrained MediaPipe Tasks models** — not trained by this
  project, used as-is.
- **Classification** (which of the 6 gestures / 6 emotions the landmarks
  represent) is **two RandomForestClassifiers trained by this project**,
  bundled pretrained in `models/*.joblib` so the app works immediately.

Those bundled classifiers were trained on **synthetic data**
(`generate_synthetic_data.py`), built from the geometric definition of each
hand pose and the FACS/ARKit action-unit definition of each expression
(e.g. "happy" = high `mouthSmileLeft/Right`, low `browDownLeft/Right`). This
is a deliberate bootstrap so the prototype is 100% functional out of the
box — accuracy on that synthetic hold-out set is ~99–100% (see terminal
output when you retrain), which reflects how separable the *synthetic*
classes are, not real-world webcam accuracy.

## Improving real-world accuracy (recommended before a demo/viva)

```bash
python run.py
# option 3: collect ~100 real samples per gesture (webcam, press 1-6)
# option 4: collect ~100 real samples per emotion (webcam, press 1-6)
# option 5: retrain gesture model on YOUR real data
# option 6: retrain emotion model on YOUR real data
```

`train_gesture_model.py` / `train_emotion_model.py` automatically prefer
`data/gesture_landmarks.csv` / `data/emotion_landmarks.csv` (your real data)
over the synthetic bootstrap the moment either file has 60+ rows, and print
a genuine train/test accuracy + classification report so you have real
numbers for your report.

---

## Scope & limitations (be upfront about these in your report)

- **One static hand pose per word.** Real ISL vocabulary is frequently
  two-handed and dynamic (motion carries meaning). A single-frame classifier
  cannot capture that — it's a deliberate simplification for a first working
  prototype.
- **Six words / six emotions only**, by design, matching the brief.
- **Single hand, single face** tracked at a time (`num_hands=1`,
  `num_faces=1` in `mp_pipeline.py`) — raise these if you extend to
  two-handed signs.
- **pyttsx3** uses whatever voices are installed on your OS; Hindi/Tamil/
  Telugu pronunciation quality depends on what's available locally. For
  higher-quality multilingual speech, swap the `Speaker` class in
  `translator.py` for `gTTS` (needs internet per phrase) — the interface is
  already isolated to make that a one-file change.

## Roadmap to a production system

1. Replace the single-frame Random Forest with a sequence model (LSTM /
   temporal CNN / small Transformer) over a window of landmark frames, so
   motion and two-handed signs are captured.
2. Expand the vocabulary using a properly collected, native-signer-reviewed
   ISL dataset instead of the six word stand-ins here.
3. Port from OpenCV/desktop to **MediaPipe Tasks for Android/iOS** (or
   Flutter/React Native + a TFLite export of the trained classifier) for the
   "mobile-based" part of the brief.
4. Replace pyttsx3 with an on-device multilingual TTS engine for offline use.
