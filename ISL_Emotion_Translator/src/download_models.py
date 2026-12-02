"""
download_models.py

Downloads the two pretrained MediaPipe Tasks model bundles this project
needs. These are Google's official pretrained landmark models - we are not
retraining these; only the gesture/emotion Random Forest classifiers on top
of their output are trained by this project.

Run once, with an internet connection:
    python download_models.py
"""

import os
import urllib.request

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

FILES = {
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker_v2_with_blendshapes.task",
}


def ensure_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for filename, url in FILES.items():
        path = os.path.join(MODEL_DIR, filename)
        if os.path.exists(path):
            continue
        print(f"Downloading {filename} ...")
        try:
            urllib.request.urlretrieve(url, path)
            print(f"  saved -> {path}")
        except Exception as e:
            print(f"  FAILED to download {filename}: {e}")
            print("  Check your internet connection, or download it manually from:")
            print(f"  {url}")
            raise


if __name__ == "__main__":
    ensure_models()
    print("Done.")
