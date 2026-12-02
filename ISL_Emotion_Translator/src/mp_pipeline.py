"""
mp_pipeline.py

Thin wrapper around MediaPipe Tasks' HandLandmarker and FaceLandmarker
(Google's pretrained models). Every script (data collection + live
translator) goes through this module so detector setup and result parsing
stay identical everywhere.
"""

import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
HAND_MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")
FACE_MODEL_PATH = os.path.join(MODEL_DIR, "face_landmarker.task")


def _check_models():
    missing = [p for p in (HAND_MODEL_PATH, FACE_MODEL_PATH) if not os.path.exists(p)]
    if missing:
        from download_models import ensure_models
        print("Pretrained MediaPipe models not found locally - downloading...")
        ensure_models()


def create_hand_landmarker():
    _check_models()
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def create_face_landmarker():
    _check_models()
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        min_face_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.FaceLandmarker.create_from_options(options)


def bgr_frame_to_mp_image(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def get_hand_points(hand_result):
    """Returns list of 21 (x, y) tuples for the first detected hand, or None."""
    if not hand_result or not hand_result.hand_landmarks:
        return None
    lm = hand_result.hand_landmarks[0]
    return [(p.x, p.y) for p in lm]


def get_blendshape_dict(face_result):
    """Returns {category_name: score} for the first detected face, or None."""
    if not face_result or not face_result.face_blendshapes:
        return None
    cats = face_result.face_blendshapes[0]
    return {c.category_name: c.score for c in cats}


def get_face_landmark_points(face_result):
    """Returns list of (x, y) tuples for the first detected face, or None."""
    if not face_result or not face_result.face_landmarks:
        return None
    lm = face_result.face_landmarks[0]
    return [(p.x, p.y) for p in lm]
