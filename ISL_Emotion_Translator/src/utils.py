"""
utils.py
Shared constants and feature-engineering functions used by every script in
this project: data collection, training, and the live translator.

Keeping ONE copy of the feature extraction logic guarantees that the
features used to train the Random Forest models are computed in *exactly*
the same way as the features used at inference time.
"""

import math

# ---------------------------------------------------------------------------
# Class labels
# ---------------------------------------------------------------------------
GESTURES = ["Hello", "ThankYou", "Yes", "No", "Please", "Help"]
GESTURE_LABEL = {
    "Hello": "Hello", "ThankYou": "Thank You", "Yes": "Yes",
    "No": "No", "Please": "Please", "Help": "Help",
}
# What the user should physically show the camera for each class.
# Single static hand pose per word (see README > Scope & Limitations).
GESTURE_DESCRIPTION = {
    "Hello":    "Open palm, all fingers spread (wave)",
    "ThankYou": "Closed fist",
    "Yes":      "Thumbs up",
    "No":       "Thumbs down",
    "Please":   "Index + middle finger extended (V)",
    "Help":     "Index finger only, pointing up",
}

EMOTIONS = ["happy", "sad", "angry", "fear", "surprise", "neutral"]
EMOTION_LABEL = {
    "happy": "Happy", "sad": "Sad", "angry": "Angry",
    "fear": "Fear", "surprise": "Surprise", "neutral": "Neutral",
}
EMOTION_EMOJI = {
    "happy": "😊", "sad": "😢", "angry": "😠",
    "fear": "😨", "surprise": "😲", "neutral": "😐",
}

# ---------------------------------------------------------------------------
# Multilingual output phrases (English / Hindi / Tamil / Telugu)
# ---------------------------------------------------------------------------
PHRASES = {
    "en": {
        "Hello": "Hello! Nice to meet you.", "ThankYou": "Thank you very much.",
        "Yes": "Yes.", "No": "No.", "Please": "Please.",
        "Help": "I need help, please.",
    },
    "hi": {
        "Hello": "नमस्ते! आपसे मिलकर अच्छा लगा।", "ThankYou": "आपका बहुत बहुत धन्यवाद।",
        "Yes": "हाँ।", "No": "नहीं।", "Please": "कृपया।",
        "Help": "मुझे मदद चाहिए, कृपया।",
    },
    "ta": {
        "Hello": "வணக்கம்! உங்களை சந்தித்ததில் மகிழ்ச்சி.", "ThankYou": "மிக்க நன்றி.",
        "Yes": "ஆம்.", "No": "இல்லை.", "Please": "தயவுசெய்து.",
        "Help": "எனக்கு உதவி தேவை, தயவுசெய்து.",
    },
    "te": {
        "Hello": "నమస్కారం! మిమ్మల్ని కలవడం సంతోషం.", "ThankYou": "చాలా ధన్యవాదాలు.",
        "Yes": "అవును.", "No": "కాదు.", "Please": "దయచేసి.",
        "Help": "నాకు సహాయం కావాలి, దయచేసి.",
    },
}
SPEECH_LANG = {"en": "en", "hi": "hi", "ta": "ta", "te": "te"}  # pyttsx3/gTTS locale hints

# emotion -> speech prosody (rate, pitch-ish via volume/rate proxies pyttsx3 exposes)
EMOTION_TONE = {
    "happy":    {"rate": 185, "volume": 1.0},
    "sad":      {"rate": 130, "volume": 0.75},
    "angry":    {"rate": 195, "volume": 1.0},
    "fear":     {"rate": 205, "volume": 0.9},
    "surprise": {"rate": 190, "volume": 1.0},
    "neutral":  {"rate": 165, "volume": 0.9},
}

# ---------------------------------------------------------------------------
# Hand feature extraction
# ---------------------------------------------------------------------------
# MediaPipe HandLandmarker gives 21 normalized (x, y, z) landmarks per hand,
# indices follow the standard MediaPipe hand topology:
#   0 wrist | 1-4 thumb | 5-8 index | 9-12 middle | 13-16 ring | 17-20 pinky
# For each finger, *_MCP is the knuckle, *_TIP is the fingertip.
WRIST = 0
THUMB_MCP, THUMB_TIP = 2, 4
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP, MIDDLE_TIP = 9, 12
RING_MCP, RING_TIP = 13, 16
PINKY_MCP, PINKY_TIP = 17, 20

HAND_FEATURE_NAMES = [
    "thumb_ext", "index_ext", "middle_ext", "ring_ext", "pinky_ext",
    "thumb_vertical", "spread",
]


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def extract_hand_features(points):
    """
    points: list of 21 (x, y) tuples in normalized image coordinates
            (0..1), as returned by HandLandmarker.
    Returns a 7-dim feature vector (list of floats).
    """
    wrist = points[WRIST]
    palm_size = _dist(points[MIDDLE_MCP], wrist) + 1e-6

    def ext_ratio(tip, mcp):
        return _dist(points[tip], wrist) / (_dist(points[mcp], wrist) + 1e-6)

    thumb_ext = ext_ratio(THUMB_TIP, THUMB_MCP)
    index_ext = ext_ratio(INDEX_TIP, INDEX_MCP)
    middle_ext = ext_ratio(MIDDLE_TIP, MIDDLE_MCP)
    ring_ext = ext_ratio(RING_TIP, RING_MCP)
    pinky_ext = ext_ratio(PINKY_TIP, PINKY_MCP)

    # image y grows downward, so (wrist.y - tip.y) > 0 means "pointing up"
    thumb_vertical = (wrist[1] - points[THUMB_TIP][1]) / palm_size
    spread = _dist(points[INDEX_TIP], points[PINKY_TIP]) / palm_size

    return [thumb_ext, index_ext, middle_ext, ring_ext, pinky_ext, thumb_vertical, spread]


# ---------------------------------------------------------------------------
# Facial-emotion feature extraction (from MediaPipe FaceLandmarker blendshapes)
# ---------------------------------------------------------------------------
# FaceLandmarker with output_face_blendshapes=True returns 52 ARKit-style
# blendshape scores (0..1). We use a compact, well-studied subset that maps
# directly to the facial action units used in FER research.
EMOTION_FEATURE_NAMES = [
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "browDownLeft", "browDownRight", "browInnerUp",
    "eyeWideLeft", "eyeWideRight", "jawOpen",
]


def extract_emotion_features(blendshape_dict):
    """
    blendshape_dict: {category_name: score} from FaceLandmarkerResult.
    Returns a 10-dim feature vector aligned with EMOTION_FEATURE_NAMES.
    Missing keys default to 0.0.
    """
    return [float(blendshape_dict.get(name, 0.0)) for name in EMOTION_FEATURE_NAMES]
