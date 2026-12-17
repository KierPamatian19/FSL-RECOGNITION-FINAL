"""Central settings for the FSL Recognition project.

Every other module imports paths and settings from here, so there is one place
to change them. All paths are built from the location of this file, which means
the project works no matter where the folder is stored on your computer.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths (relative to the project root, never hard-coded)
# --------------------------------------------------------------------------
# This file lives in FSL_Recognition/src/, so the project root is two levels up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_PATH = MODELS_DIR / "fsl_model.pkl"

# --------------------------------------------------------------------------
# Gesture classes
# --------------------------------------------------------------------------
# IMPORTANT: these four names are only PLACEHOLDER labels used to build the
# folder structure. They have NOT been validated against an official Filipino
# Sign Language reference. A Filipino word is just the label of the class; each
# gesture itself must still be confirmed with a validated FSL source (e.g. an FSL
# dictionary or a Deaf community consultant), and that source recorded in your
# research notes, before you collect data.
#
# Class names are also folder and file names, so use only letters, digits, "-"
# and "_" (no spaces, and no "?" because Windows does not allow it in folder names).
#
# To add a class: add a name here and run the program (it creates the folder),
# or create a matching folder in dataset/raw/ yourself.
CLASS_NAMES = ["salamat", "kumusta", "oo", "hindi", "magandang_umaga", "magandang_tanghali", "magandang_hapon", "magandang_gabi",
"a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z"]

# --------------------------------------------------------------------------
# Camera settings
# --------------------------------------------------------------------------
CAMERA_INDEX = 0        # 0 = default webcam, 1 = second camera, ...
FRAME_WIDTH = 640       # requested width  (the camera may choose a nearby size)
FRAME_HEIGHT = 480      # requested height
MIRROR_PREVIEW = True   # flip horizontally so the preview behaves like a mirror
CAMERA_WARMUP_SECONDS = 4.0  # webcams (esp. on Windows) can need a few seconds to deliver frames

# --------------------------------------------------------------------------
# Hand detection (MediaPipe Tasks API)
# --------------------------------------------------------------------------
# The Tasks API needs a separate model file. Download it with:
#     python -m src.hand_detection --download
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# --------------------------------------------------------------------------
# Face expression detection (MediaPipe Tasks API)
# --------------------------------------------------------------------------
# Download the model once with:
#     python -m src.face_detection --download
FACE_MODEL_PATH = MODELS_DIR / "face_landmarker.task"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
MAX_FACES = 1
FACE_MIN_DETECTION_CONFIDENCE = 0.5
FACE_MIN_PRESENCE_CONFIDENCE = 0.5
FACE_MIN_TRACKING_CONFIDENCE = 0.5

# Feature settings
RECORD_FACE = True                 # save the 24 facial-expression numbers when recording
DEFAULT_FEATURE_VIEW = "hands_face"     # "hands" (baseline) or "hands_face"

# --------------------------------------------------------------------------
# Data collection
# --------------------------------------------------------------------------
COLLECT_COUNTDOWN_SECONDS = 3   # time to get your hand ready after pressing SPACE
COLLECT_EVERY_N_FRAMES = 3      # keep 1 of every N camera frames (neighbouring frames look alike)
COLLECT_MAX_TAKE_SAMPLES = 30   # a take stops by itself after this many saved samples


# --------------------------------------------------------------------------
# Real-time prediction
# --------------------------------------------------------------------------
# Below this confidence the system says "Uncertain" instead of guessing.
# 0.70 is only a STARTING value. It has not been validated: tune it with data
# from several participants (see the confidence table printed by evaluate.py).
CONFIDENCE_THRESHOLD = 0.60
# Average the model's probabilities over the last N frames so the answer does not
# flicker. 1 = no smoothing. Larger = steadier but slower to react.
PREDICTION_SMOOTHING_WINDOW = 5
UNCERTAIN_LABEL = "Uncertain"
NO_HAND_LABEL = "No hand"

MAX_HANDS = 2                        # FSL signs may use one or two hands
HAND_MIN_DETECTION_CONFIDENCE = 0.5  # palm detection threshold
HAND_MIN_PRESENCE_CONFIDENCE = 0.5   # hand-is-present threshold
HAND_MIN_TRACKING_CONFIDENCE = 0.5   # frame-to-frame tracking threshold


def ensure_project_dirs() -> None:
    """Create the dataset/model/result folders if they do not exist yet."""
    for folder in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    for name in CLASS_NAMES:
        (RAW_DIR / name).mkdir(parents=True, exist_ok=True)
