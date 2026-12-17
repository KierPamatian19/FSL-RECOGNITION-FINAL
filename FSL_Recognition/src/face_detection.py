"""Facial-expression detection for the FSL Recognition project (Stage 11).

It uses the MediaPipe FaceLandmarker "blendshapes": about 50 numbers between 0 and 1
that describe the expression (how raised the eyebrows are, how open the jaw is, ...).
We keep a fixed subset of 24 that cover eyebrows, eyes and mouth. Only these numbers
are used and saved; no face image or face outline is ever stored.

Download the model once:
    python -m src.face_detection --download

Check it on your webcam (shows the 24 numbers as bars; raise your eyebrows, open your
mouth, smile and watch the matching bars move):
    python -m src.face_detection

Left / Right: MediaPipe's *Left and *Right blendshapes describe the subject's own left
and right side. A mirrored image inverts them, so when the frame is mirrored (as our
webcam preview is) the names are swapped back, like we do for hands.

Not used on purpose: eye gaze and head pose. Gaze and head movement can also carry
meaning in sign languages, but they would add features that are hard to separate from
"looking at your own hands". They can be added later if your FSL source says they matter.
"""

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from src import config
from src.camera import Camera, CameraError
from src.hand_detection import HandDetectionError, download_model

# The fixed subset of blendshapes used as face features, in this exact order.
# Changing this list changes the feature layout, so models must be trained again
# (the model files remember the list and refuse a different one).
FACE_BLENDSHAPE_NAMES = (
    # eyebrows
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    # eyes
    "eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    # jaw and mouth
    "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthPressLeft", "mouthPressRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthShrugUpper",
)
NUM_FACE_FEATURES = len(FACE_BLENDSHAPE_NAMES)


class FaceDetectionError(Exception):
    """Raised when the face detector cannot be created or its output is not as expected."""


@dataclass
class DetectedFace:
    """The expression of one face: NUM_FACE_FEATURES scores (0-1) in FACE_BLENDSHAPE_NAMES order."""

    blendshapes: np.ndarray


def swap_left_right(name: str) -> str:
    """'mouthSmileLeft' <-> 'mouthSmileRight'. Names without a side are unchanged."""
    if name.endswith("Left"):
        return name[:-4] + "Right"
    if name.endswith("Right"):
        return name[:-5] + "Left"
    return name


def blendshapes_from_categories(categories: Iterable, input_is_mirrored: bool) -> Optional[np.ndarray]:
    """Pick our subset, in our order, out of MediaPipe's category list.

    Returns None if a score is not a finite number. Raises FaceDetectionError if an
    expected blendshape name is missing (a different model version?).
    """
    scores = {}
    for category in categories:
        name = category.category_name
        scores[swap_left_right(name) if input_is_mirrored else name] = float(category.score)
    missing = [name for name in FACE_BLENDSHAPE_NAMES if name not in scores]
    if missing:
        raise FaceDetectionError(
            f"The face model did not return these expected blendshapes: {missing}. "
            "Download the model again (python -m src.face_detection --download, after deleting "
            "models/face_landmarker.task) or tell the developer which model version you have.")
    values = np.array([scores[name] for name in FACE_BLENDSHAPE_NAMES], dtype=np.float32)
    return values if np.isfinite(values).all() else None


class FaceDetector:
    """Finds one face in BGR frames and returns its expression numbers.

    Usage:
        with FaceDetector() as detector:
            face = detector.detect(frame)       # DetectedFace, or None if no face is visible
    """

    def __init__(self, model_path: Path = config.FACE_MODEL_PATH,
                 min_detection_confidence: float = config.FACE_MIN_DETECTION_CONFIDENCE,
                 min_presence_confidence: float = config.FACE_MIN_PRESENCE_CONFIDENCE,
                 min_tracking_confidence: float = config.FACE_MIN_TRACKING_CONFIDENCE,
                 input_is_mirrored: bool = config.MIRROR_PREVIEW) -> None:
        model_path = Path(model_path)
        if not model_path.is_file() or model_path.stat().st_size == 0:
            raise FaceDetectionError(
                f"Face model file not found: {model_path}\n"
                "Download it by running:\n"
                "    python -m src.face_detection --download\n"
                f"or manually download it from:\n    {config.FACE_MODEL_URL}\n"
                f"and save it as: {model_path}")
        try:
            options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,                      # one signer; extra faces in the background are ignored
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
                output_face_blendshapes=True,     # the expression numbers we need
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        except Exception as error:                # MediaPipe raises generic RuntimeError/ValueError
            raise FaceDetectionError(
                f"Could not load the face model ({model_path.name}). The file may be damaged. "
                f"Delete it and download it again.\nDetails: {error}") from error
        self._input_is_mirrored = input_is_mirrored
        self._last_timestamp_ms = -1

    def detect(self, frame_bgr: np.ndarray) -> Optional[DetectedFace]:
        """Return the expression of the face in this frame, or None if there is no face."""
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.size == 0:
            raise ValueError("detect() needs a non-empty BGR image array (height, width, 3).")
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())
        if not result.face_blendshapes:
            return None
        values = blendshapes_from_categories(result.face_blendshapes[0], self._input_is_mirrored)
        return None if values is None else DetectedFace(values)

    def close(self) -> None:
        landmarker = getattr(self, "_landmarker", None)
        if landmarker is not None:
            landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "FaceDetector":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _next_timestamp_ms(self) -> int:
        """VIDEO mode needs timestamps that strictly increase."""
        timestamp = int(time.monotonic() * 1000)
        if timestamp <= self._last_timestamp_ms:
            timestamp = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp
        return timestamp


def download_face_model(url: str = config.FACE_MODEL_URL,
                        destination: Path = config.FACE_MODEL_PATH) -> Path:
    """Download the face model into the models/ folder."""
    try:
        return download_model(url, destination)
    except HandDetectionError as error:           # same download code as the hand model
        raise FaceDetectionError(str(error)) from error


def draw_blendshape_bars(frame: np.ndarray, face: Optional[DetectedFace]) -> None:
    """Draw the 24 expression numbers as small bars on the left of the frame."""
    shade = frame.copy()
    cv2.rectangle(shade, (0, 0), (250, 8 + 17 * NUM_FACE_FEATURES), (0, 0, 0), -1)
    cv2.addWeighted(shade, 0.55, frame, 0.45, 0, frame)
    for row, name in enumerate(FACE_BLENDSHAPE_NAMES):
        y = 18 + 17 * row
        cv2.putText(frame, name, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        if face is not None:
            width = int(round(float(face.blendshapes[row]) * 80))
            cv2.rectangle(frame, (160, y - 9), (160 + max(width, 0), y - 1), (0, 220, 0), -1)
        cv2.rectangle(frame, (160, y - 9), (240, y - 1), (110, 110, 110), 1)


# ----------------------------------------------------------------------
# Stand-alone test
# ----------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Face expression test for the FSL project.")
    parser.add_argument("--download", action="store_true", help="download the face model file and exit")
    parser.add_argument("--index", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--source", type=str, default=None, help="video file instead of a webcam")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


def run_face_test(args: argparse.Namespace) -> int:
    """Show the live expression numbers. Returns 0 on success, 1 on failure."""
    if args.download:
        if config.FACE_MODEL_PATH.is_file():
            print(f"Model already exists: {config.FACE_MODEL_PATH}\nDelete it first to download it again.")
            return 0
        try:
            download_face_model()
        except FaceDetectionError as error:
            print(f"[ERROR] {error}")
            return 1
        return 0

    try:
        detector = FaceDetector()
    except FaceDetectionError as error:
        print(f"[ERROR] {error}")
        return 1
    camera = Camera(source=args.source if args.source else args.index, mirror=config.MIRROR_PREVIEW)
    try:
        camera.open()
    except CameraError as error:
        detector.close()
        print(f"[ERROR] {error}")
        return 1

    if not args.no_display:
        print("Raise your eyebrows, open your mouth, smile: the matching bars should move. q / ESC quits.")
    frames = frames_with_face = 0
    fps, last = 0.0, time.perf_counter()
    try:
        while True:
            success, frame = camera.read()
            if not success:
                break
            frames += 1
            face = detector.detect(frame)
            frames_with_face += face is not None

            now = time.perf_counter()
            fps_now = 1.0 / max(now - last, 1e-6)
            fps, last = (fps_now if fps == 0.0 else 0.9 * fps + 0.1 * fps_now), now
            if not args.no_display:
                draw_blendshape_bars(frame, face)
                text, color = ("Face detected", (0, 255, 0)) if face is not None else ("No face detected", (0, 0, 255))
                cv2.putText(frame, f"{text} | FPS {fps:.0f}", (270, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                try:
                    cv2.imshow("FSL Face Expression Test (q / ESC to quit)", frame)
                except cv2.error:
                    print("[ERROR] OpenCV cannot open a window (is opencv-python-headless installed?).")
                    return 1
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if args.max_frames and frames >= args.max_frames:
                break
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()
    print(f"Frames read: {frames} | frames with a face: {frames_with_face}")
    return 0 if frames > 0 else 1


if __name__ == "__main__":
    sys.exit(run_face_test(_parse_args()))
