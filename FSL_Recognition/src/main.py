"""Real-time FSL recognition from the webcam (Stage 8).

Run from the project root (after training a model):
    python -m src.main

Keys in the window:   + / -  raise / lower the confidence threshold by 5 points
                      q or ESC  quit

The pipeline (the same order as training):
    camera frame -> hand detection (+ face detection if the model uses the face)
                 -> feature extraction -> model -> label + confidence

`RecognitionPipeline` is the reusable part. The Tkinter app (Stage 9) uses it too,
so the command-line window and the GUI always behave the same.

IMPORTANT: the model was trained on mirrored webcam frames (MIRROR_PREVIEW in
config.py), so every source here is mirrored the same way.
"""

import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from src import config
from src.camera import Camera, CameraError
from src.face_detection import FaceDetectionError, FaceDetector
from src.feature_extraction import extract_full_features
from src.hand_detection import DetectedHand, HandDetectionError, HandDetector, draw_hands
from src.predict import (
    STATUS_NO_HAND,
    STATUS_OK,
    Prediction,
    SignPredictor,
)
from src.train import ModelError

THRESHOLD_STEP = 0.05

# Colors in BGR order.
COLOR_OK = (0, 200, 0)
COLOR_UNCERTAIN = (0, 165, 255)
COLOR_NO_HAND = (180, 180, 180)


@dataclass
class FrameResult:
    """Everything produced for one camera frame."""

    hands: List[DetectedHand]
    features: np.ndarray
    prediction: Prediction


class RecognitionPipeline:
    """Hand detection + feature extraction + prediction, in one object."""

    def __init__(self, model_path: Optional[Path] = None,
                 confidence_threshold: Optional[float] = None,
                 smoothing_window: Optional[int] = None,
                 max_hands: int = config.MAX_HANDS) -> None:
        # Load the model first: if it is missing we fail before touching the camera stack.
        self.predictor = SignPredictor(model_path, confidence_threshold, smoothing_window)
        self.detector = HandDetector(max_hands=max_hands, input_is_mirrored=config.MIRROR_PREVIEW)
        # The face detector is slower, so it only runs when the model really uses the face.
        self.face_detector: Optional[FaceDetector] = None
        if self.predictor.needs_face:
            try:
                self.face_detector = FaceDetector(input_is_mirrored=config.MIRROR_PREVIEW)
            except FaceDetectionError:
                self.detector.close()
                raise

    def process(self, frame_bgr: np.ndarray) -> FrameResult:
        """Run the whole pipeline on one (already mirrored) BGR frame."""
        hands = self.detector.detect(frame_bgr)
        face = self.face_detector.detect(frame_bgr) if self.face_detector is not None else None
        features = extract_full_features(hands, face)    # the SAME function used for training
        return FrameResult(hands, features, self.predictor.predict_features(features))

    def close(self) -> None:
        self.detector.close()
        if self.face_detector is not None:
            self.face_detector.close()

    def __enter__(self) -> "RecognitionPipeline":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def adjust_threshold(current: float, delta: float) -> float:
    """Move the threshold by `delta`, staying between 0 and 1."""
    return round(min(1.0, max(0.0, current + delta)), 2)


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------
def _text(frame: np.ndarray, text: str, origin, scale: float, color, thickness: int = 2) -> None:
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def draw_prediction_overlay(frame: np.ndarray, prediction: Prediction, fps: float) -> None:
    """Draw the detected sign, confidence and status on a dark band at the bottom."""
    height, width = frame.shape[:2]
    panel_top = height - 118
    shade = frame.copy()
    cv2.rectangle(shade, (0, panel_top), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(shade, 0.6, frame, 0.4, 0, frame)           # semi-transparent panel

    if prediction.status == STATUS_OK:
        color = COLOR_OK
    elif prediction.status == STATUS_NO_HAND:
        color = COLOR_NO_HAND
    else:
        color = COLOR_UNCERTAIN

    _text(frame, f"Detected Sign: {prediction.label.upper()}", (12, panel_top + 36), 1.0, color)

    if prediction.confidence is None:
        detail = "Confidence: -"
    elif prediction.status == STATUS_OK:
        detail = f"Confidence: {prediction.confidence:.1%}"
    else:
        detail = (f"Best guess: {prediction.best_guess} ({prediction.confidence:.0%}) "
                  f"- below {prediction.threshold:.0%}")
    _text(frame, detail, (12, panel_top + 70), 0.7, (255, 255, 255))

    hand_text = "No hand detected" if prediction.status == STATUS_NO_HAND else "Hand detected"
    _text(frame, f"Status: {hand_text} | Threshold {prediction.threshold:.0%} | FPS {fps:.0f}",
          (12, panel_top + 100), 0.55, (200, 200, 200), 1)
    _text(frame, "+ / - threshold   q quit", (width - 215, 22), 0.5, (255, 255, 255), 1)
    if prediction.face_detected is not None:                    # only for models that use the face
        seen = prediction.face_detected
        _text(frame, "Face: detected" if seen else "Face: NOT detected",
              (12, 24), 0.55, COLOR_OK if seen else COLOR_UNCERTAIN, 1)


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time FSL gesture recognition.")
    parser.add_argument("--index", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--source", default=None, help="video file instead of a webcam (for testing)")
    parser.add_argument("--threshold", type=float, default=None,
                        help=f"confidence threshold 0-1 (default {config.CONFIDENCE_THRESHOLD})")
    parser.add_argument("--smoothing", type=int, default=None,
                        help=f"frames to average, 1 = off (default {config.PREDICTION_SMOOTHING_WINDOW})")
    parser.add_argument("--no-display", action="store_true",
                        help="no window; print a summary of the predictions at the end")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = until you quit)")
    return parser.parse_args()


def run_realtime(args: argparse.Namespace) -> int:
    """Run the real-time loop. Returns 0 on success, 1 on failure."""
    try:
        pipeline = RecognitionPipeline(confidence_threshold=args.threshold,
                                       smoothing_window=args.smoothing)
    except (ModelError, HandDetectionError, FaceDetectionError, ValueError) as error:
        print(f"[ERROR] {error}")
        return 1

    camera = Camera(source=args.source if args.source else args.index, mirror=config.MIRROR_PREVIEW)
    try:
        camera.open()
    except CameraError as error:
        pipeline.close()
        print(f"[ERROR] {error}")
        return 1

    predictor, info = pipeline.predictor, pipeline.predictor.training_info
    print(f"Model: {info.get('model_type')} | classes: {', '.join(predictor.class_names)}")
    print(f"Features: {predictor.feature_view}" + (" (needs a visible face)" if predictor.needs_face else ""))
    print(f"Confidence threshold: {predictor.confidence_threshold:.0%} | "
          f"smoothing: {predictor.smoothing_window} frame(s)")
    if not info.get("participant_independent_split"):
        print("NOTE: this model was NOT validated on new participants, so its confidence and "
              "accuracy for other people are unknown.")
    if not predictor.supports_confidence:
        print("NOTE: this model gives no probabilities, so no confidence threshold is applied.")
    if not args.no_display:
        print("Press q or ESC in the window to quit.")

    counts: Counter = Counter()
    frames = frames_with_hand = 0
    fps, last_tick = 0.0, time.perf_counter()
    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Stopped: no more frames.")
                break
            frames += 1

            result = pipeline.process(frame)
            counts[result.prediction.label] += 1
            frames_with_hand += result.prediction.status != STATUS_NO_HAND

            now = time.perf_counter()
            fps_now = 1.0 / max(now - last_tick, 1e-6)
            fps = fps_now if fps == 0.0 else 0.9 * fps + 0.1 * fps_now
            last_tick = now

            if not args.no_display:
                draw_hands(frame, result.hands)
                draw_prediction_overlay(frame, result.prediction, fps)
                try:
                    cv2.imshow("FSL Recognition", frame)
                except cv2.error:
                    print("[ERROR] OpenCV cannot open a window (is opencv-python-headless installed?).")
                    return 1
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in (ord("+"), ord("=")):
                    predictor.confidence_threshold = adjust_threshold(predictor.confidence_threshold, THRESHOLD_STEP)
                elif key in (ord("-"), ord("_")):
                    predictor.confidence_threshold = adjust_threshold(predictor.confidence_threshold, -THRESHOLD_STEP)

            if args.max_frames and frames >= args.max_frames:
                break
    finally:
        camera.release()
        pipeline.close()
        cv2.destroyAllWindows()

    print(f"\nFrames: {frames} | frames with a hand: {frames_with_hand}")
    print("Predictions (frames per label):")
    for label, count in counts.most_common():
        print(f"  {label:<12}{count:>6}  ({count / frames:.1%})" if frames else f"  {label}: {count}")
    return 0 if frames > 0 else 1


if __name__ == "__main__":
    sys.exit(run_realtime(_parse_args()))
