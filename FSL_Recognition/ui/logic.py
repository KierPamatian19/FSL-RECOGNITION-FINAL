"""Non-visual logic for the Tkinter app (Stage 9).

Nothing in this file imports tkinter, so all of it can be tested without a
window. ui/app.py only draws widgets and calls the classes and functions here.

  RecognitionSession   owns the camera, hand detector and predictor
  describe_prediction  turns a Prediction into the texts/colors the GUI shows
  PredictionHistory    log of recognized signs (+ counters + CSV export)
  BackgroundTask       runs slow work (training, evaluation) in a thread
  run_training_job / run_evaluation_job   what the Train / Evaluate buttons do
  parse_settings       validates the Settings dialog
  frame_to_image       converts an OpenCV frame for display
"""

import csv
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from src import config
from src.camera import Camera, CameraError
from src.collect_data import CollectionError, CollectionSession, Collector
from src.evaluate import EvaluationError, format_report, run_evaluation
from src.compare_features import compare_views, format_comparison, save_comparison
from src.face_detection import FaceDetectionError, FaceDetector
from src.feature_extraction import FEATURE_VIEWS, HANDS_VECTOR_SIZE, check_view, extract_full_features
from src.hand_detection import DetectedHand, HandDetectionError, HandDetector, draw_hands
from src.predict import STATUS_NO_HAND, STATUS_OK, STATUS_UNCERTAIN, Prediction, SignPredictor
from src.preprocess import (
    PreprocessError,
    build_processed_dataset,
    load_processed_dataset,
    write_processed_dataset,
)
from src.train import ModelError, save_model_bundle, train_model

STATUS_NO_MODEL = "no_model"
NO_MODEL_LABEL = "No model"
MAX_CAMERA_INDEX = 9
MAX_SMOOTHING = 30


class SessionError(Exception):
    """A problem the user can understand (camera or hand model); the message is shown as is."""


# ----------------------------------------------------------------------
# Live recognition session
# ----------------------------------------------------------------------
@dataclass
class GuiFrame:
    """Everything the GUI needs for one camera frame."""

    image: np.ndarray            # BGR frame with the hand skeleton already drawn
    hands: List[DetectedHand]
    features: np.ndarray
    prediction: Prediction
    fps: float
    face_active: bool = False        # True while a face detector is running

    @property
    def hand_present(self) -> bool:
        return bool(self.features[:2].any())

    @property
    def face_present(self) -> bool:
        """True if a face was detected in this frame (only meaningful when face_active)."""
        return bool(self.features[HANDS_VECTOR_SIZE])


class RecognitionSession:
    """Camera + hand detector + (optional) predictor, started and stopped as a unit.

    The camera and hand detection work even when no model has been trained yet; the
    prediction then says "No model" so the GUI can explain what to do.
    """

    def __init__(self, camera_source: Union[int, str] = config.CAMERA_INDEX,
                 threshold: Optional[float] = None, smoothing: Optional[int] = None,
                 model_path: Optional[Path] = None) -> None:
        self.camera_source = camera_source
        self.threshold = config.CONFIDENCE_THRESHOLD if threshold is None else threshold
        self.smoothing = config.PREDICTION_SMOOTHING_WINDOW if smoothing is None else smoothing
        self.model_path = model_path
        self.model_message: Optional[str] = None     # why there is no model (None = model loaded)
        self._camera: Optional[Camera] = None
        self._detector: Optional[HandDetector] = None
        self._predictor: Optional[SignPredictor] = None
        self._face_detector: Optional[FaceDetector] = None   # runs only when needed
        self._record_face = False                            # True while the Record Data window is open
        self._fps = 0.0
        self._last_tick = 0.0

    @property
    def running(self) -> bool:
        return self._camera is not None

    @property
    def has_model(self) -> bool:
        return self._predictor is not None

    @property
    def class_names(self) -> List[str]:
        return list(self._predictor.class_names) if self._predictor else list(config.CLASS_NAMES)

    def start(self) -> None:
        """Open the camera and hand detector. Raises SessionError with a clear message."""
        if self.running:
            return
        try:
            detector = HandDetector(input_is_mirrored=config.MIRROR_PREVIEW)
        except HandDetectionError as error:
            raise SessionError(str(error)) from error
        camera = Camera(source=self.camera_source, mirror=config.MIRROR_PREVIEW)
        try:
            camera.open()
        except CameraError as error:
            detector.close()
            raise SessionError(str(error)) from error

        self._detector, self._camera = detector, camera
        self._fps, self._last_tick = 0.0, time.perf_counter()
        self.reload_model()

    def reload_model(self) -> None:
        """(Re)load the trained model, e.g. after training. Never raises."""
        self._predictor, self.model_message = None, None
        try:
            self._predictor = SignPredictor(self.model_path, self.threshold, self.smoothing)
        except (ModelError, ValueError) as error:
            self.model_message = str(error)
        if self.running:
            try:
                self._sync_face_detector()      # a hands+face model needs the face detector
            except SessionError as error:
                self._predictor, self.model_message = None, str(error)

    def enable_face_recording(self, enabled: bool) -> None:
        """Turn the face detector on for recording (or off again). Raises SessionError if the
        face model is missing. Models that use the face keep it on regardless."""
        self._record_face = enabled
        if self.running:
            self._sync_face_detector()

    def _sync_face_detector(self) -> None:
        """Run the face detector only while something needs it (it is slower than hands alone)."""
        needed = self._record_face or (self._predictor is not None and self._predictor.needs_face)
        if needed and self._face_detector is None:
            try:
                self._face_detector = FaceDetector(input_is_mirrored=config.MIRROR_PREVIEW)
            except FaceDetectionError as error:
                raise SessionError(str(error)) from error
        elif not needed and self._face_detector is not None:
            self._face_detector.close()
            self._face_detector = None

    def step(self) -> GuiFrame:
        """Read one frame and run the pipeline. Raises SessionError if the camera stops."""
        if not self.running:
            raise SessionError("The camera is not running.")
        success, frame = self._camera.read()
        if not success:
            raise SessionError("The camera stopped delivering frames (it was disconnected, "
                               "or a video file ended).")

        hands = self._detector.detect(frame)
        face = self._face_detector.detect(frame) if self._face_detector is not None else None
        features = extract_full_features(hands, face)    # same function as training
        if self._predictor is not None:
            prediction = self._predictor.predict_features(features)
        else:
            prediction = Prediction(NO_MODEL_LABEL, STATUS_NO_MODEL, None, None, self.threshold)
        draw_hands(frame, hands)

        now = time.perf_counter()
        instant = 1.0 / max(now - self._last_tick, 1e-6)
        self._fps = instant if self._fps == 0.0 else 0.9 * self._fps + 0.1 * instant
        self._last_tick = now
        return GuiFrame(frame, hands, features, prediction, self._fps, self._face_detector is not None)

    def stop(self) -> None:
        """Release the camera and the detector. Safe to call twice."""
        if self._camera is not None:
            self._camera.release()
            self._camera = None
        if self._detector is not None:
            self._detector.close()
            self._detector = None
        if self._face_detector is not None:
            self._face_detector.close()
            self._face_detector = None

    def set_threshold(self, value: float) -> None:
        self.threshold = value
        if self._predictor is not None:
            self._predictor.confidence_threshold = value

    def set_smoothing(self, value: int) -> None:
        self.smoothing = value
        if self._predictor is not None:
            self._predictor.smoothing_window = value


# ----------------------------------------------------------------------
# What to show for a prediction
# ----------------------------------------------------------------------
@dataclass
class DisplayInfo:
    sign_text: str
    color_key: str            # "ok", "uncertain", "no_hand" or "no_model"
    confidence_text: str
    confidence_percent: float
    status_text: str
    detail_text: str


def describe_prediction(prediction: Prediction, hand_present: bool) -> DisplayInfo:
    """Texts and colors for the big sign display, confidence and status."""
    hand_text = "Hand detected" if hand_present else "No hand detected"
    if prediction.status == STATUS_NO_MODEL:
        return DisplayInfo("NO MODEL", "no_model", "Confidence: -", 0.0, hand_text,
                           "No trained model yet. Click Train Model (you need collected data first).")
    if prediction.status == STATUS_NO_HAND:
        return DisplayInfo("NO HAND", "no_hand", "Confidence: -", 0.0, "No hand detected",
                           "Show your hand to the camera.")

    confidence = prediction.confidence
    text = "Confidence: -" if confidence is None else f"Confidence: {confidence:.1%}"
    percent = 0.0 if confidence is None else confidence * 100
    # A hands+face model that cannot see a face is working with empty face numbers.
    face_note = ("Face not detected: this model also uses facial expression, so keep your face "
                 "toward the camera." if prediction.face_detected is False else "")
    if prediction.status == STATUS_UNCERTAIN:
        detail = (f"Best guess: {prediction.best_guess} ({confidence:.0%}), below the "
                  f"{prediction.threshold:.0%} threshold. {face_note}").strip()
        return DisplayInfo("UNCERTAIN", "uncertain", text, percent, hand_text, detail)
    return DisplayInfo(prediction.label.upper(), "ok", text, percent, hand_text, face_note)


# ----------------------------------------------------------------------
# History of recognized signs
# ----------------------------------------------------------------------
@dataclass
class HistoryEntry:
    time: str
    sign: str
    confidence: float


class HistoryError(Exception):
    """Raised when the history cannot be exported."""


class PredictionHistory:
    """Logs a sign once it has been stable for a few frames.

    A sign is written to the history only when the same class has been predicted
    for `stable_frames` frames in a row (so a one-frame flicker is not logged) and it
    differs from the last logged sign. When the hand disappears, the same sign can be
    logged again the next time it is shown.
    """

    def __init__(self, stable_frames: int = 8, max_entries: int = 500) -> None:
        if stable_frames < 1 or max_entries < 1:
            raise ValueError("stable_frames and max_entries must be at least 1.")
        self.stable_frames = stable_frames
        self.max_entries = max_entries
        self.entries: List[HistoryEntry] = []
        self.counts: Counter = Counter()
        self.total = 0
        self._candidate: Optional[str] = None
        self._candidate_frames = 0
        self._confidence_sum = 0.0
        self._last_logged: Optional[str] = None

    def update(self, prediction: Prediction) -> Optional[HistoryEntry]:
        """Call once per frame. Returns the new entry if one was just logged."""
        if prediction.status != STATUS_OK or prediction.confidence is None:
            self._candidate, self._candidate_frames, self._confidence_sum = None, 0, 0.0
            if prediction.status == STATUS_NO_HAND:
                self._last_logged = None             # hand left: allow the same sign again
            return None

        if prediction.label != self._candidate:
            self._candidate, self._candidate_frames, self._confidence_sum = prediction.label, 0, 0.0
        self._candidate_frames += 1
        self._confidence_sum += prediction.confidence

        if self._candidate_frames == self.stable_frames and prediction.label != self._last_logged:
            entry = HistoryEntry(datetime.now().strftime("%H:%M:%S"), prediction.label,
                                 self._confidence_sum / self._candidate_frames)
            self.entries.append(entry)
            if len(self.entries) > self.max_entries:
                self.entries.pop(0)
            self.counts[prediction.label] += 1
            self.total += 1
            self._last_logged = prediction.label
            return entry
        return None

    def reset_tracking(self) -> None:
        """Forget the sign being tracked (used when the camera stops)."""
        self._candidate, self._candidate_frames, self._confidence_sum = None, 0, 0.0
        self._last_logged = None

    def clear(self) -> None:
        self.entries.clear()
        self.counts.clear()
        self.total = 0
        self.reset_tracking()

    def export_csv(self, path: Union[str, Path]) -> int:
        """Write the history to a CSV file. Returns the number of rows written."""
        if not self.entries:
            raise HistoryError("The history is empty; there is nothing to export.")
        try:
            with open(path, "w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["time", "sign", "confidence"])
                for entry in self.entries:
                    writer.writerow([entry.time, entry.sign, f"{entry.confidence:.4f}"])
        except OSError as error:
            raise HistoryError(f"Could not write the file: {error}") from error
        return len(self.entries)


# ----------------------------------------------------------------------
# Slow work in a background thread
# ----------------------------------------------------------------------
@dataclass
class TaskResult:
    success: bool
    message: str
    details: str = ""


_KNOWN_ERRORS = (PreprocessError, ModelError, EvaluationError, CollectionError, FaceDetectionError)


class BackgroundTask:
    """Runs `function` in a thread so the window never freezes.

    The thread never touches any widget. The GUI calls poll() from its own timer;
    it returns None until the work has finished, then a TaskResult.
    """

    def __init__(self, name: str, function: Callable[[], str]) -> None:
        self.name = name
        self._function = function
        self._done = threading.Event()
        self._result: Optional[TaskResult] = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    @property
    def running(self) -> bool:
        return self._thread.is_alive() and not self._done.is_set()

    def poll(self) -> Optional[TaskResult]:
        return self._result if self._done.is_set() else None

    def _run(self) -> None:
        try:
            self._result = TaskResult(True, self._function())
        except _KNOWN_ERRORS as error:
            self._result = TaskResult(False, str(error))
        except Exception as error:                    # any other failure must not stay silent
            self._result = TaskResult(False, f"{type(error).__name__}: {error}",
                                      traceback.format_exc())
        finally:
            self._done.set()


def run_training_job(feature_view: str = "hands") -> str:
    """What the Train Model button does: preprocess, train, save. Returns a text report.

    `feature_view` is "hands" (baseline) or "hands_face" (hands + facial expression).
    """
    check_view(feature_view)
    table, info = build_processed_dataset()
    write_processed_dataset(table, info)
    table, info = load_processed_dataset()
    model, training = train_model(table, info, feature_view=feature_view)
    path = save_model_bundle(model, training)

    lines = [f"Split mode: {info['split_mode_used']}  ->  {info['split_description']}",
             f"Participants: {info['n_participants']} | takes: {info['n_takes']}", "",
             "Samples per class (train / val / test):"]
    for name, counts in info["samples_per_class_and_split"].items():
        lines.append(f"  {name:<12}{counts['train']:>5}{counts['val']:>6}{counts['test']:>6}")
    lines += ["", f"Trained '{training['model_type']}' on {training['n_train_samples']} samples from "
                  f"{training['n_training_participants']} participant(s).",
              f"Classes learned: {', '.join(training['class_names'])}",
              f"Features: {training['feature_view']} ({training['n_features']} numbers per sample)",
              f"Training accuracy: {training['train_accuracy']:.1%} (on data it already saw; "
              "NOT a performance measure)"]
    if training["val_accuracy"] is not None:
        lines.append(f"Validation accuracy: {training['val_accuracy']:.1%} "
                     f"on {training['n_val_samples']} samples")
    if not training["participant_independent_split"]:
        lines.append("\nNOTE: the split is NOT participant-independent, so results are "
                     "optimistic and must be reported with that limitation.")
    lines += [f"\nSaved model: {path}", "Click Evaluate Model to measure it on the held-out test data."]
    return "\n".join(lines)


def run_comparison_job() -> str:
    """What the Compare Features button does: hands-only vs hands+face on the same split."""
    table, info = load_processed_dataset()
    result = compare_views(table, info)
    result["saved_to"] = str(save_comparison(result))
    return format_comparison(result)


def run_evaluation_job(split: str = "test") -> str:
    """What the Evaluate Model button does. Returns the full text report."""
    return format_report(run_evaluation(split))


def start_data_collection(participant_id: str) -> Collector:
    """Create the objects the Record Data window needs. Raises CollectionError for a bad ID."""
    session = CollectionSession(participant_id.strip())
    return Collector(session)


# ----------------------------------------------------------------------
# Settings and image helpers
# ----------------------------------------------------------------------
def parse_settings(threshold_percent, smoothing, camera_index) -> Tuple[float, int, int]:
    """Check the values typed in the Settings dialog.

    Returns (threshold 0-1, smoothing frames, camera index) or raises ValueError with a
    message that can be shown to the user.
    """
    try:
        percent = float(threshold_percent)
    except (TypeError, ValueError):
        raise ValueError("The confidence threshold must be a number.") from None
    if not 0.0 <= percent <= 100.0 or percent != percent:
        raise ValueError("The confidence threshold must be between 0% and 100%.")
    try:
        window = int(str(smoothing).strip())
    except ValueError:
        raise ValueError("Smoothing must be a whole number of frames (1 = off).") from None
    if not 1 <= window <= MAX_SMOOTHING:
        raise ValueError(f"Smoothing must be between 1 and {MAX_SMOOTHING} frames.")
    try:
        index = int(str(camera_index).strip())
    except ValueError:
        raise ValueError("The camera index must be a whole number (0 = default camera).") from None
    if not 0 <= index <= MAX_CAMERA_INDEX:
        raise ValueError(f"The camera index must be between 0 and {MAX_CAMERA_INDEX}.")
    return round(percent / 100.0, 4), window, index


def parse_feature_view(value) -> str:
    """Check the feature view chosen in the Settings dialog."""
    text = str(value).strip()
    if text not in FEATURE_VIEWS:
        raise ValueError(f"Choose the features from: {', '.join(FEATURE_VIEWS)}.")
    return text


def frame_to_image(frame_bgr: np.ndarray, max_width: int, max_height: int) -> Image.Image:
    """Convert an OpenCV BGR frame to a PIL image that fits in the given box."""
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.size == 0:
        raise ValueError("frame_to_image needs a non-empty BGR image array.")
    image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    image.thumbnail((max_width, max_height))        # keeps the aspect ratio; only shrinks
    return image
