"""Predict an FSL sign from extracted features (Stage 8).

This module knows nothing about cameras or windows. It takes the FULL feature vector
(153 numbers: hands + face) made by feature_extraction.extract_full_features() and
returns a Prediction. It uses only the numbers its model was trained on (hands, or
hands + face). The camera loop (main.py) and the Tkinter app both use it.

    predictor = SignPredictor()                       # loads models/fsl_model.pkl
    prediction = predictor.predict_features(features)
    prediction.label        # "salamat", "Uncertain" or "No hand"
    prediction.confidence   # 0.0 - 1.0 (None if there is no hand)

What the labels mean:
  - a class name  : the model's best guess reached the confidence threshold.
  - "Uncertain"   : a hand is visible but the best guess is below the threshold.
                    `best_guess` still tells you what the model leaned towards.
  - "No hand"     : no hand in the frame; the model is not asked.

Confidence is the model's probability for its best guess. It is NOT a guarantee
of being correct: a model can be confidently wrong, especially on people or
signs it has never seen. Tune the threshold using data from several participants.

Smoothing: single-frame answers flicker. With smoothing_window = N, the
probabilities of the last N frames are averaged before deciding. This steadies
the display but reacts about N frames later. It is reset whenever the hand
disappears, so an old sign never lingers. (evaluate.py scores single frames, so
it does not include the effect of smoothing.)
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional

import numpy as np

from src import config
from src.feature_extraction import HANDS_VECTOR_SIZE, select_view, validate_feature_vector, view_needs_face
from src.train import ModelError, load_model_bundle

STATUS_OK = "ok"
STATUS_UNCERTAIN = "uncertain"
STATUS_NO_HAND = "no_hand"


@dataclass
class Prediction:
    """The result for one frame.

    Attributes:
        label: class name, config.UNCERTAIN_LABEL, or config.NO_HAND_LABEL.
        status: "ok", "uncertain" or "no_hand".
        confidence: probability (0-1) of the best guess; None if no hand, or if
            the model cannot give probabilities.
        best_guess: the most likely class even when uncertain (None if no hand).
        probabilities: probability of every class (empty if not available).
        threshold: the confidence threshold that was applied.
        probabilities: probability of every class (empty if not available).
        face_detected: whether a face was seen; None if the model does not use the face.
    """

    label: str
    status: str
    confidence: Optional[float]
    best_guess: Optional[str]
    threshold: float
    probabilities: Dict[str, float] = field(default_factory=dict)
    face_detected: Optional[bool] = None


class SignPredictor:
    """Loads the saved model bundle and predicts signs from feature vectors."""

    def __init__(self, model_path: Optional[Path] = None,
                 confidence_threshold: Optional[float] = None,
                 smoothing_window: Optional[int] = None) -> None:
        bundle = load_model_bundle(model_path)        # raises ModelError with a clear message
        self._model = bundle["model"]
        self.class_names: List[str] = [str(name) for name in bundle["class_names"]]
        self.training_info: dict = bundle["training_info"]
        # Which numbers the model was trained on: "hands" or "hands_face".
        self.feature_view: str = bundle["feature_metadata"]["feature_view"]
        self.needs_face: bool = view_needs_face(self.feature_view)

        model_classes = getattr(self._model, "classes_", None)
        if model_classes is None or [str(c) for c in model_classes] != self.class_names:
            raise ModelError("The model's classes do not match the saved class names. Train again.")

        # A random forest can split one prediction across many parallel workers, but for a
        # single sample starting those workers has a cost and can make it slower. One is enough.
        if hasattr(self._model, "n_jobs"):
            self._model.n_jobs = 1
        self._can_give_probabilities = hasattr(self._model, "predict_proba")

        self._threshold = 0.0
        self.confidence_threshold = (config.CONFIDENCE_THRESHOLD
                                     if confidence_threshold is None else confidence_threshold)
        self._history: Deque[np.ndarray] = deque()
        self._smoothing_window = 1
        self.smoothing_window = (config.PREDICTION_SMOOTHING_WINDOW
                                 if smoothing_window is None else smoothing_window)

    # ------------------------------------------------------------------
    @property
    def confidence_threshold(self) -> float:
        return self._threshold

    @confidence_threshold.setter
    def confidence_threshold(self, value: float) -> None:
        if not isinstance(value, (int, float, np.floating)) or not 0.0 <= float(value) <= 1.0:
            raise ValueError("confidence_threshold must be a number between 0 and 1.")
        self._threshold = float(value)

    @property
    def smoothing_window(self) -> int:
        """How many recent frames are averaged (1 = no smoothing)."""
        return self._smoothing_window

    @smoothing_window.setter
    def smoothing_window(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError("smoothing_window must be a whole number >= 1 (1 = no smoothing).")
        self._smoothing_window = int(value)
        self._history = deque(self._history, maxlen=self._smoothing_window)   # keeps the newest frames

    @property
    def supports_confidence(self) -> bool:
        """False if the model cannot output probabilities (then no threshold is applied)."""
        return self._can_give_probabilities

    def reset(self) -> None:
        """Forget the smoothing history (called automatically when the hand disappears)."""
        self._history.clear()

    # ------------------------------------------------------------------
    def predict_features(self, features: np.ndarray) -> Prediction:
        """Predict from one FULL feature vector (shape (153,): hands, then face).

        Raises ValueError if the vector has the wrong size or contains NaN/infinity.
        """
        validate_feature_vector(features)
        features = np.asarray(features, dtype=np.float32)

        if not features[:2].any():                    # both "present" hand flags are 0
            self.reset()
            return Prediction(config.NO_HAND_LABEL, STATUS_NO_HAND, None, None, self._threshold)

        # Only the numbers this model was trained on are given to it.
        row = select_view(features, self.feature_view).reshape(1, -1)
        face_detected = bool(features[HANDS_VECTOR_SIZE]) if self.needs_face else None
        if not self._can_give_probabilities:
            guess = str(self._model.predict(row)[0])
            return Prediction(guess, STATUS_OK, None, guess, self._threshold, {}, face_detected)

        self._history.append(self._model.predict_proba(row)[0])
        averaged = np.mean(self._history, axis=0)
        best_index = int(np.argmax(averaged))
        confidence = float(averaged[best_index])
        best_guess = self.class_names[best_index]
        probabilities = {name: float(p) for name, p in zip(self.class_names, averaged)}

        if confidence >= self._threshold:
            return Prediction(best_guess, STATUS_OK, confidence, best_guess,
                              self._threshold, probabilities, face_detected)
        return Prediction(config.UNCERTAIN_LABEL, STATUS_UNCERTAIN, confidence, best_guess,
                          self._threshold, probabilities, face_detected)
