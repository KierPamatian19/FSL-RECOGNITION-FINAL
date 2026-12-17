"""Train the baseline classifier (Stage 6).

Run from the project root (after python -m src.preprocess):
    python -m src.train

It trains ONLY on rows marked "train" in dataset/processed/dataset.csv. The test
rows are never touched here; evaluate.py (Stage 7) uses them.

Which numbers the model learns from is chosen with --features:
    python -m src.train                       hands only (the baseline)
    python -m src.train --features hands_face hands + facial expression
Both are trained from the same recordings and the same split, so they can be compared
fairly (see compare_features.py). The choice is stored in the model.

The result is saved to models/fsl_model.pkl as ONE bundle containing:
  - the trained model
  - the class names
  - the feature layout it expects (so live prediction can check it matches)
  - information about how it was trained (split mode, library versions, ...)

Replacing the model later (SVM, neural network, ...): write a function that
returns a scikit-learn style classifier (with fit / predict / predict_proba) and
add it to MODEL_BUILDERS. Nothing else in the project needs to change.

SECURITY: .pkl files are Python pickles. Only load model files you created
yourself or got from someone you trust.
"""

import argparse
import platform
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from src import config
from src.feature_extraction import FEATURE_VIEWS, VIEW_SIZES, check_view, get_feature_metadata, view_needs_face
from src.preprocess import (
    PreprocessError,
    face_coverage,
    load_processed_dataset,
    split_fingerprint,
    split_xy,
)

MODEL_FORMAT_VERSION = 2
# A hands+face model needs the face in most training samples; otherwise its face numbers are empty.
MIN_TRAIN_FACE_COVERAGE = 0.5


class ModelError(Exception):
    """Raised when a model cannot be trained, saved or loaded."""


# ----------------------------------------------------------------------
# Models that can be trained
# ----------------------------------------------------------------------
def build_random_forest(random_state: int) -> RandomForestClassifier:
    """The baseline: many decision trees that vote.

    class_weight="balanced" gives rarer classes more weight, so a class with fewer
    samples is not ignored.
    """
    return RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=random_state,   # same seed -> same model every time
        n_jobs=-1,                   # use all CPU cores
    )


# To add another model, add a line here, e.g. "svm": build_svm
MODEL_BUILDERS: Dict[str, Callable[[int], object]] = {
    "random_forest": build_random_forest,
}


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def train_model(table: pd.DataFrame, split_info: dict, model_type: str = "random_forest",
                random_state: int = 42, feature_view: str = "hands") -> Tuple[object, dict]:
    """Train on the "train" rows. Returns (fitted model, training info).

    `feature_view` is "hands" or "hands_face": which numbers the model learns from.
    """
    if model_type not in MODEL_BUILDERS:
        raise ModelError(f"Unknown model type '{model_type}'. Available: {sorted(MODEL_BUILDERS)}.")
    try:
        check_view(feature_view)
    except ValueError as error:
        raise ModelError(str(error)) from error
    train_face_coverage = face_coverage(table, "train")
    if view_needs_face(feature_view) and train_face_coverage < MIN_TRAIN_FACE_COVERAGE:
        raise ModelError(
            f"A hands+face model needs the face in most training samples, but the face was detected in only "
            f"{train_face_coverage:.0%} of them. Record with the face model installed "
            "(python -m src.face_detection --download), with your face toward the camera, "
            "or train a hands-only model (--features hands).")

    X_train, y_train = split_xy(table, "train", feature_view)
    if len(y_train) == 0:
        raise ModelError("There are no training samples.")
    if len(set(y_train)) < 2:
        raise ModelError("Training data contains only one class; need at least 2.")

    model = MODEL_BUILDERS[model_type](random_state)
    model.fit(X_train, y_train)

    X_val, y_val = split_xy(table, "val", feature_view)
    info = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "model_type": model_type,
        "random_state": random_state,
        "hyperparameters": model.get_params(),
        "class_names": [str(name) for name in model.classes_],
        "feature_view": feature_view,
        "n_features": int(X_train.shape[1]),
        "face_coverage_train": train_face_coverage,
        "n_train_samples": int(len(y_train)),
        "n_val_samples": int(len(y_val)),
        # Accuracy on the data the model has already seen. Always high; it only
        # shows the model can fit its data. NOT a measure of performance.
        "train_accuracy": float(model.score(X_train, y_train)),
        "val_accuracy": float(model.score(X_val, y_val)) if len(y_val) else None,
        "split_fingerprint": split_fingerprint(table),   # lets evaluate.py detect a changed split
        "split_mode_used": split_info.get("split_mode_used"),
        "leaky_split": bool(split_info.get("leaky", False)),
        "participant_independent_split": bool(split_info.get("participant_independent", False)),
        "n_training_participants": int(table.loc[table["split"] == "train", "participant_id"].nunique()),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
    }
    return model, info


def save_model_bundle(model: object, training_info: dict, path: Optional[Path] = None) -> Path:
    """Save the model and everything needed to use it correctly, in one file."""
    path = Path(path if path is not None else config.MODEL_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "format_version": MODEL_FORMAT_VERSION,
        "model": model,
        "class_names": training_info["class_names"],
        "feature_metadata": get_feature_metadata(training_info.get("feature_view", "hands")),
        "training_info": training_info,
    }
    temp_path = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(bundle, temp_path)
    temp_path.replace(path)          # rename only after the file is completely written
    return path


def load_model_bundle(path: Optional[Path] = None) -> dict:
    """Load a saved bundle and check it is compatible with the current code."""
    path = Path(path if path is not None else config.MODEL_PATH)
    if not path.is_file():
        raise ModelError(f"Model file not found: {path}\n"
                         "Train a model first:  python -m src.preprocess  then  python -m src.train")
    try:
        bundle = joblib.load(path)
    except Exception as error:       # joblib/pickle can raise many kinds of errors
        raise ModelError(f"Could not read the model file {path.name} ({error}). "
                         "It may be damaged. Train again.") from error

    required = {"format_version", "model", "class_names", "feature_metadata", "training_info"}
    if not isinstance(bundle, dict) or not required <= set(bundle):
        raise ModelError("This file is not a valid FSL model bundle. Train again.")
    if bundle["format_version"] != MODEL_FORMAT_VERSION:
        raise ModelError("The model file has an older/newer format. Train again.")

    saved = bundle["feature_metadata"]
    view = saved.get("feature_view")
    if view not in VIEW_SIZES:
        raise ModelError("The model does not say which features it uses (saved by an older version). "
                         "Train again.")
    current = get_feature_metadata(view)
    for key in ("feature_set_version", "vector_size", "view_size", "mirrored_input", "face_features"):
        if saved.get(key) != current[key]:
            raise ModelError(
                f"The model was trained with {key}={saved.get(key)!r}, but the current code "
                f"uses {current[key]!r}. Using it would give wrong predictions. "
                "Collect/process data and train again.")

    trained_with = bundle["training_info"].get("sklearn_version")
    if trained_with and trained_with != sklearn.__version__:
        warnings.warn(f"Model was trained with scikit-learn {trained_with}, but {sklearn.__version__} "
                      "is installed. If predictions look wrong, train again.")
    return bundle


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the FSL gesture classifier.")
    parser.add_argument("--model", choices=sorted(MODEL_BUILDERS), default="random_forest")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: %(default)s)")
    parser.add_argument("--features", choices=FEATURE_VIEWS, default=config.DEFAULT_FEATURE_VIEW,
                        help="hands = hands only, hands_face = hands + facial expression (default: %(default)s)")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        table, split_info = load_processed_dataset()
        print(f"Dataset split mode: {split_info['split_mode_used']} "
              f"({split_info['split_description']})")
        model, info = train_model(table, split_info, args.model, args.seed, args.features)
        path = save_model_bundle(model, info)
    except (PreprocessError, ModelError) as error:
        print(f"[ERROR] {error}")
        return 1

    print(f"\nTrained '{info['model_type']}' on {info['n_train_samples']} samples "
          f"from {info['n_training_participants']} participant(s).")
    print(f"Classes learned: {', '.join(info['class_names'])}")
    print(f"Features: {info['feature_view']} ({info['n_features']} numbers per sample)")
    if view_needs_face(info["feature_view"]):
        print(f"Face detected in {info['face_coverage_train']:.0%} of the training samples. "
              "Live recognition with this model needs the face model and a visible face.")
    print(f"Training accuracy: {info['train_accuracy']:.1%}  "
          "(on data the model already saw; NOT a performance measure)")
    if info["val_accuracy"] is not None:
        print(f"Validation accuracy: {info['val_accuracy']:.1%} on {info['n_val_samples']} samples")
    else:
        print("No validation split in this dataset.")
    if not info["participant_independent_split"]:
        print("\nNOTE: the data split is NOT participant-independent. Test results will be "
              "optimistic and must be reported with that limitation.")
    print(f"\nSaved model: {path}")
    print("Next: python -m src.evaluate   (Stage 7) to measure it on the held-out test data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
