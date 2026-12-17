"""Build the processed dataset and the train / validation / test split (Stage 6).

Run from the project root:
    python -m src.preprocess

What it does:
  1. Loads every valid raw CSV (using the same checks as dataset_summary.py).
  2. Assigns each row to "train", "val" or "test" WITHOUT LEAKAGE (see below).
  3. Writes  dataset/processed/dataset.csv  (all rows + a `split` column)
     and        dataset/processed/split_info.json  (how the split was made).

train.py and evaluate.py both read dataset.csv, so they always agree on which
rows are training data and which are test data.

WHY THE SPLIT IS NOT RANDOM
Samples from one take look almost identical. If a random split puts some of a take
in training and the rest in testing, the model is tested on near-copies of what it
already saw, and the score looks great for the wrong reason. So whole groups are
kept together:

  participant : whole PARTICIPANTS go to train/val/test. This is the honest test
                for a system meant to work on new people. Used when there are at
                least 3 participants.
  take        : whole TAKES go to train/val/test. Used when there are fewer than 3
                participants. The same person appears in training and testing, so
                the score is OPTIMISTIC. It cannot show how the system works on
                new people.
  random      : individual samples are shuffled. LEAKY. Only for debugging the
                pipeline. Never report a score from this mode.

Keep the saved split_mode in mind whenever you quote a result.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src import config
from src.collect_data import META_COLUMNS
from src.dataset_summary import FEATURE_COLUMNS, load_raw_dataset
from src.feature_extraction import FEATURE_SET_VERSION, VIEW_SIZES, check_view

SPLIT_NAMES = ("train", "val", "test")
PROCESSED_CSV_NAME = "dataset.csv"
SPLIT_INFO_NAME = "split_info.json"
MIN_PARTICIPANTS_FOR_PARTICIPANT_SPLIT = 3
SPLIT_MODES = ("auto", "participant", "take", "random")

SPLIT_DESCRIPTIONS = {
    "participant": "participant-independent (whole participants held out)",
    "take": "take-independent only: the same participant(s) appear in train and test, "
            "so the score is OPTIMISTIC and does not show how it works on new people",
    "random": "random per-sample split: LEAKY, for pipeline debugging only",
}


class PreprocessError(Exception):
    """Raised when the dataset cannot be processed or split."""


# ----------------------------------------------------------------------
# Splitting helpers
# ----------------------------------------------------------------------
def choose_holdout_counts(n_groups: int, test_fraction: float, val_fraction: float) -> Tuple[int, int]:
    """How many of `n_groups` go to test and to validation (the rest train).

    The test part always gets at least 1 group. The validation part is only used
    when there are at least 5 groups, so training keeps enough data.
    """
    if n_groups < 2:
        raise ValueError("Need at least 2 groups to make a split.")
    n_test = max(1, int(n_groups * test_fraction + 0.5))
    n_val = max(1, int(n_groups * val_fraction + 0.5)) if n_groups >= 5 else 0
    while n_groups - n_test - n_val < 1:         # always keep at least 1 for training
        if n_val > 0:
            n_val -= 1
        else:
            n_test -= 1
    return n_test, n_val


def assign_groups(groups: Sequence, rng: np.random.Generator, n_test: int, n_val: int) -> Dict:
    """Shuffle the groups (reproducibly) and label them test / val / train."""
    ordered = sorted(groups)                      # sorted first so the result depends only on the seed
    shuffled = [ordered[i] for i in rng.permutation(len(ordered))]
    labels = {}
    for position, group in enumerate(shuffled):
        if position < n_test:
            labels[group] = "test"
        elif position < n_test + n_val:
            labels[group] = "val"
        else:
            labels[group] = "train"
    return labels


def _split_by_participant(table: pd.DataFrame, rng, test_f: float, val_f: float) -> List[str]:
    participants = sorted(table["participant_id"].unique())
    n_test, n_val = choose_holdout_counts(len(participants), test_f, val_f)
    labels = assign_groups(participants, rng, n_test, n_val)
    return [labels[p] for p in table["participant_id"]]


def _split_by_take(table: pd.DataFrame, classes: List[str], rng, test_f: float, val_f: float) -> List[str]:
    row_keys = list(zip(table["participant_id"], table["session_id"], table["take_id"].astype(int)))
    row_class = table["class_name"].to_numpy()
    result = ["train"] * len(table)
    for class_name in classes:                    # each class is split on its own, so every class is in every split
        rows = np.where(row_class == class_name)[0]
        takes = sorted({row_keys[i] for i in rows})
        if len(takes) < 2:
            raise PreprocessError(
                f"Class '{class_name}' has only {len(takes)} take. A take-independent split "
                "needs at least 2 takes per class. Record more takes, or use "
                "--split-mode random ONLY to debug the pipeline.")
        n_test, n_val = choose_holdout_counts(len(takes), test_f, val_f)
        labels = assign_groups(takes, rng, n_test, n_val)
        for i in rows:
            result[i] = labels[row_keys[i]]
    return result


def _split_random(table: pd.DataFrame, classes: List[str], rng, test_f: float, val_f: float) -> List[str]:
    row_class = table["class_name"].to_numpy()
    result = ["train"] * len(table)
    for class_name in classes:
        rows = np.where(row_class == class_name)[0]
        if len(rows) < 2:
            raise PreprocessError(f"Class '{class_name}' has fewer than 2 samples.")
        n_test, n_val = choose_holdout_counts(len(rows), test_f, val_f)
        shuffled = rows[rng.permutation(len(rows))]
        for i in shuffled[:n_test]:
            result[i] = "test"
        for i in shuffled[n_test:n_test + n_val]:
            result[i] = "val"
    return result


# ----------------------------------------------------------------------
# Building the processed dataset
# ----------------------------------------------------------------------
def build_processed_dataset(
    split_mode: str = "auto",
    seed: int = 42,
    test_fraction: float = 0.2,
    val_fraction: float = 0.2,
    raw_dir: Optional[Path] = None,
    class_names: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Load the raw data, split it, and return (table with a `split` column, info)."""
    if split_mode not in SPLIT_MODES:
        raise PreprocessError(f"Unknown split mode '{split_mode}'. Choose from {SPLIT_MODES}.")
    if not (0 < test_fraction < 0.5 and 0 <= val_fraction < 0.5):
        raise PreprocessError("test_fraction must be between 0 and 0.5, val_fraction between 0 and 0.5.")

    configured = list(class_names if class_names is not None else config.CLASS_NAMES)
    table, raw_problems = load_raw_dataset(raw_dir, configured)
    if table.empty:
        raise PreprocessError("No valid data found in dataset/raw. Collect data first "
                              "(python -m src.collect_data), then check it with "
                              "python -m src.dataset_summary.")

    warnings: List[str] = []
    classes = [name for name in configured if (table["class_name"] == name).any()]
    missing = [name for name in configured if name not in classes]
    if missing:
        warnings.append(f"No data for: {', '.join(missing)}. These classes will NOT be learned.")
    if len(classes) < 2:
        raise PreprocessError("Need data for at least 2 classes to train a classifier.")

    participants = sorted(table["participant_id"].unique())
    mode = split_mode
    if mode == "auto":
        mode = "participant" if len(participants) >= MIN_PARTICIPANTS_FOR_PARTICIPANT_SPLIT else "take"
    if mode == "participant" and len(participants) < MIN_PARTICIPANTS_FOR_PARTICIPANT_SPLIT:
        raise PreprocessError(f"A participant-independent split needs at least "
                              f"{MIN_PARTICIPANTS_FOR_PARTICIPANT_SPLIT} participants; found {len(participants)}.")

    rng = np.random.default_rng(seed)
    if mode == "participant":
        labels = _split_by_participant(table, rng, test_fraction, val_fraction)
    elif mode == "take":
        labels = _split_by_take(table, classes, rng, test_fraction, val_fraction)
    else:
        labels = _split_random(table, classes, rng, test_fraction, val_fraction)

    table = table.copy()
    table["split"] = labels
    # Keep columns in a fixed order: identifiers, features, split.
    table = table[META_COLUMNS + FEATURE_COLUMNS + ["split"]].reset_index(drop=True)

    # --- sanity checks on the result ---
    counts = pd.crosstab(table["class_name"], table["split"]).reindex(
        index=classes, columns=list(SPLIT_NAMES), fill_value=0)
    for class_name in classes:
        if counts.loc[class_name, "train"] == 0:
            raise PreprocessError(f"Class '{class_name}' has no training samples after the split "
                                  "(its data came from held-out participants). Collect data from "
                                  "more participants.")
    no_test = [name for name in classes if counts.loc[name, "test"] == 0]
    if no_test:
        warnings.append(f"No test samples for: {', '.join(no_test)}. Their scores cannot be measured.")
    if mode != "participant":
        warnings.append(f"Split mode '{mode}': {SPLIT_DESCRIPTIONS[mode]}.")
    if mode == "random":
        warnings.append("Do NOT report scores from a random split as research results.")
    if counts["val"].sum() == 0:
        warnings.append("No validation split (too few groups). Training uses fixed settings, "
                        "so this does not block training.")

    info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "feature_set_version": FEATURE_SET_VERSION,
        "split_mode_requested": split_mode,
        "split_mode_used": mode,
        "split_description": SPLIT_DESCRIPTIONS[mode],
        "leaky": mode == "random",
        "participant_independent": mode == "participant",
        "random_state": seed,
        "test_fraction": test_fraction,
        "val_fraction": val_fraction,
        "class_names_trained": classes,
        "classes_without_data": missing,
        "n_participants": len(participants),
        "participants": participants,
        "n_takes": int(table[["participant_id", "session_id", "take_id"]].drop_duplicates().shape[0]),
        "face_coverage": face_coverage(table),
        "samples_per_class_and_split": {c: {s: int(counts.loc[c, s]) for s in SPLIT_NAMES} for c in classes},
        "participants_per_split": {s: sorted(table.loc[table["split"] == s, "participant_id"].unique())
                                   for s in SPLIT_NAMES},
        "warnings": warnings,
        "raw_file_problems": raw_problems,
    }
    return table, info


def write_processed_dataset(table: pd.DataFrame, info: dict,
                            processed_dir: Optional[Path] = None) -> Path:
    """Save dataset.csv and split_info.json. Returns the CSV path."""
    folder = Path(processed_dir if processed_dir is not None else config.PROCESSED_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / PROCESSED_CSV_NAME
    table.to_csv(csv_path, index=False, float_format="%.6f")
    with open(folder / SPLIT_INFO_NAME, "w", encoding="utf-8") as file:
        json.dump(info, file, indent=2)
    return csv_path


# ----------------------------------------------------------------------
# Loading it again (used by train.py and evaluate.py)
# ----------------------------------------------------------------------
def load_processed_dataset(processed_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, dict]:
    """Load dataset.csv and split_info.json, checking that they are valid."""
    folder = Path(processed_dir if processed_dir is not None else config.PROCESSED_DIR)
    csv_path, info_path = folder / PROCESSED_CSV_NAME, folder / SPLIT_INFO_NAME
    if not csv_path.is_file() or not info_path.is_file():
        raise PreprocessError(f"Processed dataset not found in {folder}. "
                              "Run:  python -m src.preprocess")

    try:
        text_columns = {name: str for name in
                        ("participant_id", "session_id", "class_name", "feature_set_version", "split")}
        table = pd.read_csv(csv_path, dtype=text_columns, keep_default_na=False)
        with open(info_path, "r", encoding="utf-8") as file:
            info = json.load(file)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, json.JSONDecodeError, OSError) as error:
        raise PreprocessError(f"Cannot read the processed dataset: {error}. "
                              "Run python -m src.preprocess again.") from error

    expected = META_COLUMNS + FEATURE_COLUMNS + ["split"]
    if list(table.columns) != expected:
        raise PreprocessError("dataset.csv has unexpected columns. Run python -m src.preprocess again.")
    if table.empty:
        raise PreprocessError("dataset.csv is empty. Run python -m src.preprocess again.")
    if set(table["feature_set_version"]) != {FEATURE_SET_VERSION}:
        raise PreprocessError(f"dataset.csv was built with a different feature set than the current "
                              f"'{FEATURE_SET_VERSION}'. Run python -m src.preprocess again.")
    if not set(table["split"]) <= set(SPLIT_NAMES):
        raise PreprocessError("dataset.csv has invalid values in the 'split' column.")
    values = table[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise PreprocessError("dataset.csv contains NaN or infinite feature values.")
    return table, info


def split_fingerprint(table: pd.DataFrame) -> str:
    """A short code that identifies exactly which row belongs to which split.

    train.py saves it inside the model; evaluate.py checks it. If the dataset was
    split again after training (different seed, new data...), the codes differ and
    evaluate.py refuses to run, because test rows might have been used for training.
    """
    columns = ["participant_id", "session_id", "class_name", "take_id", "frame_index", "split"]
    keys = table[columns].astype(str).agg("|".join, axis=1)
    return hashlib.sha256("\n".join(sorted(keys)).encode("utf-8")).hexdigest()


def split_xy(table: pd.DataFrame, split: str, view: str = "hands") -> Tuple[np.ndarray, np.ndarray]:
    """Features (float32 matrix) and labels (text array) of one split.

    `view` chooses which numbers are returned: "hands" (128 columns) or "hands_face"
    (153 columns). The processed dataset always contains all of them.
    """
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}.")
    columns = FEATURE_COLUMNS[:VIEW_SIZES[check_view(view)]]
    part = table[table["split"] == split]
    return part[columns].to_numpy(dtype=np.float32), part["class_name"].to_numpy(dtype=str)


def face_coverage(table: pd.DataFrame, split: Optional[str] = None) -> float:
    """Share (0-1) of the samples in which a face was detected. 0.0 for an empty selection."""
    part = table if split is None else table[table["split"] == split]
    return float((part["face_present"] == 1.0).mean()) if len(part) else 0.0


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the processed FSL dataset and split.")
    parser.add_argument("--split-mode", choices=SPLIT_MODES, default="auto",
                        help="auto = participant split if >= 3 participants, else take split")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: %(default)s)")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        table, info = build_processed_dataset(args.split_mode, args.seed,
                                              args.test_fraction, args.val_fraction)
        path = write_processed_dataset(table, info)
    except PreprocessError as error:
        print(f"[ERROR] {error}")
        return 1

    print(f"Split mode: {info['split_mode_used']}  ->  {info['split_description']}")
    print(f"Random seed: {info['random_state']} | participants: {info['n_participants']} "
          f"| takes: {info['n_takes']}\n")
    counts = pd.DataFrame(info["samples_per_class_and_split"]).T[list(SPLIT_NAMES)]
    counts["total"] = counts.sum(axis=1)
    counts.index.name = "class"
    print("Samples per class and split:")
    print(counts.to_string())
    print(f"\nTotal rows: {len(table)}")
    if info["raw_file_problems"]:
        print("\nRaw files with problems (skipped or partly removed):")
        for line in info["raw_file_problems"]:
            print(f"  - {line}")
    if info["warnings"]:
        print("\nWARNINGS:")
        for line in info["warnings"]:
            print(f"  - {line}")
    print(f"\nSaved: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
