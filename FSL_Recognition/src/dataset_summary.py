"""Check and summarize the collected dataset.

Run from the project root:
    python -m src.dataset_summary            # print the summary
    python -m src.dataset_summary --save     # also save results/dataset_summary.csv

It reads every CSV in dataset/raw/<class>/, checks that the files are valid, and
shows how many samples, takes and participants each class has. It never changes
the data. Only what is really in the files is counted; nothing is invented.

The loader (`load_raw_dataset`) will be reused by preprocess.py in Stage 6, so
training uses exactly the same checks.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src import config
from src.collect_data import CSV_HEADER, META_COLUMNS
from src.feature_extraction import (
    FEATURE_SET_VERSION,
    FEATURE_VECTOR_SIZE,
    FACE_VECTOR_SIZE,
    HANDS_VECTOR_SIZE,
    get_feature_names,
    get_hand_feature_names,
)

FEATURE_COLUMNS = get_feature_names()
# Files recorded before Stage 11 had no face columns.
LEGACY_HANDS_ONLY_HEADER = META_COLUMNS + get_hand_feature_names()
# A class with the face visible in fewer than this share of its samples gets a warning.
MIN_FACE_COVERAGE = 0.8


def _read_valid_rows(path: Path, expected_class: str,
                     problems: List[str]) -> Optional[pd.DataFrame]:
    """Read one CSV. Returns clean rows, or None if the whole file must be skipped."""
    name = f"{expected_class}/{path.name}"
    try:
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, OSError) as error:
        problems.append(f"{name}: cannot be read ({error}). File skipped.")
        return None

    if list(table.columns) == LEGACY_HANDS_ONLY_HEADER:
        problems.append(f"{name}: recorded with the older hands-only feature set (no face numbers), which "
                        f"cannot be used with the current set ({FEATURE_SET_VERSION}). File skipped: "
                        "record again, or move it out of dataset/raw.")
        return None
    if list(table.columns) != CSV_HEADER:
        problems.append(f"{name}: columns do not match the current feature set. File skipped.")
        return None
    if table.empty:
        problems.append(f"{name}: has a header but no rows. File skipped.")
        return None

    # The folder name and the label inside the file must agree.
    wrong_label = table["class_name"] != expected_class
    if wrong_label.any():
        found = sorted(set(table.loc[wrong_label, "class_name"]))
        problems.append(f"{name}: class_name inside the file is {found}, but it is in the "
                        f"'{expected_class}' folder. File skipped.")
        return None

    # Convert numbers; anything unreadable becomes NaN and is removed below.
    for column in FEATURE_COLUMNS + ["take_id", "frame_index"]:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    values = table[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    bad_numbers = ~np.isfinite(values).all(axis=1) | table[["take_id", "frame_index"]].isna().any(axis=1).to_numpy()
    # A valid sample has at least one hand present (flags are 0 or 1).
    flags = table[["left_present", "right_present"]].to_numpy(dtype=np.float64)
    no_hand = ~(np.isin(flags, (0.0, 1.0)).all(axis=1) & (flags.sum(axis=1) > 0))
    # The face flag must be 0 or 1 (the scores themselves can be anything finite).
    bad_face_flag = ~np.isin(table["face_present"].to_numpy(dtype=np.float64), (0.0, 1.0))

    drop = bad_numbers | no_hand | bad_face_flag
    if drop.any():
        problems.append(f"{name}: {int(drop.sum())} invalid row(s) removed "
                        "(non-numeric, infinite, no hand, or a face flag that is not 0 or 1).")
        table = table[~drop]
    return table if not table.empty else None


def load_raw_dataset(raw_dir: Optional[Path] = None,
                     class_names: Optional[List[str]] = None) -> Tuple[pd.DataFrame, List[str]]:
    """Load all valid rows from dataset/raw.

    Returns (table, problems). `problems` lists every file or row that was skipped.
    """
    raw_dir = Path(raw_dir if raw_dir is not None else config.RAW_DIR)
    class_names = list(class_names if class_names is not None else config.CLASS_NAMES)
    problems: List[str] = []
    parts = []

    if not raw_dir.is_dir():
        return pd.DataFrame(columns=CSV_HEADER), [f"Folder not found: {raw_dir}"]

    for class_name in class_names:
        folder = raw_dir / class_name
        if not folder.is_dir():
            problems.append(f"Folder missing for class '{class_name}': {folder}")
            continue
        for path in sorted(folder.glob("*.csv")):
            rows = _read_valid_rows(path, class_name, problems)
            if rows is not None:
                parts.append(rows)

    # Folders that are not in CLASS_NAMES would otherwise be ignored silently.
    known = set(class_names)
    for folder in sorted(p for p in raw_dir.iterdir() if p.is_dir() and p.name not in known):
        if any(folder.glob("*.csv")):
            problems.append(f"Folder '{folder.name}' has CSV files but is not in CLASS_NAMES "
                            "(config.py). It was ignored.")

    table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=CSV_HEADER)
    return table, problems


def summarize(table: pd.DataFrame, class_names: List[str]) -> pd.DataFrame:
    """One row per class: samples, takes, participants, which hands and whether the face was seen.

    left_only / right_only / both_hands count the samples by which hand slots are
    filled. A sample with both hands may be a real two-hand sign, or a hand that
    appeared by mistake for a moment. with_face counts the samples in which a face
    was detected (needed for a hands+face model).
    """
    records = []
    for class_name in class_names:
        rows = table[table["class_name"] == class_name] if len(table) else table
        takes = rows[["participant_id", "session_id", "take_id"]].drop_duplicates()
        has_rows = len(rows) > 0
        left = rows["left_present"] == 1.0 if has_rows else None
        right = rows["right_present"] == 1.0 if has_rows else None
        records.append({
            "class": class_name,
            "samples": len(rows),
            "takes": len(takes),
            "participants": rows["participant_id"].nunique() if has_rows else 0,
            "left_only": int((left & ~right).sum()) if has_rows else 0,
            "right_only": int((right & ~left).sum()) if has_rows else 0,
            "both_hands": int((left & right).sum()) if has_rows else 0,
            "with_face": int((rows["face_present"] == 1.0).sum()) if has_rows else 0,
        })
    return pd.DataFrame(records)


def make_warnings(table: pd.DataFrame, summary: pd.DataFrame) -> List[str]:
    """Plain-language warnings about things that limit what the data can prove."""
    warnings = []
    empty = summary.loc[summary["samples"] == 0, "class"].tolist()
    if empty:
        warnings.append(f"No data yet for: {', '.join(empty)}.")

    participants = table["participant_id"].nunique() if len(table) else 0
    if participants == 1:
        warnings.append("Only 1 participant. A participant-independent test is impossible, so a "
                        "score from this data only shows the pipeline runs, NOT how well it "
                        "works on new people.")

    few_takes = summary.loc[(summary["samples"] > 0) & (summary["takes"] < 2), "class"].tolist()
    if few_takes:
        warnings.append(f"Fewer than 2 takes for: {', '.join(few_takes)}. Takes cannot be split "
                        "between training and testing.")

    filled = summary.loc[summary["samples"] > 0, "samples"]
    if len(filled) >= 2 and filled.max() > 2 * filled.min():
        warnings.append(f"Unbalanced classes: the largest has {filled.max() / filled.min():.1f}x "
                        "more samples than the smallest.")
    with_data = summary[summary["samples"] > 0]
    if len(with_data):
        if with_data["with_face"].sum() == 0:
            warnings.append("No face numbers in the data (recorded with --no-face?). A hands+face model "
                            "cannot be trained from it.")
        else:
            low = with_data[with_data["with_face"] < MIN_FACE_COVERAGE * with_data["samples"]]["class"].tolist()
            if low:
                warnings.append(f"The face was detected in fewer than {MIN_FACE_COVERAGE:.0%} of the samples "
                                f"for: {', '.join(low)}. Keep the face toward the camera and well lit.")
    return warnings


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize the collected FSL dataset.")
    parser.add_argument("--save", action="store_true",
                        help="save the per-class table to results/dataset_summary.csv")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    table, problems = load_raw_dataset()
    summary = summarize(table, list(config.CLASS_NAMES))

    print(f"Feature set {FEATURE_SET_VERSION}: {FEATURE_VECTOR_SIZE} numbers per sample "
          f"(hands {HANDS_VECTOR_SIZE} + face {FACE_VECTOR_SIZE}) | raw folder: {config.RAW_DIR}\n")
    print(summary.to_string(index=False))
    print(f"\nTotal: {len(table)} samples | {summary['takes'].sum()} takes | "
          f"{table['participant_id'].nunique() if len(table) else 0} participant(s)")

    if len(table):
        print("\nPer participant (samples per class):")
        counts = table.pivot_table(index="participant_id", columns="class_name",
                                   values="frame_index", aggfunc="count", fill_value=0)
        print(counts.reindex(columns=config.CLASS_NAMES, fill_value=0).to_string())

    if problems:
        print("\nPROBLEMS FOUND:")
        for line in problems:
            print(f"  - {line}")
    warnings = make_warnings(table, summary)
    if warnings:
        print("\nWARNINGS:")
        for line in warnings:
            print(f"  - {line}")
    if not problems and not warnings and len(table):
        print("\nNo problems found.")

    if args.save:
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = config.RESULTS_DIR / "dataset_summary.csv"
        summary.to_csv(out, index=False)
        print(f"\nSaved: {out}")
    return 0 if len(table) and not problems else 1


if __name__ == "__main__":
    sys.exit(main())
