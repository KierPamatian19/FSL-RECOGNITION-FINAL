"""Write a dataset description (a "dataset card") from the real data files.

Run from the project root:
    python -m src.dataset_card

It creates  results/dataset_card.md  with: number of classes, samples per class, takes,
participants, class distribution, the train/validation/test split, and the limitations
that follow from THESE numbers. Every number is counted from dataset/raw and
dataset/processed; nothing is typed in by hand or estimated.

Things only the research team can know (where the signs came from, who the participants
were, consent, recording conditions) are left as "TO COMPLETE" for you to fill in.
Re-run the command whenever the data changes.
"""

import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd

from src import config
from src.dataset_summary import MIN_FACE_COVERAGE, load_raw_dataset, summarize
from src.feature_extraction import (
    FACE_VECTOR_SIZE,
    FEATURE_SET_VERSION,
    FEATURE_VECTOR_SIZE,
    HANDS_VECTOR_SIZE,
)
from src.preprocess import SPLIT_NAMES, PreprocessError, load_processed_dataset

MIXED_HAND_SHARE = 0.10      # a class counts as "recorded with both hands" if the minority hand has >= 10%
IMBALANCE_RATIO = 2.0        # same rule as dataset_summary.py


def _md_table(headers: List[str], rows: List[List[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _percent(part: int, whole: int) -> str:
    return f"{part / whole:.1%}" if whole else "-"


def build_dataset_card(table: pd.DataFrame, summary: pd.DataFrame, problems: List[str],
                       split_info: Optional[dict], configured_classes: List[str]) -> str:
    """Return the dataset card as Markdown text. `table` must contain at least one row."""
    total = len(table)
    participants = sorted(table["participant_id"].unique())
    n_takes = int(summary["takes"].sum())
    with_data = summary.loc[summary["samples"] > 0, "class"].tolist()
    without = [c for c in configured_classes if c not in with_data]

    out = [
        "# Dataset card (generated)", "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} by `python -m src.dataset_card`.  ",
        "All numbers are counted from the files in `dataset/raw` and `dataset/processed`. "
        "Items marked **TO COMPLETE** must be filled in by the research team.", "",
        "## Overview", "",
        f"- Feature set: `{FEATURE_SET_VERSION}` ({FEATURE_VECTOR_SIZE} numbers per sample: hands "
        f"{HANDS_VECTOR_SIZE} + facial expression {FACE_VECTOR_SIZE}; no images or video were stored). A model can use "
        "the hands only or hands + face; both are trained from the same recordings.",
        f"- Classes configured: {len(configured_classes)} ({', '.join(configured_classes)}); classes with data: "
        f"{len(with_data)}" + (f"; **no data for: {', '.join(without)}**" if without else "") + ".",
        f"- Total samples: {total}; takes: {n_takes}; participants: {len(participants)} ({', '.join(participants)}).", "",
        "## Samples per class (class distribution)", "",
    ]
    rows = [[r["class"], r["samples"], _percent(r["samples"], total), r["takes"], r["participants"],
             r["left_only"], r["right_only"], r["both_hands"], _percent(r["with_face"], r["samples"])]
            for _, r in summary.iterrows()]
    rows.append(["**total**", total, "100%", n_takes, len(participants),
                 int(summary["left_only"].sum()), int(summary["right_only"].sum()), int(summary["both_hands"].sum()),
                 _percent(int(summary["with_face"].sum()), total)])
    out += [_md_table(["Class", "Samples", "Share", "Takes", "Participants", "Left hand only", "Right hand only",
                       "Both hands", "Face detected"], rows), "",
            "A *take* is one continuous recording of one sign. Samples inside a take are almost identical, so the "
            "amount of independent evidence is closer to the number of takes than to the number of samples.", "",
            "## Participants (anonymous codes)", ""]

    counts = table.pivot_table(index="participant_id", columns="class_name", values="frame_index",
                               aggfunc="count", fill_value=0)
    ordered = [c for c in configured_classes if c in counts.columns]
    rows = [[p] + [int(counts.loc[p, c]) for c in ordered] + [int(counts.loc[p].sum())] for p in participants]
    out += [_md_table(["Participant"] + ordered + ["Total"], rows), ""]

    out += ["## Train / validation / test split", ""]
    stale = False
    if split_info is None:
        out += ["The processed dataset has not been built yet. Run `python -m src.preprocess`.", ""]
    else:
        per_class = split_info["samples_per_class_and_split"]
        processed_rows = sum(sum(v.values()) for v in per_class.values())
        stale = processed_rows != total
        out += [f"- Split mode: **{split_info['split_mode_used']}**: {split_info['split_description']}.",
                f"- Participant-independent: **{'yes' if split_info.get('participant_independent') else 'no'}**; "
                f"random seed {split_info['random_state']}; held-out fractions: test {split_info['test_fraction']}, "
                f"validation {split_info['val_fraction']}.",
                "- Participants per split: " + "; ".join(
                    f"{s}: {', '.join(split_info['participants_per_split'][s]) or '(none)'}" for s in SPLIT_NAMES) + ".", ""]
        rows = [[c] + [v[s] for s in SPLIT_NAMES] + [sum(v.values())] for c, v in per_class.items()]
        rows.append(["**total**"] + [sum(v[s] for v in per_class.values()) for s in SPLIT_NAMES] + [processed_rows])
        out += [_md_table(["Class", "Train", "Validation", "Test", "Total"], rows), ""]
        if stale:
            out += [f"> **Out of date:** the processed dataset has {processed_rows} rows but `dataset/raw` now has "
                    f"{total}. Run `python -m src.preprocess` and `python -m src.train` again.", ""]
        if split_info.get("created_at"):
            out += [f"Split created: {split_info['created_at']}.", ""]

    # ---- limitations that follow from the numbers ----
    notes = []
    if len(participants) < 3:
        notes.append(f"Only {len(participants)} participant(s). A participant-independent test needs at least 3, so "
                     "scores from this data cannot show how the system works on new people.")
    if split_info is not None and not split_info.get("participant_independent"):
        notes.append(f"The split mode is `{split_info['split_mode_used']}`, which is not participant-independent: "
                     "evaluation scores are optimistic." + (" It is also LEAKY and must not be reported."
                                                            if split_info.get("leaky") else ""))
    few = summary.loc[(summary["samples"] > 0) & (summary["takes"] < 2), "class"].tolist()
    if few:
        notes.append(f"Fewer than 2 takes for: {', '.join(few)}. Takes cannot be split between training and testing.")
    filled = summary.loc[summary["samples"] > 0, "samples"]
    if len(filled) >= 2 and filled.max() > IMBALANCE_RATIO * filled.min():
        notes.append(f"Unbalanced classes: the largest has {filled.max() / filled.min():.1f}x more samples than the smallest.")
    for _, r in summary.iterrows():
        minority = min(r["left_only"], r["right_only"])
        if r["samples"] and r["left_only"] and r["right_only"] and minority / r["samples"] >= MIXED_HAND_SHARE:
            notes.append(f"'{r['class']}' was recorded with both hands ({_percent(r['left_only'], r['samples'])} left, "
                         f"{_percent(r['right_only'], r['samples'])} right). Left and right fill different parts of the "
                         "feature vector, so the model treats them as different patterns.")
    if without:
        notes.append(f"No data for: {', '.join(without)} (these classes are not learned).")
    if problems:
        notes.append(f"{len(problems)} raw file problem(s) were found and those files/rows were skipped; run "
                     "`python -m src.dataset_summary` for details.")
    with_data = summary[summary["samples"] > 0]
    if len(with_data):
        if with_data["with_face"].sum() == 0:
            notes.append("No face numbers in the data (recorded with --no-face?): a hands+face model cannot be trained.")
        else:
            low = with_data[with_data["with_face"] < MIN_FACE_COVERAGE * with_data["samples"]]["class"].tolist()
            if low:
                notes.append(f"The face was detected in fewer than {MIN_FACE_COVERAGE:.0%} of the samples for: "
                             f"{', '.join(low)}. A hands+face model sees empty face numbers in the rest.")
    notes += ["Facial-expression numbers come from a MediaPipe model: they depend on lighting and head pose, and a "
              "participant's habitual expression while signing could be learned instead of a meaningful non-manual "
              "marker. Eye gaze and head pose are not used.",
              "Each sample describes ONE frame (a hand pose). Movement over time is not captured, so signs that depend on "
              "motion may be hard to tell apart.",
              "Hand location relative to the face/body is discarded by the normalization, so signs that differ mainly by "
              "location may be confused.",
              "Frames were recorded with a mirrored webcam preview; models and data are only compatible with the same setting "
              f"(`MIRROR_PREVIEW` = {config.MIRROR_PREVIEW})."]
    out += ["## Limitations (derived from the numbers above)", ""] + [f"- {n}" for n in notes] + [""]

    out += ["## To complete by the research team (not generated)", "",
            "- Source used to validate each sign (FSL dictionary, Deaf community consultant, ...): **TO COMPLETE**",
            "- Participants: how they were recruited, age range, signing experience, handedness: **TO COMPLETE**",
            "- Consent procedure and ethics approval reference (the consent must cover the facial-expression numbers): **TO COMPLETE**",
            "- Which hand was used for each sign (recording policy): **TO COMPLETE**",
            "- Recording conditions (camera model, resolution, lighting, background, distance): **TO COMPLETE**", ""]
    return "\n".join(out)


def main() -> int:
    table, problems = load_raw_dataset()
    if table.empty:
        print("[ERROR] No valid data in dataset/raw. Collect data first (python -m src.collect_data).")
        return 1
    try:
        _, split_info = load_processed_dataset()
    except PreprocessError:
        split_info = None
    summary = summarize(table, list(config.CLASS_NAMES))
    card = build_dataset_card(table, summary, problems, split_info, list(config.CLASS_NAMES))

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = Path(config.RESULTS_DIR) / "dataset_card.md"
    path.write_text(card, encoding="utf-8")
    print(f"Saved: {path}")
    print("Open it, fill in the 'TO COMPLETE' items, and copy it into your research documents.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
