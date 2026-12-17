"""Evaluate the trained model on held-out data (Stage 7).

Run from the project root (after preprocess and train):
    python -m src.evaluate               # evaluates the TEST split (default)
    python -m src.evaluate --split val   # evaluates the validation split

Everything reported here is computed from the real predictions of the saved model
on the real held-out rows. Nothing is estimated or invented.

Results are saved in  results/evaluation_<split>/ :
    metrics.json              all numbers + how the data was split
    per_class_metrics.csv     precision / recall / F1 / support per class
    confusion_matrix.csv      the confusion matrix
    confusion_matrix.png      plot (counts and row-normalized)
    per_class_scores.png      bar chart of precision / recall / F1 per class

HOW TO READ THE NUMBERS
  accuracy   : fraction of samples predicted correctly.
  precision  : of the samples the model called class X, how many really were X.
  recall     : of the samples that really were X, how many the model found.
  F1         : balance of precision and recall (1.0 is perfect).
  macro avg  : plain average over classes (every class counts equally).
  weighted   : average weighted by how many samples each class has.
  confusion matrix: row = true class, column = predicted class.

ALWAYS quote the split mode with the scores. The plots and the saved JSON carry it
automatically so a result can never be mistaken for a participant-independent one.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")   # draw straight to image files; no window is needed
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa:A E402
from sklearn.metrics import (                                       # noqa: E402
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src import config                                              # noqa: E402
from src.preprocess import (                                        # noqa: E402
    PreprocessError,
    load_processed_dataset,
    split_fingerprint,
    split_xy,
)
from src.train import ModelError, load_model_bundle                 # noqa: E402

CONFIDENCE_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
EVALUABLE_SPLITS = ("test", "val")


class EvaluationError(Exception):
    """Raised when the evaluation cannot be done safely."""


# ----------------------------------------------------------------------
# The metrics (pure function: easy to test)
# ----------------------------------------------------------------------
def evaluate_predictions(y_true: Sequence[str], y_pred: Sequence[str], class_names: Sequence[str],
                         confidence: Optional[Sequence[float]] = None) -> dict:
    """Compute all metrics from true labels and predicted labels.

    Classes that never occur in `y_true` have undefined recall/F1; they are
    reported as None and left out of the macro and weighted averages.
    """
    y_true, y_pred = np.asarray(y_true, dtype=str), np.asarray(y_pred, dtype=str)
    labels = [str(name) for name in class_names]
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and the same length.")
    unknown = (set(y_true) | set(y_pred)) - set(labels)
    if unknown:
        raise ValueError(f"Labels not in class_names: {sorted(unknown)}")

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    predicted_count = matrix.sum(axis=0)

    per_class = {}
    for i, name in enumerate(labels):
        has_support = support[i] > 0
        per_class[name] = {
            # precision is undefined only if the class was never predicted AND never true
            "precision": float(precision[i]) if (has_support or predicted_count[i] > 0) else None,
            "recall": float(recall[i]) if has_support else None,
            "f1": float(f1[i]) if has_support else None,
            "support": int(support[i]),
            "predicted_as_this_class": int(predicted_count[i]),
        }

    present = [name for i, name in enumerate(labels) if support[i] > 0]
    overall = {"accuracy": float(accuracy_score(y_true, y_pred)), "n_samples": int(len(y_true)),
               "n_correct": int((y_true == y_pred).sum()), "classes_evaluated": present}
    for average in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=present, average=average, zero_division=0)
        overall[f"{average}_precision"], overall[f"{average}_recall"], overall[f"{average}_f1"] = \
            float(p), float(r), float(f)

    # The most frequent mistakes, e.g. "kumusta was predicted as hindi 12 times".
    confusions = [{"true": labels[i], "predicted": labels[j], "count": int(matrix[i, j])}
                  for i in range(len(labels)) for j in range(len(labels))
                  if i != j and matrix[i, j] > 0]
    confusions.sort(key=lambda item: -item["count"])

    result = {"overall": overall, "per_class": per_class, "labels": labels,
              "confusion_matrix": matrix.tolist(), "top_confusions": confusions[:5]}

    if confidence is not None:
        confidence = np.asarray(confidence, dtype=float)
        correct = y_true == y_pred
        table = []
        for threshold in CONFIDENCE_THRESHOLDS:
            accepted = confidence >= threshold
            table.append({
                "threshold": threshold,
                "fraction_accepted": float(accepted.mean()),
                "accuracy_among_accepted": float(correct[accepted].mean()) if accepted.any() else None,
            })
        result["confidence"] = {
            "mean_when_correct": float(confidence[correct].mean()) if correct.any() else None,
            "mean_when_wrong": float(confidence[~correct].mean()) if (~correct).any() else None,
            "by_threshold": table,
        }
    return result


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------
def save_confusion_matrix_plot(matrix: Sequence[Sequence[int]], labels: List[str],
                               path: Path, subtitle: str) -> None:
    """Counts on the left, row-normalized (recall) on the right."""
    counts = np.asarray(matrix, dtype=float)
    row_sums = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums > 0)

    figure, axes = plt.subplots(1, 2, figsize=(5 + 2.2 * len(labels), 2.6 + 1.1 * len(labels)))
    try:
        for axis, data, title, is_count in ((axes[0], counts, "Counts", True),
                                            (axes[1], normalized, "Row-normalized (share of true class)", False)):
            image = axis.imshow(data, cmap="Blues", vmin=0, vmax=None if is_count else 1)
            axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
            axis.set_yticks(range(len(labels)), labels)
            axis.set_xlabel("Predicted class")
            axis.set_ylabel("True class")
            axis.set_title(title)
            threshold = data.max() / 2 if data.max() > 0 else 1
            for i in range(len(labels)):
                for j in range(len(labels)):
                    text = f"{int(data[i, j])}" if is_count else f"{data[i, j]:.0%}"
                    axis.text(j, i, text, ha="center", va="center",
                              color="white" if data[i, j] > threshold else "black")
            figure.colorbar(image, ax=axis, fraction=0.046)
        figure.suptitle(f"Confusion matrix\n{subtitle}", fontsize=10)
        figure.tight_layout()
        figure.savefig(path, dpi=150)
    finally:
        plt.close(figure)


def save_per_class_plot(per_class: Dict[str, dict], path: Path, subtitle: str) -> None:
    """Grouped bars of precision, recall and F1 for each class."""
    names = list(per_class)
    metrics = ("precision", "recall", "f1")
    width = 0.25
    figure, axis = plt.subplots(figsize=(max(6, 1.8 * len(names) + 2), 4.5))
    try:
        for offset, metric in enumerate(metrics):
            values = [per_class[n][metric] for n in names]
            heights = [0.0 if v is None else v for v in values]
            positions = np.arange(len(names)) + (offset - 1) * width
            axis.bar(positions, heights, width, label=metric)
            for x, v in zip(positions, values):
                axis.text(x, (0 if v is None else v) + 0.01, "n/a" if v is None else f"{v:.2f}",
                          ha="center", fontsize=7)
        axis.set_xticks(np.arange(len(names)), [f"{n}\n(n={per_class[n]['support']})" for n in names])
        axis.set_ylim(0, 1.12)
        axis.set_ylabel("Score")
        axis.set_title(f"Per-class scores\n{subtitle}", fontsize=10)
        axis.legend(loc="lower right")
        figure.tight_layout()
        figure.savefig(path, dpi=150)
    finally:
        plt.close(figure)


# ----------------------------------------------------------------------
# Running an evaluation
# ----------------------------------------------------------------------
def _clean(value):
    """Make a structure safe for JSON (numpy numbers -> Python, NaN -> None)."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run_evaluation(split: str = "test", results_dir: Optional[Path] = None,
                   processed_dir: Optional[Path] = None, model_path: Optional[Path] = None) -> dict:
    """Evaluate the saved model on one split, save results, and return them."""
    if split not in EVALUABLE_SPLITS:
        raise EvaluationError(f"You can evaluate {EVALUABLE_SPLITS}. "
                              "The training split is not a valid test of the model.")

    table, split_info = load_processed_dataset(processed_dir)
    bundle = load_model_bundle(model_path)
    training_info = bundle["training_info"]

    # Refuse if the data was split again after this model was trained.
    saved_fingerprint = training_info.get("split_fingerprint")
    if saved_fingerprint is None:
        raise EvaluationError("This model was saved without a split fingerprint (older version). "
                              "Train again:  python -m src.train")
    if saved_fingerprint != split_fingerprint(table):
        raise EvaluationError(
            "The dataset was split again after this model was trained, so some '" + split +
            "' rows may have been used for training. Evaluating now would give a falsely good "
            "score. Train again:  python -m src.train")

    X, y_true = split_xy(table, split)
    if len(y_true) == 0:
        raise EvaluationError(f"The '{split}' split is empty (too few takes/participants to make one).")
    model, class_names = bundle["model"], bundle["class_names"]
    unknown = sorted(set(y_true) - set(class_names))
    if unknown:
        raise EvaluationError(f"The {split} data contains classes the model never learned: {unknown}. "
                              "Train again so the model knows them.")

    y_pred = model.predict(X)
    confidence = model.predict_proba(X).max(axis=1) if hasattr(model, "predict_proba") else None
    result = evaluate_predictions(y_true, y_pred, class_names, confidence)

    rows = table[table["split"] == split]
    mode = split_info["split_mode_used"]
    caveats = []
    if split_info.get("leaky"):
        caveats.append("LEAKY random split: do NOT report this score as a research result.")
    elif not split_info.get("participant_independent"):
        caveats.append("Split is not participant-independent (same participant(s) in training and "
                       "evaluation): the score is OPTIMISTIC and does not show how the system "
                       "works on new people.")
    n_takes = int(rows[["participant_id", "session_id", "take_id"]].drop_duplicates().shape[0])
    caveats.append(f"These {len(rows)} samples come from only {n_takes} take(s) and "
                   f"{rows['participant_id'].nunique()} participant(s). Samples inside one take are "
                   "highly similar, so the real amount of independent evidence is closer to the "
                   "number of takes/participants than to the number of samples.")
    if split == "val":
        caveats.append("This is the validation split, not the final test split.")

    result["context"] = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "split_evaluated": split,
        "split_mode_used": mode,
        "split_description": split_info["split_description"],
        "participant_independent": bool(split_info.get("participant_independent")),
        "leaky": bool(split_info.get("leaky")),
        "n_samples": int(len(rows)),
        "n_takes": n_takes,
        "n_participants": int(rows["participant_id"].nunique()),
        "model_type": training_info.get("model_type"),
        "model_trained_at": training_info.get("trained_at"),
        "n_train_samples": training_info.get("n_train_samples"),
        "n_training_participants": training_info.get("n_training_participants"),
        "model_classes": class_names,
        "caveats": caveats,
    }

    folder = Path(results_dir if results_dir is not None else config.RESULTS_DIR) / f"evaluation_{split}"
    folder.mkdir(parents=True, exist_ok=True)
    subtitle = f"{split} split | split mode: {mode}" + (
        " (LEAKY)" if result["context"]["leaky"] else
        "" if result["context"]["participant_independent"] else " (optimistic: not participant-independent)")

    with open(folder / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(_clean(result), file, indent=2)
    pd.DataFrame(result["per_class"]).T.rename_axis("class").to_csv(folder / "per_class_metrics.csv")
    pd.DataFrame(result["confusion_matrix"], index=result["labels"], columns=result["labels"]) \
        .rename_axis("true \\ predicted").to_csv(folder / "confusion_matrix.csv")
    save_confusion_matrix_plot(result["confusion_matrix"], result["labels"],
                               folder / "confusion_matrix.png", subtitle)
    save_per_class_plot(result["per_class"], folder / "per_class_scores.png", subtitle)
    result["saved_to"] = str(folder)
    return result


def format_report(result: dict) -> str:
    """The text printed in the terminal."""
    ctx, overall = result["context"], result["overall"]
    pct = lambda v: "n/a" if v is None else f"{v:.1%}"
    lines = [
        f"EVALUATION of the '{ctx['split_evaluated']}' split",
        f"Split mode: {ctx['split_mode_used']}  ->  {ctx['split_description']}",
        f"Model: {ctx['model_type']} trained on {ctx['n_train_samples']} samples "
        f"({ctx['n_training_participants']} participant(s)) | "
        f"evaluated on {ctx['n_samples']} samples from {ctx['n_takes']} take(s), "
        f"{ctx['n_participants']} participant(s)",
        "",
        f"Accuracy:           {pct(overall['accuracy'])}  ({overall['n_correct']} of {overall['n_samples']} correct)",
        f"Macro precision:    {pct(overall['macro_precision'])}",
        f"Macro recall:       {pct(overall['macro_recall'])}",
        f"Macro F1:           {pct(overall['macro_f1'])}",
        f"Weighted F1:        {pct(overall['weighted_f1'])}",
        "",
        "Per class:",
        f"  {'class':<12}{'precision':>10}{'recall':>9}{'F1':>8}{'support':>9}",
    ]
    for name, m in result["per_class"].items():
        lines.append(f"  {name:<12}{pct(m['precision']):>10}{pct(m['recall']):>9}{pct(m['f1']):>8}{m['support']:>9}")

    lines += ["", "Confusion matrix (row = true class, column = predicted class):"]
    width = max(len(n) for n in result["labels"]) + 2
    lines.append("  " + " " * width + "".join(f"{n:>{width}}" for n in result["labels"]))
    for name, row in zip(result["labels"], result["confusion_matrix"]):
        lines.append("  " + f"{name:<{width}}" + "".join(f"{v:>{width}}" for v in row))

    if result["top_confusions"]:
        lines += ["", "Most frequent mistakes:"]
        lines += [f"  {c['true']} predicted as {c['predicted']}: {c['count']} time(s)"
                  for c in result["top_confusions"]]
    else:
        lines += ["", "No mistakes on this data."]

    if "confidence" in result:
        c = result["confidence"]
        lines += ["", f"Average confidence when correct: {pct(c['mean_when_correct'])} | "
                      f"when wrong: {pct(c['mean_when_wrong'])}",
                  "Confidence threshold -> share of samples accepted / accuracy among accepted:"]
        lines += [f"  >= {t['threshold']:.0%}: accepted {pct(t['fraction_accepted'])}, "
                  f"accuracy {pct(t['accuracy_among_accepted'])}" for t in c["by_threshold"]]

    lines += ["", "CAVEATS:"] + [f"  - {text}" for text in ctx["caveats"]]
    lines += ["", f"Saved to: {result['saved_to']}"]
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the trained FSL model.")
    parser.add_argument("--split", choices=EVALUABLE_SPLITS, default="test")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        result = run_evaluation(args.split)
    except (EvaluationError, ModelError, PreprocessError) as error:
        print(f"[ERROR] {error}")
        return 1
    print(format_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())