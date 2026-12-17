"""Does facial expression help? Compare a hands-only model with a hands+face model.

Run from the project root (after python -m src.preprocess):
    python -m src.compare_features

It trains BOTH models on exactly the same training rows (same seed, same settings) and
measures both on exactly the same held-out rows, so the only difference is the features.
It reports accuracy and macro-F1 for each, per-class F1, and how much the difference
could be due to chance.

HOW TO READ THE RESULT
  The "95% interval" comes from resampling the test TAKES with replacement (a bootstrap).
  Samples inside one take are near-copies, so takes, not samples, are the unit of evidence.
    - If the interval for (hands+face minus hands) contains 0, this data does NOT show that
      the face helps (or hurts): the difference could be chance.
    - If the whole interval is above 0, the face helped on this test set.
    - With few takes or participants the interval is very wide. That is the honest answer:
      you need more participants, not a cleverer statistic.
  A positive result here is about THIS test set only. It supports the claim "facial
  expression helps recognize these signs" only if the split is participant-independent,
  there are several test participants, and your FSL source says the signs use expression.

Saved to results/feature_comparison/ : comparison.json, per_class_f1.csv, comparison.png
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")   # draw straight to image files; no window is needed
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402
from sklearn.metrics import f1_score                                # noqa: E402

from src import config                                              # noqa: E402
from src.evaluate import EvaluationError, _clean, evaluate_predictions  # noqa: E402
from src.preprocess import (                                        # noqa: E402
    PreprocessError,
    face_coverage,
    load_processed_dataset,
    split_xy,
)
from src.train import ModelError, train_model                       # noqa: E402

VIEWS = ("hands", "hands_face")
DEFAULT_BOOTSTRAP = 2000
MIN_GROUPS_FOR_INTERVAL = 2
FEW_GROUPS = 5


def bootstrap_difference(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                         groups: List[tuple], n_bootstrap: int, seed: int) -> Optional[Dict[str, dict]]:
    """How much could (B minus A) change if the test takes were different?

    A = hands only, B = hands + face. The test takes are resampled with replacement
    `n_bootstrap` times; for each resample accuracy and macro-F1 of both models are
    recomputed. Returns None if there are too few takes (or n_bootstrap is 0).
    """
    unique = sorted(set(groups))
    if n_bootstrap < 1 or len(unique) < MIN_GROUPS_FOR_INTERVAL:
        return None
    position = {g: [] for g in unique}
    for i, g in enumerate(groups):
        position[g].append(i)
    members = [np.array(position[g]) for g in unique]
    rng = np.random.default_rng(seed)

    acc_diff, f1_diff = [], []
    for _ in range(n_bootstrap):
        chosen = rng.integers(0, len(unique), size=len(unique))
        idx = np.concatenate([members[c] for c in chosen])
        truth, a, b = y_true[idx], pred_a[idx], pred_b[idx]
        acc_diff.append(float((b == truth).mean() - (a == truth).mean()))
        present = np.unique(truth)                   # score only classes that occur in this resample
        f1_diff.append(float(f1_score(truth, b, labels=present, average="macro", zero_division=0)
                             - f1_score(truth, a, labels=present, average="macro", zero_division=0)))
    low, high = 2.5, 97.5
    return {"accuracy": {"ci_low": float(np.percentile(acc_diff, low)), "ci_high": float(np.percentile(acc_diff, high))},
            "macro_f1": {"ci_low": float(np.percentile(f1_diff, low)), "ci_high": float(np.percentile(f1_diff, high))}}


def compare_views(table: pd.DataFrame, split_info: dict, split: str = "test", seed: int = 42,
                  n_bootstrap: int = DEFAULT_BOOTSTRAP) -> dict:
    """Train both feature views on the same rows and evaluate them on the same rows."""
    if split not in ("test", "val"):
        raise EvaluationError("Compare on the 'test' or 'val' split (never on the training rows).")
    rows = table[table["split"] == split]
    if rows.empty:
        raise EvaluationError(f"The '{split}' split is empty.")

    predictions, results, models = {}, {}, {}
    for view in VIEWS:
        model, info = train_model(table, split_info, "random_forest", seed, view)   # same rows, same seed
        X, y_true = split_xy(table, split, view)
        predictions[view] = model.predict(X)
        models[view] = info
    class_names = models["hands"]["class_names"]
    if class_names != models["hands_face"]["class_names"]:
        raise EvaluationError("The two models learned different classes; this should not happen.")
    for view in VIEWS:
        results[view] = evaluate_predictions(y_true, predictions[view], class_names)

    groups = list(zip(rows["participant_id"], rows["session_id"], rows["take_id"].astype(int)))
    interval = bootstrap_difference(y_true, predictions["hands"], predictions["hands_face"], groups, n_bootstrap, seed)
    observed = {
        "accuracy": results["hands_face"]["overall"]["accuracy"] - results["hands"]["overall"]["accuracy"],
        "macro_f1": results["hands_face"]["overall"]["macro_f1"] - results["hands"]["overall"]["macro_f1"],
    }
    difference = {k: {"observed": v, **(interval[k] if interval else {"ci_low": None, "ci_high": None})}
                  for k, v in observed.items()}

    n_groups = len(set(groups))
    caveats = []
    if split_info.get("leaky"):
        caveats.append("LEAKY random split: do NOT report this comparison.")
    elif not split_info.get("participant_independent"):
        caveats.append("The split is not participant-independent (the same participant(s) are in training and "
                       "testing): both scores are OPTIMISTIC and the comparison says little about new people.")
    if n_groups < FEW_GROUPS:
        caveats.append(f"Only {n_groups} test take(s): the interval is very wide or missing; do not draw conclusions.")
    caveats.append(f"The test rows come from {rows['participant_id'].nunique()} participant(s) and {n_groups} take(s). "
                   "One split of one dataset: a different split could give a different answer.")
    if face_coverage(table, split) < 0.8:
        caveats.append(f"The face was detected in only {face_coverage(table, split):.0%} of the {split} samples.")
    caveats.append("A positive difference supports 'facial expression helps' only if your FSL source says these "
                   "signs use facial expression; otherwise it may reflect something else in the data, such as a "
                   "participant's habitual expression while signing a particular sign.")

    return {
        "context": {
            "evaluated_at": datetime.now().isoformat(timespec="seconds"), "split_evaluated": split, "seed": seed,
            "n_bootstrap": n_bootstrap if interval else 0, "n_samples": int(len(rows)), "n_takes": n_groups,
            "n_participants": int(rows["participant_id"].nunique()),
            "split_mode_used": split_info["split_mode_used"],
            "participant_independent": bool(split_info.get("participant_independent")),
            "leaky": bool(split_info.get("leaky")),
            "face_coverage_train": face_coverage(table, "train"), "face_coverage_evaluated": face_coverage(table, split),
            "class_names": class_names, "caveats": caveats,
        },
        "views": results, "difference": difference,
    }


def format_comparison(result: dict) -> str:
    """The text printed in the terminal."""
    ctx, views, diff = result["context"], result["views"], result["difference"]
    pct = lambda v: "n/a" if v is None else f"{v:.1%}"
    signed = lambda v: "n/a" if v is None else f"{v:+.1%}"
    lines = [
        f"FEATURE COMPARISON on the '{ctx['split_evaluated']}' split (hands only  vs  hands + face)",
        f"Split mode: {ctx['split_mode_used']} | {ctx['n_samples']} samples from {ctx['n_takes']} take(s), "
        f"{ctx['n_participants']} participant(s) | face detected in {ctx['face_coverage_evaluated']:.0%} of them",
        "Both models: same training rows, same seed, same settings. Only the features differ.", "",
        f"  {'':<16}{'hands':>10}{'hands+face':>13}{'difference':>13}{'95% interval':>26}",
    ]
    for key, label in (("accuracy", "Accuracy"), ("macro_f1", "Macro F1")):
        a, b = views["hands"]["overall"][key], views["hands_face"]["overall"][key]
        d = diff[key]
        interval = "n/a (too few takes)" if d["ci_low"] is None else f"[{signed(d['ci_low'])}, {signed(d['ci_high'])}]"
        lines.append(f"  {label:<16}{pct(a):>10}{pct(b):>13}{signed(d['observed']):>13}{interval:>26}")
    lines += ["", "F1 per class:", f"  {'class':<14}{'hands':>9}{'hands+face':>13}{'difference':>13}{'support':>10}"]
    for name in ctx["class_names"]:
        a, b = views["hands"]["per_class"][name], views["hands_face"]["per_class"][name]
        delta = None if a["f1"] is None or b["f1"] is None else b["f1"] - a["f1"]
        lines.append(f"  {name:<14}{pct(a['f1']):>9}{pct(b['f1']):>13}{signed(delta):>13}{a['support']:>10}")

    d = diff["accuracy"]
    lines += ["", "What this means:"]
    if d["ci_low"] is None:
        lines.append("  Not enough test takes to estimate how much the difference could be due to chance.")
    elif d["ci_low"] > 0:
        lines.append("  Accuracy with the face is higher and the whole interval is above 0: on THIS test set the face helped.")
    elif d["ci_high"] < 0:
        lines.append("  Accuracy with the face is lower and the whole interval is below 0: on THIS test set the face hurt.")
    else:
        lines.append("  The interval includes 0: this data does NOT show that the face helps or hurts.")
    lines += ["", "CAVEATS:"] + [f"  - {c}" for c in ctx["caveats"]]
    if "saved_to" in result:
        lines += ["", f"Saved to: {result['saved_to']}"]
    return "\n".join(lines)


def save_comparison(result: dict, results_dir: Optional[Path] = None) -> Path:
    """Write comparison.json, per_class_f1.csv and comparison.png. Returns the folder."""
    folder = Path(results_dir if results_dir is not None else config.RESULTS_DIR) / "feature_comparison"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "comparison.json", "w", encoding="utf-8") as file:
        json.dump(_clean(result), file, indent=2)

    names = result["context"]["class_names"]
    frame = pd.DataFrame({
        "class": names,
        "f1_hands": [result["views"]["hands"]["per_class"][n]["f1"] for n in names],
        "f1_hands_face": [result["views"]["hands_face"]["per_class"][n]["f1"] for n in names],
        "support": [result["views"]["hands"]["per_class"][n]["support"] for n in names],
    })
    frame.to_csv(folder / "per_class_f1.csv", index=False)

    note = (f"{result['context']['split_evaluated']} split | split mode: {result['context']['split_mode_used']}"
            + ("" if result["context"]["participant_independent"] else " (optimistic: not participant-independent)")
            + f" | {result['context']['n_takes']} take(s), {result['context']['n_participants']} participant(s)")
    figure, axis = plt.subplots(figsize=(max(6, 1.6 * len(names) + 2), 4.5))
    try:
        positions = np.arange(len(names))
        for offset, column, label in ((-0.2, "f1_hands", "hands"), (0.2, "f1_hands_face", "hands + face")):
            heights = [0.0 if v is None or v != v else v for v in frame[column]]
            axis.bar(positions + offset, heights, 0.4, label=label)
        axis.set_xticks(positions, [f"{n}\n(n={s})" for n, s in zip(frame["class"], frame["support"])])
        axis.set_ylim(0, 1.1)
        axis.set_ylabel("F1 score")
        axis.set_title(f"Hands only vs hands + face: F1 per class\n{note}", fontsize=9)
        axis.legend(loc="lower right")
        figure.tight_layout()
        figure.savefig(folder / "comparison.png", dpi=150)
    finally:
        plt.close(figure)
    return folder


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare hands-only and hands+face models.")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP,
                        help="number of resamples for the interval (0 = none; default %(default)s)")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        table, split_info = load_processed_dataset()
        result = compare_views(table, split_info, args.split, args.seed, args.bootstrap)
        result["saved_to"] = str(save_comparison(result))
    except (EvaluationError, ModelError, PreprocessError) as error:
        print(f"[ERROR] {error}")
        return 1
    print(format_comparison(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
