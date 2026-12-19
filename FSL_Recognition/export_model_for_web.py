"""Turn the trained model (models/fsl_model.pkl) into a small JSON file for the browser.

Run from the project root (the folder that contains src/):
    python export_model_for_web.py
    python export_model_for_web.py --model models/fsl_model.pkl --out public/model.json

Why: the .pkl keeps 32 probabilities for EVERY tree node (about 49 MB), but a prediction only needs the
split rules and the class at each leaf. The JSON keeps only that, so it is a few MB and gives the same answers.

Only load model files you made yourself (.pkl files can run code when they are opened).
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np


def floor_float32(value: float) -> np.float32:
    """The largest float32 that is <= value.

    scikit-learn compares a float32 feature with a float64 threshold (feature <= threshold). For a float32
    feature that is exactly the same as comparing it with this rounded-down float32, so nothing is lost.
    """
    f = np.float32(value)
    if float(f) > value:
        f = np.nextafter(f, np.float32(-np.inf))
    return f


def float32_text(f: np.float32) -> str:
    """The shortest text that gives back the same float32 after JavaScript's Math.fround."""
    short = np.format_float_positional(f, unique=True, trim="-")
    if np.float32(float(short)) == f:
        return short
    return repr(float(f))                          # exact (longer) text for the rare double-rounding case


def export(model_path: Path, out_path: Path) -> None:
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        sys.exit("This does not look like a model made by train.py (no 'model' inside).")
    forest = bundle["model"]
    if type(forest).__name__ != "RandomForestClassifier":
        sys.exit(f"Only RandomForestClassifier can be exported to the browser; this model is {type(forest).__name__}.")
    classes = [str(c) for c in forest.classes_]
    if list(bundle.get("class_names", classes)) != classes:
        sys.exit("The model's class order does not match class_names. Train again with python -m src.train.")

    feat, thr_text, right, roots = [], [], [], []
    mix, mix_index = [], {}
    for estimator in forest.estimators_:
        tree = estimator.tree_
        left_child, right_child = tree.children_left, tree.children_right
        probs = tree.value[:, 0, :]
        probs = probs / probs.sum(axis=1, keepdims=True)         # same as the tree's predict_proba
        base = len(feat)
        roots.append(base)
        for i in range(tree.node_count):
            if left_child[i] == -1:                              # a leaf
                feat.append(-1)
                thr_text.append("0")
                p = probs[i]
                if p.max() >= 1 - 1e-12:                         # pure leaf: just store the class number
                    right.append(int(p.argmax()))
                else:                                            # mixed leaf: store the probabilities once
                    key = tuple(np.round(p, 9))
                    if key not in mix_index:
                        mix_index[key] = len(mix)
                        mix.append([float(x) for x in np.round(p, 9)])
                    right.append(-1 - mix_index[key])
            else:
                if left_child[i] != i + 1:                       # the file format relies on "left child = next node"
                    sys.exit("This tree is not stored depth-first, so it cannot be exported (unexpected).")
                feat.append(int(tree.feature[i]))
                thr_text.append(float32_text(floor_float32(float(tree.threshold[i]))))
                right.append(int(right_child[i]) - i)            # distance to the right child

    meta = {k: v for k, v in bundle.get("feature_metadata", {}).items()}
    info = bundle.get("training_info", {})
    header = {
        "format": 1,
        "classes": classes,
        "n_features": int(forest.n_features_in_),
        "n_trees": len(forest.estimators_),
        "meta": meta,
        "trained_at": info.get("trained_at"),
        "n_training_participants": info.get("n_training_participants"),
    }
    text = ("{" + json.dumps(header, separators=(",", ":"))[1:-1]
            + ',"roots":' + json.dumps(roots, separators=(",", ":"))
            + ',"feat":' + json.dumps(feat, separators=(",", ":"))
            + ',"thr":[' + ",".join(thr_text) + "]"
            + ',"right":' + json.dumps(right, separators=(",", ":"))
            + ',"mix":' + json.dumps(mix, separators=(",", ":")) + "}")

    # ---- check before saving: read the text back and compare it with scikit-learn
    data = json.loads(text)
    check_x = np.random.default_rng(0).uniform(-1.5, 1.5, size=(300, data["n_features"])).astype(np.float32)
    expected = forest.predict_proba(check_x)
    got = np.array([reference_predict(data, x) for x in check_x])
    worst = float(np.abs(expected - got).max())
    if worst > 1e-6:
        sys.exit(f"Export check FAILED (largest difference {worst:.2e}). Nothing was written.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"Wrote {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB; the .pkl is {model_path.stat().st_size / 1e6:.1f} MB)")
    print(f"{data['n_trees']} trees, {len(feat)} nodes, {len(classes)} classes, {len(mix)} mixed leaves.")
    print(f"Check passed: same answers as scikit-learn (largest difference {worst:.1e}).")


def reference_predict(data, x):
    """A slow, plain-Python copy of what the browser does (used only for the check above)."""
    feat, right, mix, n = data["feat"], data["right"], data["mix"], len(data["classes"])
    thr = np.array(data["thr"], dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)
    total = np.zeros(n)
    for root in data["roots"]:
        i = root
        while feat[i] >= 0:
            i = i + 1 if x[feat[i]] <= thr[i] else i + right[i]
        r = right[i]
        if r >= 0:
            total[r] += 1
        else:
            total += np.array(mix[-1 - r])
    return total / len(data["roots"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export the trained model for the browser")
    parser.add_argument("--model", type=Path, default=Path("models/fsl_model.pkl"))
    parser.add_argument("--out", type=Path, default=Path("public/model.json"))
    args = parser.parse_args()
    if not args.model.is_file():
        sys.exit(f"Model file not found: {args.model}. Train first, or pass --model.")
    export(args.model, args.out)
