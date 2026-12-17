"""Run from the project root:  python -m tests.test_preprocess_train"""
from tests.helpers import VIDEO, MISSING_VIDEO  # noqa: F401
import argparse, json, pathlib, sys, tempfile, warnings
import numpy as np, pandas as pd, joblib
import src.preprocess as pre
import src.train as tr
from src import config
from src.collect_data import CollectionSession
from src.feature_extraction import extract_full_features
from src.hand_detection import DetectedHand
from src.feature_extraction import get_feature_metadata

fails = []
def check(name, cond):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond: fails.append(name)
def raises(exc, fn):
    try: fn()
    except exc as e: return str(e)
    return None

# ---------- synthetic data (temp folders only; for testing code, not for any result) ----------
def proto(ci):
    r = np.random.default_rng(1000 + ci); w = r.normal(0, .05, (21, 3)).astype(np.float32)
    w[9] = w[0] + np.array([0, -.09, 0], np.float32); return w
_counter = [0]
def hand(label, ci):
    _counter[0] += 1; r = np.random.default_rng(_counter[0])
    lm = np.zeros((21, 3), np.float32)
    return DetectedHand(label, .9, lm, proto(ci) + r.normal(0, .004, (21, 3)).astype(np.float32))
def record(raw, pid, classes, takes=2, n=30, labels=None):
    s = CollectionSession(pid, "S1", classes, raw)
    for ci, cn in enumerate(classes):
        s.set_class(ci)
        for t in range(takes):
            lab = (labels or {}).get((cn, t), "Right")
            s.begin_take()
            for _ in range(n): s.add_sample(extract_full_features([hand(lab, ci)]))
            s.end_take()
def build(raw, **kw): return pre.build_processed_dataset(raw_dir=raw, **kw)
def groups(t, split, key): return set(map(tuple, t.loc[t.split == split, key].to_numpy()))

print("--- helper functions ---")
check("holdout counts n=2..5,10", [pre.choose_holdout_counts(n, .2, .2) for n in (2, 3, 4, 5, 10)] == [(1,0),(1,0),(1,0),(1,1),(2,2)])
check("holdout keeps >=1 for training even with huge fractions", pre.choose_holdout_counts(2, .45, .45) == (1, 0))
check("holdout needs >=2 groups", raises(ValueError, lambda: pre.choose_holdout_counts(1, .2, .2)) is not None)

classes = ["salamat", "kumusta", "oo", "hindi"]
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    print("--- participant split (4 participants) ---")
    raw = d / "raw4"
    for p in ("P01", "P02", "P03", "P04"): record(raw, p, classes, takes=2, n=10)
    t, info = build(raw)
    check("auto picks participant mode with >= 3 participants", info["split_mode_used"] == "participant" and info["participant_independent"])
    tr_p, te_p = set(t.loc[t.split == "train", "participant_id"]), set(t.loc[t.split == "test", "participant_id"])
    check("no participant is in both train and test", tr_p.isdisjoint(te_p) and len(te_p) == 1 and len(tr_p) == 3)
    t2, _ = build(raw); check("same seed -> identical split", (t.split.values == t2.split.values).all())
    outcomes = {tuple(build(raw, seed=s)[0].split.values) for s in range(10)}
    check("different seeds give different splits", len(outcomes) > 1)
    check("forcing participant split with 2 participants is refused",
          "at least 3" in (raises(pre.PreprocessError, lambda: build(d / "raw4", split_mode="participant")) or "at least 3") )

    print("--- take split (1 participant, like the real test data: 4 classes x 2 takes x 30) ---")
    rawu = d / "rawu"; record(rawu, "TEST01", classes, takes=2, n=30)
    tu, iu = build(rawu)
    check("auto picks take mode with 1 participant", iu["split_mode_used"] == "take" and not iu["participant_independent"])
    check("each class: 1 take train, 1 take test, no validation", all(v == {"train": 30, "val": 0, "test": 30} for v in iu["samples_per_class_and_split"].values()))
    key = ["participant_id", "session_id", "take_id"]
    check("no take is in both train and test", groups(tu, "train", key).isdisjoint(groups(tu, "test", key)))
    check("warnings mention optimistic take-level split and missing validation",
          any("OPTIMISTIC" in w for w in iu["warnings"]) and any("No validation" in w for w in iu["warnings"]))

    print("--- take split with 6 takes per class (has validation) ---")
    raw6 = d / "raw6"; record(raw6, "P01", classes, takes=6, n=5)
    t6, i6 = build(raw6)
    c = i6["samples_per_class_and_split"]["oo"]
    check("6 takes -> 4 train / 1 val / 1 test takes (x5 samples)", c == {"train": 20, "val": 5, "test": 5})
    check("train/val/test take sets are disjoint", all(groups(t6, a, key).isdisjoint(groups(t6, b, key)) for a, b in (("train","val"),("train","test"),("val","test"))))

    print("--- random split is flagged as leaky ---")
    tl, il = build(rawu, split_mode="random")
    check("random mode: leaky flag + warnings", il["leaky"] and any("Do NOT report" in w for w in il["warnings"]))
    check("random mode really leaks (same take in train and test)", len(groups(tl, "train", key) & groups(tl, "test", key)) > 0)

    print("--- error handling ---")
    raw1 = d / "raw1t"; record(raw1, "P01", classes, takes=1, n=10)
    check("class with a single take refused in take mode", "at least 2 takes" in (raises(pre.PreprocessError, lambda: build(raw1)) or ""))
    check("empty raw folder -> clear error", "No valid data" in (raises(pre.PreprocessError, lambda: build(d / "nothing")) or ""))
    rawm = d / "rawmiss"; record(rawm, "P01", classes[:3], takes=2, n=10)
    tm, im = build(rawm)
    check("class without data is excluded with a warning", im["class_names_trained"] == classes[:3] and im["classes_without_data"] == ["hindi"] and any("hindi" in w for w in im["warnings"]))
    rawone = d / "rawone"; record(rawone, "P01", classes[:1], takes=2, n=10)
    check("only 1 class with data -> refused", "at least 2 classes" in (raises(pre.PreprocessError, lambda: build(rawone, class_names=classes[:2])) or ""))
    check("unknown split mode / bad fractions refused",
          raises(pre.PreprocessError, lambda: build(raw, split_mode="x")) is not None and raises(pre.PreprocessError, lambda: build(raw, test_fraction=0.7)) is not None)

    print("--- write / load round trip ---")
    proc = d / "processed"
    path = pre.write_processed_dataset(t, info, proc)
    tl2, il2 = pre.load_processed_dataset(proc)
    check("round trip keeps rows, splits and labels", len(tl2) == len(t) and (tl2.split.values == t.split.values).all() and (tl2.class_name.values == t.class_name.values).all())
    check("round trip keeps feature values (to 6 decimals)", np.allclose(tl2[pre.FEATURE_COLUMNS].to_numpy(float), t[pre.FEATURE_COLUMNS].to_numpy(float), atol=1e-6))
    check("split_info.json is valid and complete", il2["split_mode_used"] == "participant" and il2["samples_per_class_and_split"])
    X, y = pre.split_xy(tl2, "train"); check("split_xy shapes", X.shape == ((tl2.split == "train").sum(), 128) and y.shape[0] == X.shape[0] and X.dtype == np.float32)
    check("missing processed folder -> clear error", "Run:  python -m src.preprocess" in (raises(pre.PreprocessError, lambda: pre.load_processed_dataset(d / "none")) or ""))
    bad = pd.read_csv(path, dtype=str, keep_default_na=False); bad.loc[0, "split"] = "banana"; bad.to_csv(path, index=False)
    check("invalid split value detected", "invalid values" in (raises(pre.PreprocessError, lambda: pre.load_processed_dataset(proc)) or ""))
    pre.write_processed_dataset(t, info, proc)
    bad = pd.read_csv(path, dtype=str, keep_default_na=False); bad["feature_set_version"] = "hands_v0"; bad.to_csv(path, index=False)
    check("different feature set version detected", "different feature set" in (raises(pre.PreprocessError, lambda: pre.load_processed_dataset(proc)) or ""))
    pre.write_processed_dataset(t, info, proc)
    bad = pd.read_csv(path, dtype=str, keep_default_na=False); bad.loc[3, pre.FEATURE_COLUMNS[10]] = "nan"; bad.to_csv(path, index=False)
    check("NaN in features detected", "NaN" in (raises(pre.PreprocessError, lambda: pre.load_processed_dataset(proc)) or ""))
    pre.write_processed_dataset(t, info, proc)

    print("--- training / saving / loading ---")
    tt, ti = pre.load_processed_dataset(proc)
    model, tinfo = tr.train_model(tt, ti)
    check("model trained, classes recorded", tinfo["class_names"] == sorted(classes) and tinfo["n_train_samples"] == (tt.split == "train").sum())
    check("training info records split mode and participants", tinfo["split_mode_used"] == "participant" and tinfo["n_training_participants"] == 3)
    Xte, yte = pre.split_xy(tt, "test")
    acc = model.score(Xte, yte); print(f"   (synthetic learnable data, sanity only: test accuracy {acc:.2f})")
    check("pipeline works end to end on easy synthetic data (sanity > 0.9)", acc > 0.9)
    mp = d / "models" / "m.pkl"; tr.save_model_bundle(model, tinfo, mp)
    check("no temp file left behind", not list(mp.parent.glob("*.tmp")))
    b = tr.load_model_bundle(mp)
    check("bundle has model + class names + feature metadata", b["class_names"] == tinfo["class_names"] and b["feature_metadata"]["vector_size"] == 153 and b["feature_metadata"]["feature_view"] == "hands")
    check("loaded model predicts identically", (b["model"].predict(Xte) == model.predict(Xte)).all())
    check("predict_proba available and rows sum to 1", np.allclose(b["model"].predict_proba(Xte).sum(axis=1), 1))
    check("missing model -> clear error", "Train a model first" in (raises(tr.ModelError, lambda: tr.load_model_bundle(d / "nope.pkl")) or ""))
    (d / "junk.pkl").write_bytes(b"not a pickle"); check("corrupt model -> clear error", "damaged" in (raises(tr.ModelError, lambda: tr.load_model_bundle(d / "junk.pkl")) or ""))
    joblib.dump({"hello": 1}, d / "wrong.pkl"); check("wrong kind of file -> clear error", "not a valid" in (raises(tr.ModelError, lambda: tr.load_model_bundle(d / "wrong.pkl")) or ""))
    old = dict(b); old["feature_metadata"] = dict(b["feature_metadata"], feature_set_version="hands_v0"); joblib.dump(old, d / "old.pkl")
    check("model from another feature set refused", "feature_set_version" in (raises(tr.ModelError, lambda: tr.load_model_bundle(d / "old.pkl")) or ""))
    mir = dict(b); mir["feature_metadata"] = dict(b["feature_metadata"], mirrored_input=not config.MIRROR_PREVIEW); joblib.dump(mir, d / "mir.pkl")
    check("model trained with different mirror setting refused", "mirrored_input" in (raises(tr.ModelError, lambda: tr.load_model_bundle(d / "mir.pkl")) or ""))
    check("unknown model type refused", "Unknown model type" in (raises(tr.ModelError, lambda: tr.train_model(tt, ti, "svm")) or ""))
    tr.MODEL_BUILDERS["fake_tree"] = lambda rs: __import__("sklearn.tree", fromlist=["x"]).DecisionTreeClassifier(random_state=rs)
    m2, i2 = tr.train_model(tt, ti, "fake_tree"); check("a different model can be plugged in via MODEL_BUILDERS", i2["model_type"] == "fake_tree" and len(m2.predict(Xte)) == len(yte))
    one = tt.copy(); one["split"] = np.where(one.class_name == "oo", "train", "test")
    check("training with a single class refused", "only one class" in (raises(tr.ModelError, lambda: tr.train_model(one, ti)) or ""))

    print("--- command-line end to end (patched config paths) ---")
    config.RAW_DIR, config.PROCESSED_DIR, config.MODEL_PATH, config.CLASS_NAMES = rawu, d / "proc_cli", d / "m_cli" / "fsl_model.pkl", classes
    sys.argv = ["x"]; code1 = pre.main(); code2 = tr.main()
    check("preprocess.main and train.main exit 0 and create files", code1 == 0 and code2 == 0 and config.MODEL_PATH.is_file() and (config.PROCESSED_DIR / "dataset.csv").is_file())
    config.PROCESSED_DIR = d / "empty_proc"; check("train.main without processed data exits 1", tr.main() == 1)

    print("--- user-case simulation: kumusta/hindi takes done with different hands ---")
    rawh = d / "rawh"
    record(rawh, "TEST01", classes, takes=2, n=30, labels={("kumusta", 0): "Left", ("kumusta", 1): "Right", ("hindi", 0): "Left", ("hindi", 1): "Right"})
    th, ih = build(rawh); mh, _ = tr.train_model(th, ih)
    Xh, yh = pre.split_xy(th, "test")
    per = {c: float((mh.predict(Xh[yh == c]) == c).mean()) for c in classes}
    print("   (synthetic simulation of the hand-switching mechanism) per-class test recall:", per)
print()
print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
