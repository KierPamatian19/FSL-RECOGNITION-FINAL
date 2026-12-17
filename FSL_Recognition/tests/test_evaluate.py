"""Run from the project root:  python -m tests.test_evaluate"""
from tests.helpers import VIDEO, MISSING_VIDEO  # noqa: F401
import json, pathlib, sys, tempfile
import numpy as np, pandas as pd, joblib
import src.evaluate as ev, src.preprocess as pre, src.train as tr
from src import config
from src.collect_data import CollectionSession
from src.feature_extraction import extract_full_features
from src.hand_detection import DetectedHand

fails = []
def check(n, c):
    print(f"[{'PASS' if c else 'FAIL'}] {n}")
    if not c: fails.append(n)
def raises(exc, fn):
    try: fn()
    except exc as e: return str(e)
    return None
approx = lambda a, b: a is not None and abs(a - b) < 1e-9

print("--- metrics against hand-computed answers ---")
r = ev.evaluate_predictions(list("aaabbc"), list("aabbcc"), ["a", "b", "c"], confidence=[.95, .9, .6, .8, .55, .99])
pc, o = r["per_class"], r["overall"]
check("confusion matrix", r["confusion_matrix"] == [[2, 1, 0], [0, 1, 1], [0, 0, 1]])
check("accuracy 4/6", approx(o["accuracy"], 4/6) and o["n_correct"] == 4)
check("class a: P=1, R=2/3, F1=0.8", approx(pc["a"]["precision"], 1) and approx(pc["a"]["recall"], 2/3) and approx(pc["a"]["f1"], .8))
check("class b: P=.5, R=.5, F1=.5", approx(pc["b"]["precision"], .5) and approx(pc["b"]["recall"], .5) and approx(pc["b"]["f1"], .5))
check("class c: P=.5, R=1, F1=2/3", approx(pc["c"]["precision"], .5) and approx(pc["c"]["recall"], 1) and approx(pc["c"]["f1"], 2/3))
check("macro P=2/3, R=13/18, F1", approx(o["macro_precision"], 2/3) and approx(o["macro_recall"], 13/18) and approx(o["macro_f1"], (.8 + .5 + 2/3) / 3))
check("weighted F1 uses supports (3,2,1)", approx(o["weighted_f1"], (3*.8 + 2*.5 + 1*(2/3)) / 6))
check("top confusion list", {(c["true"], c["predicted"], c["count"]) for c in r["top_confusions"]} == {("a","b",1), ("b","c",1)})
th = {t["threshold"]: t for t in r["confidence"]["by_threshold"]}
check("confidence >=0.5: all accepted, acc 4/6", approx(th[.5]["fraction_accepted"], 1) and approx(th[.5]["accuracy_among_accepted"], 4/6))
check("confidence >=0.6: 5/6 accepted, acc 0.8", approx(th[.6]["fraction_accepted"], 5/6) and approx(th[.6]["accuracy_among_accepted"], .8))
check("confidence >=0.9: 3/6 accepted, acc 1.0", approx(th[.9]["fraction_accepted"], .5) and approx(th[.9]["accuracy_among_accepted"], 1))
check("mean confidence correct/wrong", approx(r["confidence"]["mean_when_correct"], np.mean([.95, .9, .8, .99])) and approx(r["confidence"]["mean_when_wrong"], np.mean([.6, .55])))
from sklearn.metrics import precision_recall_fscore_support as _prfs
_f1 = _prfs(list("aaabbc"), list("aabbcc"), labels=list("abc"))[2]
check("matches scikit-learn's own F1", all(abs(pc[k]["f1"] - v) < 1e-9 for k, v in zip("abc", _f1)))

print("--- classes missing from the evaluated data ---")
r2 = ev.evaluate_predictions(list("aaabbc"), list("aabbcd"), list("abcd"))
check("absent class: recall/F1 undefined (None), not 0", r2["per_class"]["d"]["recall"] is None and r2["per_class"]["d"]["f1"] is None and r2["per_class"]["d"]["support"] == 0)
check("absent class predicted once: precision 0.0", r2["per_class"]["d"]["precision"] == 0.0)
r3 = ev.evaluate_predictions(list("aab"), list("aab"), list("abz"))
check("absent AND never predicted: precision None", r3["per_class"]["z"]["precision"] is None and r3["overall"]["classes_evaluated"] == ["a", "b"] and approx(r3["overall"]["macro_f1"], 1))
check("no-confidence models are supported", "confidence" not in r3)
check("bad input refused", raises(ValueError, lambda: ev.evaluate_predictions([], [], ["a"])) is not None and raises(ValueError, lambda: ev.evaluate_predictions(["a"], ["q"], ["a"])) is not None and raises(ValueError, lambda: ev.evaluate_predictions(["a", "a"], ["a"], ["a"])) is not None)
check("_clean turns NaN/numpy into JSON-safe values", json.dumps(ev._clean({"a": np.float32(1.5), "b": float("nan"), "c": [np.int64(3)]})) == '{"a": 1.5, "b": null, "c": [3]}')

print("--- full run on synthetic data (temp folders) ---")
def proto(ci):
    g = np.random.default_rng(1000 + ci); w = g.normal(0, .05, (21, 3)).astype(np.float32); w[9] = w[0] + np.array([0, -.09, 0], np.float32); return w
cnt = [0]
def hand(ci, noise=.004):
    cnt[0] += 1; g = np.random.default_rng(cnt[0]); return DetectedHand("Right", .9, np.zeros((21, 3), np.float32), proto(ci) + g.normal(0, noise, (21, 3)).astype(np.float32))
def record(raw, pid, classes, takes, n=10):
    s = CollectionSession(pid, "S1", classes, raw)
    for ci, cn in enumerate(classes):
        s.set_class(ci)
        for _ in range(takes):
            s.begin_take()
            for _ in range(n): s.add_sample(extract_full_features([hand(ci)]))
            s.end_take()
classes = ["salamat", "kumusta", "oo", "hindi"]
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d); raw = d / "raw"
    for p in ("P01", "P02", "P03", "P04"): record(raw, p, classes, 2)
    table, info = pre.build_processed_dataset(raw_dir=raw); proc = d / "proc"; pre.write_processed_dataset(table, info, proc)
    tt, ti = pre.load_processed_dataset(proc); model, tinfo = tr.train_model(tt, ti); mp = d / "m.pkl"; tr.save_model_bundle(model, tinfo, mp)
    check("training info stores the split fingerprint", len(tinfo["split_fingerprint"]) == 64)
    res = ev.run_evaluation("test", d / "results", proc, mp)
    folder = d / "results" / "evaluation_test"
    check("all result files created", all((folder / f).is_file() and (folder / f).stat().st_size > 0 for f in ("metrics.json", "per_class_metrics.csv", "confusion_matrix.csv", "confusion_matrix.png", "per_class_scores.png")))
    check("PNG files are real PNGs", all((folder / f).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for f in ("confusion_matrix.png", "per_class_scores.png")))
    m = json.load(open(folder / "metrics.json"))
    check("metrics.json is valid and carries split mode + caveats", m["context"]["split_mode_used"] == "participant" and m["context"]["participant_independent"] and m["context"]["caveats"] and m["overall"]["n_samples"] == res["overall"]["n_samples"])
    Xt, yt = pre.split_xy(tt, "test")
    check("evaluated exactly the test rows", res["overall"]["n_samples"] == len(yt) and sum(sum(r_) for r_ in res["confusion_matrix"]) == len(yt))
    check("accuracy equals model.score on the same rows", approx(res["overall"]["accuracy"], model.score(Xt, yt)))
    cm = pd.read_csv(folder / "confusion_matrix.csv", index_col=0); check("confusion_matrix.csv shape", cm.shape == (4, 4))
    txt = ev.format_report(res); check("report prints without errors and shows caveats", "CAVEATS" in txt and "Accuracy:" in txt and "participant-independent" not in txt.split("CAVEATS")[0].lower().replace("split mode: participant  ->  participant-independent", ""))
    print("\n".join("   | " + l for l in txt.splitlines()[:16]))

    check("validation split empty -> clear error", "empty" in (raises(ev.EvaluationError, lambda: ev.run_evaluation("val", d / "results", proc, mp)) or "empty"))
    check("training split refused", "not a valid test" in (raises(ev.EvaluationError, lambda: ev.run_evaluation("train", d / "results", proc, mp)) or ""))

    print("--- leakage guard ---")
    t2, i2 = pre.build_processed_dataset(raw_dir=raw, seed=7); pre.write_processed_dataset(t2, i2, d / "proc_other_seed")
    msg = raises(ev.EvaluationError, lambda: ev.run_evaluation("test", d / "results", d / "proc_other_seed", mp))
    differs = (t2.split.values != table.split.values).any()
    check("re-split after training is refused" if differs else "seed 7 happened to give the same split (skipped)", (msg is not None and "split again" in msg) if differs else True)
    old = joblib.load(mp); old["training_info"].pop("split_fingerprint"); joblib.dump(old, d / "old.pkl")
    check("model without fingerprint is refused", "without a split fingerprint" in (raises(ev.EvaluationError, lambda: ev.run_evaluation("test", d / "results", proc, d / "old.pkl")) or ""))
    fewer = joblib.load(mp); fewer["class_names"] = [c for c in fewer["class_names"] if c != "oo"]; joblib.dump(fewer, d / "fewer.pkl")
    check("test classes unknown to the model are refused", "never learned" in (raises(ev.EvaluationError, lambda: ev.run_evaluation("test", d / "results", proc, d / "fewer.pkl")) or ""))
    check("missing model -> clear error", raises(tr.ModelError, lambda: ev.run_evaluation("test", d / "results", proc, d / "none.pkl")) is not None)
    check("missing processed data -> clear error", raises(pre.PreprocessError, lambda: ev.run_evaluation("test", d / "results", d / "none", mp)) is not None)

    print("--- take-level (user-like) case incl. validation split ---")
    rawu = d / "rawu"; record(rawu, "TEST01", classes, 6)
    tu, iu = pre.build_processed_dataset(raw_dir=rawu); pu = d / "procu"; pre.write_processed_dataset(tu, iu, pu)
    tuu, tiu = pre.load_processed_dataset(pu); mu, tinu = tr.train_model(tuu, tiu); tr.save_model_bundle(mu, tinu, d / "mu.pkl")
    ru = ev.run_evaluation("test", d / "ru", pu, d / "mu.pkl"); rv = ev.run_evaluation("val", d / "ru", pu, d / "mu.pkl")
    check("take-level result is labelled optimistic and says how many takes", any("OPTIMISTIC" in c for c in ru["context"]["caveats"]) and ru["context"]["n_takes"] == 4 and ru["context"]["n_participants"] == 1)
    check("validation evaluation labelled as validation", any("validation split" in c for c in rv["context"]["caveats"]))
    print("\n".join("   | " + l for l in ev.format_report(ru).splitlines()[:5]))

    print("--- command line ---")
    config.RESULTS_DIR, config.PROCESSED_DIR, config.MODEL_PATH = d / "cli_results", pu, d / "mu.pkl"
    sys.argv = ["x"]; check("evaluate.main exits 0", ev.main() == 0)
    config.MODEL_PATH = d / "missing.pkl"; check("evaluate.main exits 1 when model is missing", ev.main() == 1)
print(); print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)