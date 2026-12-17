"""Run from the project root:  python -m tests.test_predict_main"""
from tests.helpers import VIDEO, MISSING_VIDEO  # noqa: F401
import argparse, pathlib, sys, tempfile, time
import numpy as np, joblib, cv2
import src.preprocess as pre, src.train as tr, src.predict as pr, src.main as mn
from src import config
from src.collect_data import CollectionSession
from src.feature_extraction import extract_full_features
from src.hand_detection import DetectedHand
from sklearn.svm import SVC

fails = []
def check(n, c):
    print(f"[{'PASS' if c else 'FAIL'}] {n}")
    if not c: fails.append(n)
def raises(exc, fn):
    try: fn()
    except exc as e: return str(e)
    return None

def proto(ci):
    g = np.random.default_rng(1000 + ci); w = g.normal(0, .05, (21, 3)).astype(np.float32); w[9] = w[0] + np.array([0, -.09, 0], np.float32); return w
cnt = [0]
def hand(ci, noise=.004):
    cnt[0] += 1; g = np.random.default_rng(cnt[0]); return DetectedHand("Right", .9, np.zeros((21, 3), np.float32), proto(ci) + g.normal(0, noise, (21, 3)).astype(np.float32))
def feat(ci): return extract_full_features([hand(ci)])
classes = ["salamat", "kumusta", "oo", "hindi"]
def record(raw, pid, takes=2, n=12):
    s = CollectionSession(pid, "S1", classes, raw)
    for ci, cn in enumerate(classes):
        s.set_class(ci)
        for _ in range(takes):
            s.begin_take()
            for _ in range(n): s.add_sample(feat(ci))
            s.end_take()

with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d); raw = d / "raw"
    for p in ("P01", "P02", "P03", "P04"): record(raw, p)
    table, info = pre.build_processed_dataset(raw_dir=raw); proc = d / "proc"; pre.write_processed_dataset(table, info, proc)
    tt, ti = pre.load_processed_dataset(proc); model, tinfo = tr.train_model(tt, ti); mp = d / "m.pkl"; tr.save_model_bundle(model, tinfo, mp)
    order = sorted(classes)           # model.classes_ is alphabetical

    print("--- SignPredictor ---")
    sp = pr.SignPredictor(mp, 0.7, 1)
    check("loads; class names; supports confidence", sp.class_names == order and sp.supports_confidence)
    check("n_jobs set to 1 for single-sample speed", sp._model.n_jobs == 1)
    results = [sp.predict_features(feat(ci)) for ci in range(4)]
    check("each class recognised with status ok", all(r.label == classes[i] and r.status == "ok" for i, r in enumerate(results)))
    check("confidence in (0,1], probabilities sum to 1 and name every class", all(0 < r.confidence <= 1 and abs(sum(r.probabilities.values()) - 1) < 1e-6 and set(r.probabilities) == set(classes) for r in results))
    mixed = (feat(0) + feat(1)) / 2; mixed[:2] = 1.0        # a pose halfway between two classes
    sp.confidence_threshold = 0.0; m0 = sp.predict_features(mixed); c = m0.confidence
    print(f"   (ambiguous pose: best guess {m0.best_guess}, confidence {c:.2f})")
    check("ambiguous pose has clearly less than full confidence", c < 0.95)
    check("threshold 0 -> accepted", m0.status == "ok" and m0.label == m0.best_guess)
    sp.confidence_threshold = min(1.0, c + 1e-6); mu = sp.predict_features(mixed)
    check("just above confidence -> Uncertain, best guess kept", mu.status == "uncertain" and mu.label == config.UNCERTAIN_LABEL and mu.best_guess == m0.best_guess and mu.confidence == c)
    sp.confidence_threshold = c; check("confidence == threshold is accepted (>=)", sp.predict_features(mixed).status == "ok")
    sp.confidence_threshold = 0.7
    for bad in (-0.1, 1.5, float("nan"), "x", None):
        pass
    check("invalid thresholds refused", all(raises(ValueError, lambda b=b: setattr(sp, "confidence_threshold", b)) is not None for b in (-0.1, 1.5, float("nan"), "x")))
    check("invalid threshold at creation refused", raises(ValueError, lambda: pr.SignPredictor(mp, 2.0)) is not None)
    check("invalid smoothing windows refused", all(raises(ValueError, lambda w=w: pr.SignPredictor(mp, 0.7, w)) is not None for w in (0, -1, 1.5)))

    calls = {"n": 0}; orig = sp._model.predict_proba
    sp._model.predict_proba = lambda X: (calls.__setitem__("n", calls["n"] + 1), orig(X))[1]
    nh = sp.predict_features(extract_full_features([]))
    check("no hand -> 'No hand', no confidence, model not called", nh.label == config.NO_HAND_LABEL and nh.status == "no_hand" and nh.confidence is None and calls["n"] == 0)
    sp._model.predict_proba = orig
    check("wrong-size vector refused", raises(ValueError, lambda: sp.predict_features(np.zeros(10))) is not None)
    nan_v = feat(0); nan_v[5] = np.nan; check("NaN vector refused", raises(ValueError, lambda: sp.predict_features(nan_v)) is not None)

    print("--- smoothing ---")
    s1, s5 = pr.SignPredictor(mp, 0.5, 1), pr.SignPredictor(mp, 0.5, 5)
    seq = [feat(0), feat(0), feat(0), feat(1)]
    for f in seq[:3]: s1.predict_features(f); s5.predict_features(f)
    check("window 1 follows the latest frame; window 5 keeps the majority", s1.predict_features(seq[3]).label == "kumusta" and s5.predict_features(seq[3]).label == "salamat")
    s5.predict_features(extract_full_features([]))
    check("history is cleared when the hand disappears", s5.predict_features(feat(1)).label == "kumusta")
    s5.predict_features(feat(0)); s5.reset(); check("reset() clears history", s5.predict_features(feat(2)).label == "oo")

    print("--- model without probabilities / damaged bundle ---")
    tr.MODEL_BUILDERS["svc_noproba"] = lambda rs: SVC(probability=False, random_state=rs)
    ms, infos = tr.train_model(tt, ti, "svc_noproba"); tr.save_model_bundle(ms, infos, d / "svc.pkl")
    sv = pr.SignPredictor(d / "svc.pkl", 0.9, 5); r = sv.predict_features(feat(2))
    check("no probabilities: label returned, confidence None, threshold not applied", r.label == "oo" and r.confidence is None and r.status == "ok" and not sv.supports_confidence)
    b = joblib.load(mp); b["class_names"] = ["a", "b", "c", "d"]; joblib.dump(b, d / "bad.pkl")
    check("class names not matching the model are refused", raises(tr.ModelError, lambda: pr.SignPredictor(d / "bad.pkl")) is not None)
    check("missing model -> clear error", "Train a model first" in (raises(tr.ModelError, lambda: pr.SignPredictor(d / "none.pkl")) or ""))

    print("--- speed (informational) ---")
    X1 = feat(0)[:128].reshape(1, -1); fast = pr.SignPredictor(mp, 0.7, 1)
    t0 = time.perf_counter(); [fast.predict_features(feat(0)) for _ in range(100)]; ms1 = (time.perf_counter() - t0) * 10
    model.n_jobs = -1; t0 = time.perf_counter(); [model.predict_proba(X1) for _ in range(30)]; msn = (time.perf_counter() - t0) / 30 * 1000
    print(f"   predict_features with n_jobs=1: {ms1:.1f} ms per frame | raw predict_proba with n_jobs=-1: {msn:.1f} ms")

    print("--- helpers: threshold keys + overlay ---")
    check("adjust_threshold rounds and clamps", mn.adjust_threshold(.7, .05) == .75 and mn.adjust_threshold(.98, .05) == 1.0 and mn.adjust_threshold(.02, -.05) == 0.0 and mn.adjust_threshold(.1 + .2, .05) == .35)
    base = np.full((480, 640, 3), 90, np.uint8)
    for r in (results[0], mu, nh, pr.Prediction("a_very_long_class_name_here", "ok", 0.999, "x", 0.7)):
        f = base.copy(); mn.draw_prediction_overlay(f, r, 18.4); check(f"overlay draws for status '{r.status}'", (f != base).any() and (f[:300] == base[:300]).sum() > 0)

    print("--- RecognitionPipeline + run_realtime with a stub detector ---")
    class Stub:
        instances = []
        def __init__(self, **kw): self.n = 0; self.closed = False; self.kw = kw; Stub.instances.append(self)
        def detect(self, frame):
            i = self.n; self.n += 1
            if i < 20: return [hand(0)]
            if i < 30: return []
            return [hand(1)]
        def close(self): self.closed = True
    mn.HandDetector = Stub
    config.MODEL_PATH = mp
    pl = mn.RecognitionPipeline(); res = pl.process(np.zeros((480, 640, 3), np.uint8))
    check("pipeline returns hands, 153 features and a prediction", len(res.hands) == 1 and res.features.shape == (153,) and res.prediction.label == "salamat")
    check("detector told frames are mirrored like training", Stub.instances[-1].kw["input_is_mirrored"] == config.MIRROR_PREVIEW)
    pl.close(); check("pipeline.close closes the detector", Stub.instances[-1].closed)
    import io, contextlib
    def run(**kw):
        a = dict(index=0, source=VIDEO, threshold=None, smoothing=None, no_display=True, max_frames=0); a.update(kw)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf): code = mn.run_realtime(argparse.Namespace(**a))
        return code, buf.getvalue()
    code, out = run(smoothing=1)
    print("   " + out.replace("\n", "\n   ").rstrip())
    check("run_realtime exits 0 on the 60-frame video", code == 0 and "Frames: 60 | frames with a hand: 50" in out)
    import re; got = {m[0]: int(m[1]) for m in re.findall(r"^\s+(\S.*?)\s{2,}(\d+)\s+\(", out, re.M)}
    check("summary lists salamat 20, No hand 10, kumusta 30 (smoothing off)", got == {"salamat": 20, "No hand": 10, "kumusta": 30})
    check("honest note printed: model not validated on new participants (take/participant split)", ("NOT validated" in out) == (not tinfo["participant_independent_split"]))
    code, out = run(smoothing=5, max_frames=25)
    check("max-frames stops early", "Frames: 25" in out and code == 0)
    check("invalid threshold -> exit 1 with message", run(threshold=3.0)[0] == 1)
    config.MODEL_PATH = d / "nope.pkl"; code, out = run(); check("missing model -> exit 1 with a clear message", code == 1 and "Train a model first" in out)
    config.MODEL_PATH = mp; code, out = run(source=MISSING_VIDEO); check("missing video/camera -> exit 1 and detector released", code == 1 and Stub.instances[-1].closed)

    print("--- keys in the window (scripted) ---")
    keymap = {3: ord("+"), 4: ord("="), 5: ord("-"), 8: ord("q")}; st = {"i": 0}
    cv2.imshow = lambda *a, **k: None
    def wk(_): st["i"] += 1; return keymap.get(st["i"], 255)
    cv2.waitKey = wk
    holder = {}
    class Spy(mn.RecognitionPipeline):
        def __init__(self, *a, **k): super().__init__(*a, **k); holder["p"] = self
    mn.RecognitionPipeline = Spy
    code, out = run(no_display=False, threshold=0.7, smoothing=1)
    check("'+', '=' raise by 5 points each, '-' lowers: 0.70 -> 0.75", abs(holder["p"].predictor.confidence_threshold - 0.75) < 1e-9)
    check("'q' quits after 8 frames", "Frames: 8" in out and code == 0)
print(); print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)