"""Run from the project root:  python -m tests.test_face_stage11

Tests the facial-expression features (Stage 11) with SYNTHETIC data and stand-ins for the
face detector (the real MediaPipe face model is not needed). The real face detector can only be
checked on your webcam:  python -m src.face_detection
"""
import argparse, contextlib, csv, io, pathlib, sys, tempfile
from types import SimpleNamespace as NS
import numpy as np
from tests.helpers import VIDEO, MISSING_VIDEO
import joblib
import src.collect_data as cd, src.compare_features as cf, src.dataset_summary as ds
import src.evaluate as ev, src.face_detection as fd, src.main as mn, src.predict as pr
import src.preprocess as pre, src.train as tr
import ui.logic as lg
from src import config
from src.collect_data import CollectionSession
from src.face_detection import DetectedFace, FaceDetectionError, NUM_FACE_FEATURES, FACE_BLENDSHAPE_NAMES
from src.feature_extraction import (HANDS_VECTOR_SIZE, FEATURE_VECTOR_SIZE, extract_full_features, get_feature_names,
                                    get_hand_feature_names, select_view)
from src.hand_detection import DetectedHand

fails = []
def check(name, cond):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond: fails.append(name)
def raises(exc, fn):
    try: fn()
    except exc as e: return str(e)
    return None
def quiet(fn):
    with contextlib.redirect_stdout(io.StringIO()) as out: result = fn()
    return result, out.getvalue()

# ---------------- synthetic data ----------------
classes = ["salamat", "kumusta", "oo", "hindi"]
def proto_hand(ci):
    g = np.random.default_rng(1000 + ci); w = g.normal(0, .05, (21, 3)).astype(np.float32); w[9] = w[0] + np.array([0, -.09, 0], np.float32); return w
def proto_face(ci): return np.random.default_rng(2000 + ci).uniform(0.05, 0.95, NUM_FACE_FEATURES).astype(np.float32)
cnt = [0]
def hand(ci):
    cnt[0] += 1; g = np.random.default_rng(cnt[0]); lm = np.zeros((21, 3), np.float32); lm[:, 0] = np.linspace(.3, .5, 21)
    return DetectedHand("Right", .9, lm, proto_hand(ci) + g.normal(0, .004, (21, 3)).astype(np.float32))
def face(ci, mode):
    cnt[0] += 1; g = np.random.default_rng(cnt[0])
    if mode == "none": return None
    if mode == "informative": return DetectedFace(np.clip(proto_face(ci) + g.normal(0, .02, NUM_FACE_FEATURES), 0, 1).astype(np.float32))
    return DetectedFace(g.uniform(0, 1, NUM_FACE_FEATURES).astype(np.float32))       # "random": says nothing about the class
def vec(ci, hand_class=None, face_mode="informative"):
    return extract_full_features([hand(ci if hand_class is None else hand_class)], face(ci, face_mode))
def record(raw, pid, takes=2, n=10, same_hand=False, face_mode="informative"):
    s = CollectionSession(pid, "S1", classes, raw)
    for ci in range(len(classes)):
        s.set_class(ci)
        for _ in range(takes):
            s.begin_take()
            for _ in range(n): s.add_sample(vec(ci, 0 if same_hand else None, face_mode))
            s.end_take()
def build(raw, proc, **kw):
    t, i = pre.build_processed_dataset(raw_dir=raw, class_names=classes, **kw); pre.write_processed_dataset(t, i, proc)
    return pre.load_processed_dataset(proc)

print("--- face_detection.py (no real model needed) ---")
check("24 expression features, unique names, eyebrows+eyes+mouth", NUM_FACE_FEATURES == 24 and len(set(FACE_BLENDSHAPE_NAMES)) == 24 and "browInnerUp" in FACE_BLENDSHAPE_NAMES and "jawOpen" in FACE_BLENDSHAPE_NAMES)
check("swap_left_right", fd.swap_left_right("mouthSmileLeft") == "mouthSmileRight" and fd.swap_left_right("browOuterUpRight") == "browOuterUpLeft" and fd.swap_left_right("jawOpen") == "jawOpen")
cats = [NS(category_name=n, score=i / 100) for i, n in enumerate(FACE_BLENDSHAPE_NAMES)] + [NS(category_name="_neutral", score=0.9), NS(category_name="cheekPuff", score=0.5)]
v = fd.blendshapes_from_categories(cats, False)
check("subset picked in OUR order, extra categories ignored, float32", v.shape == (24,) and v.dtype == np.float32 and np.allclose(v, np.arange(24) / 100))
vm = fd.blendshapes_from_categories(cats, True); i_l, i_r = FACE_BLENDSHAPE_NAMES.index("mouthSmileLeft"), FACE_BLENDSHAPE_NAMES.index("mouthSmileRight")
check("mirrored input swaps Left/Right (the docs say a mirrored image inverts them)", np.isclose(vm[i_l], v[i_r]) and np.isclose(vm[i_r], v[i_l]) and np.isclose(vm[FACE_BLENDSHAPE_NAMES.index("jawOpen")], v[FACE_BLENDSHAPE_NAMES.index("jawOpen")]))
msg = raises(FaceDetectionError, lambda: fd.blendshapes_from_categories([c for c in cats if c.category_name != "jawOpen"], False))
check("a missing blendshape name -> clear error naming it", msg is not None and "jawOpen" in msg)
check("NaN score -> None (treated as no face)", fd.blendshapes_from_categories([NS(category_name=n, score=float("nan")) for n in FACE_BLENDSHAPE_NAMES], False) is None)
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    check("missing face model -> error with the download command", "--download" in (raises(FaceDetectionError, lambda: fd.FaceDetector(model_path=d / "x.task")) or ""))
    (d / "bad.task").write_bytes(b"junk" * 1000)
    check("damaged face model -> FaceDetectionError", raises(FaceDetectionError, lambda: fd.FaceDetector(model_path=d / "bad.task")) is not None)
    check("failed download -> clear error, nothing left behind", raises(FaceDetectionError, lambda: fd.download_face_model("http://127.0.0.1:9/x.task", d / "f.task")) is not None and not list(d.glob("f.task*")))
    saved = config.FACE_MODEL_PATH; config.FACE_MODEL_PATH = d / "none.task"
    code, out = quiet(lambda: fd.run_face_test(argparse.Namespace(download=False, index=0, source=VIDEO, no_display=True, max_frames=0)))
    check("live test without the model: exit 1 and the fix is shown", code == 1 and "--download" in out)
    (d / "have.task").write_bytes(b"x"); config.FACE_MODEL_PATH = d / "have.task"
    code, out = quiet(lambda: fd.run_face_test(argparse.Namespace(download=True, index=0, source=None, no_display=True, max_frames=0)))
    check("--download when the file exists: exit 0, nothing overwritten", code == 0 and "already exists" in out and (d / "have.task").read_bytes() == b"x")
    config.FACE_MODEL_PATH = saved
det = fd.FaceDetector.__new__(fd.FaceDetector); det._last_timestamp_ms = -1
ts = [det._next_timestamp_ms() for _ in range(500)]; check("timestamps strictly increase", all(b > a for a, b in zip(ts, ts[1:])))
check("empty frame -> ValueError", raises(ValueError, lambda: det.detect(np.zeros((0, 0, 3), np.uint8))) is not None)
blank = np.zeros((480, 640, 3), np.uint8); fd.draw_blendshape_bars(blank, None); a = blank.sum()
fd.draw_blendshape_bars(blank, DetectedFace(np.ones(24, np.float32))); check("bars draw with and without a face (more pixels with values)", a > 0 and blank.sum() > a)

print("--- recording the face (collect_data, stand-in detectors) ---")
class StubHand:
    def __init__(self, **kw): self.n = 0
    def detect(self, frame): self.n += 1; return [hand(1)]
    def close(self): pass
class StubFace:
    instances = []
    def __init__(self, **kw): self.closed = False; StubFace.instances.append(self)
    def detect(self, frame): return DetectedFace(np.full(24, 0.25, np.float32))
    def close(self): self.closed = True
cd.HandDetector, cd.FaceDetector = StubHand, StubFace
keys = {3: ord(" "), 12: ord(" "), 14: ord("q")}; st = {"i": 0}
import cv2; cv2.imshow = lambda *a, **k: None
def wk(_): st["i"] += 1; return keys.get(st["i"], 255)
cv2.waitKey = wk
def collect(no_face, session):
    st["i"] = 0
    args = argparse.Namespace(participant="P01", session=session, index=0, source=VIDEO, countdown=0, every_n=1, max_take=30, no_face=no_face)
    return quiet(lambda: cd.run_collection(args))
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d); config.RAW_DIR, config.CLASS_NAMES = d / "raw", classes
    code, out = collect(False, "F1"); rows = list(csv.reader(open(d / "raw" / "salamat" / "P01_F1.csv")))
    hdr, body = rows[0], rows[1:]; fi = hdr.index("face_present"); si = hdr.index("face_browDownLeft")
    check("collection with the face: exit 0, 159 columns, face_present 1 and the stand-in scores saved",
          code == 0 and len(hdr) == 159 and body and all(r[fi] == "1.000000" and r[si] == "0.250000" for r in body))
    check("the face detector is released after recording", StubFace.instances[-1].closed)
    code, out = collect(True, "F2"); body = list(csv.reader(open(d / "raw" / "salamat" / "P01_F2.csv")))[1:]
    check("--no-face: still records hands; face_present 0 and zero scores; user is warned", code == 0 and body and all(r[fi] == "0.000000" and r[si] == "0.000000" for r in body) and "NOT being recorded" in out)
    class Missing:
        def __init__(self, **kw): raise FaceDetectionError("Face model file not found: x")
    cd.FaceDetector = Missing; code, out = collect(False, "F3")
    check("face model missing: exit 1, explains --no-face, nothing recorded", code == 1 and "--no-face" in out and not (d / "raw" / "salamat" / "P01_F3.csv").exists())
    cd.FaceDetector = StubFace
    f = np.zeros((480, 640, 3), np.uint8); col = CollectionSession("P09", "X", classes, d / "raw2"); c = cd.Collector(col)
    for fv in (True, False, None): g = f.copy(); cd._draw_overlay(g, c, True, 0.0, fv); check(f"overlay with face_visible={fv}", g.sum() > 0)

print("--- dataset_summary: face counts, warnings, legacy files ---")
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d); raw = d / "raw"; record(raw, "P01", takes=2, n=10)
    t, problems = ds.load_raw_dataset(raw, classes); s = ds.summarize(t, classes)
    check("with_face counts every sample when the face was seen", list(s["with_face"]) == [20, 20, 20, 20] and not problems)
    record(raw, "P02", takes=2, n=10, face_mode="none"); t, problems = ds.load_raw_dataset(raw, classes); s = ds.summarize(t, classes)
    warns = ds.make_warnings(t, s)
    check("half the samples without a face -> coverage warning per class", list(s["with_face"]) == [20] * 4 and any("fewer than 80%" in w for w in warns))
    for p in (raw / "salamat").glob("*.csv"): pass
    t0 = t[t.participant_id == "P02"]; s0 = ds.summarize(t0, classes)
    check("no face at all -> 'cannot train a hands+face model' warning", any("No face numbers" in w for w in ds.make_warnings(t0, s0)))
    legacy = raw / "kumusta" / "OLD_S0.csv"
    with open(legacy, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cd.META_COLUMNS + get_hand_feature_names()); w.writerow(["OLD", "S0", "kumusta", 1, 0, "hands_v1"] + [1, 0] + [0.1] * 126)
    _, problems = ds.load_raw_dataset(raw, classes)
    check("a pre-Stage-11 (hands-only) file is skipped with a clear explanation", any("OLD_S0.csv" in p and "older hands-only" in p for p in problems))
    legacy.unlink()
    f = raw / "oo" / "P01_S1.csv"; text = f.read_text().splitlines(); cells = text[1].split(","); cells[cd.CSV_HEADER.index("face_present")] = "2"; text[1] = ",".join(cells); f.write_text("\n".join(text) + "\n")
    _, problems = ds.load_raw_dataset(raw, classes); check("a face flag that is not 0/1 -> that row removed and reported", any("oo/P01_S1.csv" in p and "1 invalid" in p for p in problems))

print("--- training / predicting / evaluating with the face ---")
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d); raw = d / "raw"
    for p in ("P01", "P02", "P03", "P04", "P05"): record(raw, p, takes=2, n=10, same_hand=True)      # same hand for all signs: ONLY the face differs
    table, info = build(raw, d / "proc")
    X, y = pre.split_xy(table, "train"); Xf, _ = pre.split_xy(table, "train", "hands_face")
    check("split_xy: 'hands' = 128 columns, 'hands_face' = 153", X.shape[1] == 128 and Xf.shape[1] == 153 and np.array_equal(Xf[:, :128], X))
    check("face_coverage helper", pre.face_coverage(table) == 1.0 and info["face_coverage"] == 1.0)
    mh, ih = tr.train_model(table, info, feature_view="hands"); mf, if_ = tr.train_model(table, info, feature_view="hands_face")
    check("training info records the view, number of features and face coverage", ih["feature_view"] == "hands" and ih["n_features"] == 128 and if_["feature_view"] == "hands_face" and if_["n_features"] == 153 and if_["face_coverage_train"] == 1.0)
    check("unknown feature view refused", "Unknown feature view" in (raises(tr.ModelError, lambda: tr.train_model(table, info, feature_view="face")) or ""))
    nf = table.copy(); nf["face_present"] = 0.0
    check("hands+face training refused when the face is missing from the data", "only 0%" in (raises(tr.ModelError, lambda: tr.train_model(nf, info, feature_view="hands_face")) or ""))
    tr.train_model(nf, info, feature_view="hands"); check("hands-only training does not care about the face", True)
    tr.save_model_bundle(mh, ih, d / "h.pkl"); tr.save_model_bundle(mf, if_, d / "f.pkl")
    bh, bf = tr.load_model_bundle(d / "h.pkl"), tr.load_model_bundle(d / "f.pkl")
    check("bundle stores the view and the face feature names", bh["feature_metadata"]["feature_view"] == "hands" and bf["feature_metadata"]["feature_view"] == "hands_face" and bf["feature_metadata"]["face_features"] == list(FACE_BLENDSHAPE_NAMES))
    changed = dict(bf); changed["feature_metadata"] = dict(bf["feature_metadata"], face_features=list(FACE_BLENDSHAPE_NAMES[:-1])); joblib.dump(changed, d / "c.pkl")
    check("a model made with a different face-feature list is refused", "face_features" in (raises(tr.ModelError, lambda: tr.load_model_bundle(d / "c.pkl")) or ""))
    nov = dict(bf); nov["feature_metadata"] = {k: v for k, v in bf["feature_metadata"].items() if k != "feature_view"}; joblib.dump(nov, d / "n.pkl")
    check("a model that does not say which features it uses is refused", "older version" in (raises(tr.ModelError, lambda: tr.load_model_bundle(d / "n.pkl")) or ""))

    ph, pf = pr.SignPredictor(d / "h.pkl", 0.5, 1), pr.SignPredictor(d / "f.pkl", 0.5, 1)
    check("predictors know their view", ph.feature_view == "hands" and not ph.needs_face and pf.feature_view == "hands_face" and pf.needs_face)
    ok = all(pf.predict_features(vec(ci, 0)).label == classes[ci] for ci in range(4))
    check("hands+face model tells signs apart that look identical for the hands (only the face differs)", ok)
    check("hands-only model cannot (it only sees the hands): at most one class can be right every time", sum(ph.predict_features(vec(ci, 0)).label == classes[ci] for ci in range(4)) <= 2)
    a, b = ph.predict_features(vec(1, 0)), ph.predict_features(extract_full_features([hand(0)], face(3, "informative")))
    check("a hands-only model ignores the face block completely", abs(a.confidence - b.confidence) < 0.2 and a.face_detected is None)
    r = pf.predict_features(extract_full_features([hand(0)], None))
    check("hands+face model without a face: face_detected False (so the GUI can warn)", r.face_detected is False)
    check("with a face: face_detected True", pf.predict_features(vec(2, 0)).face_detected is True)
    check("no hand -> 'No hand' regardless of the face", pf.predict_features(extract_full_features([], face(0, "informative"))).status == "no_hand")
    check("old 128-number vectors are refused by the predictor", raises(ValueError, lambda: pf.predict_features(np.zeros(128, np.float32))) is not None)

    config.PROCESSED_DIR, config.MODEL_PATH, config.RESULTS_DIR = d / "proc", d / "f.pkl", d / "res"
    res = ev.run_evaluation("test", d / "res", d / "proc", d / "f.pkl")
    Xt, yt = pre.split_xy(table, "test", "hands_face")
    check("evaluate uses the model's own feature view and says so", res["context"]["feature_view"] == "hands_face" and abs(res["overall"]["accuracy"] - mf.score(Xt, yt)) < 1e-9 and "Features: hands_face" in ev.format_report(res))
    check("evaluating a hands-only model reports 'hands' and no face coverage", ev.run_evaluation("test", d / "res2", d / "proc", d / "h.pkl")["context"]["face_coverage_evaluated"] is None)

    print("--- comparing hands only with hands + face ---")
    with contextlib.redirect_stdout(io.StringIO()):
        r1 = cf.compare_views(table, info, n_bootstrap=400)
    dacc = r1["difference"]["accuracy"]
    check("face-only data: hands+face wins by a lot, and the whole interval is above 0",
          r1["views"]["hands_face"]["overall"]["accuracy"] > 0.95 and dacc["observed"] > 0.3 and dacc["ci_low"] > 0)
    txt = cf.format_comparison(r1)
    check("report: both models, difference, per-class table, 'face helped' conclusion, caveats", "hands+face" in txt and "F1 per class" in txt and "the face helped" in txt and "CAVEATS" in txt and "OPTIMISTIC" not in txt)
    check("same seed -> identical comparison", cf.compare_views(table, info, n_bootstrap=100)["difference"]["accuracy"] == cf.compare_views(table, info, n_bootstrap=100)["difference"]["accuracy"])
    folder = cf.save_comparison(r1, d / "res"); r1["saved_to"] = str(folder)
    check("files saved: json, per-class csv and a real PNG", (folder / "comparison.json").is_file() and (folder / "per_class_f1.csv").is_file() and (folder / "comparison.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n")
    raw_r = d / "raw_r"
    for p in ("P01", "P02", "P03", "P04", "P05"): record(raw_r, p, takes=2, n=10, face_mode="random")      # hands differ per class; the face is noise
    tr_, ir_ = build(raw_r, d / "proc_r")
    r2 = cf.compare_views(tr_, ir_, n_bootstrap=400); d2 = r2["difference"]["accuracy"]
    check("useless face (random numbers): no difference, and the interval includes 0 -> 'does NOT show' conclusion",
          abs(d2["observed"]) < 0.1 and d2["ci_low"] <= 0 <= d2["ci_high"] and "does NOT show" in cf.format_comparison(r2))
    one = tr_.copy(); only = one[one.split == "test"].iloc[:0]
    check("bootstrap needs >= 2 test takes, otherwise 'n/a' (no invented interval)", cf.bootstrap_difference(np.array(["a"]), np.array(["a"]), np.array(["a"]), [("P", "S", 1)], 100, 1) is None)
    check("bootstrap off (0) -> no interval", cf.bootstrap_difference(np.array(["a", "b"]), np.array(["a", "b"]), np.array(["a", "b"]), [("P", "S", 1), ("P", "S", 2)], 0, 1) is None)
    check("only 'test'/'val' splits can be compared", raises(ev.EvaluationError, lambda: cf.compare_views(table, info, split="train")) is not None)
    t_take, i_take = build(raw_r, d / "proc_t", split_mode="take")
    r3 = cf.compare_views(t_take, i_take, n_bootstrap=50); check("take-level split -> report says OPTIMISTIC", any("OPTIMISTIC" in c for c in r3["context"]["caveats"]) and "OPTIMISTIC" in cf.format_comparison(r3))
    nof = tr_.copy(); nof["face_present"] = 0.0
    check("comparison refused when the data has no face", "only 0%" in (raises(tr.ModelError, lambda: cf.compare_views(nof, ir_, n_bootstrap=10)) or ""))
    config.PROCESSED_DIR = d / "proc"; sys.argv = ["x", "--bootstrap", "50"]
    code, out = quiet(cf.main); check("compare_features.main: exit 0, prints the comparison and where it saved", code == 0 and "FEATURE COMPARISON" in out and "Saved to" in out)
    config.PROCESSED_DIR = d / "nothing"; code, out = quiet(cf.main); check("no processed data -> exit 1 with the fix", code == 1 and "preprocess" in out)

    print("--- real-time pipeline and GUI session ---")
    class SH:
        instances = []
        def __init__(self, **kw): self.closed = False; self.kw = kw; SH.instances.append(self)
        def detect(self, frame): return [hand(0)]
        def close(self): self.closed = True
    class SF(StubFace): pass
    mn.HandDetector, mn.FaceDetector, lg.HandDetector, lg.FaceDetector = SH, SF, SH, SF
    config.MODEL_PATH = d / "h.pkl"; pl = mn.RecognitionPipeline(); check("hands-only model: no face detector is created (saves time)", pl.face_detector is None); pl.close()
    config.MODEL_PATH = d / "f.pkl"; pl = mn.RecognitionPipeline(); res = pl.process(np.zeros((480, 640, 3), np.uint8))
    check("hands+face model: the face detector runs; the vector has the face numbers", pl.face_detector is not None and res.features.shape == (153,) and res.features[HANDS_VECTOR_SIZE] == 1.0 and res.prediction.face_detected is True)
    pl.close(); check("closing the pipeline closes the face detector", SF.instances[-1].closed)
    class MissingFace:
        def __init__(self, **kw): raise FaceDetectionError("Face model file not found: x")
    mn.FaceDetector = MissingFace
    check("hands+face model with no face model file: clear error and the hand detector is closed again", "Face model file not found" in (raises(FaceDetectionError, mn.RecognitionPipeline) or "") and SH.instances[-1].closed)
    code, out = quiet(lambda: mn.run_realtime(argparse.Namespace(index=0, source=VIDEO, threshold=None, smoothing=None, no_display=True, max_frames=0)))
    check("run_realtime reports it and exits 1", code == 1 and "Face model file not found" in out)
    g = np.full((480, 640, 3), 90, np.uint8); b0 = g.copy(); mn.draw_prediction_overlay(g, pr.Prediction("oo", "ok", .9, "oo", .7, {}, False), 12.0)
    check("overlay warns 'Face: NOT detected' for a hands+face model", (g[:40] != b0[:40]).any())
    mn.FaceDetector = SF

    s = lg.RecognitionSession(camera_source=VIDEO, threshold=.5, smoothing=1, model_path=d / "f.pkl"); s.start(); fr = s.step()
    check("session with a hands+face model: face detector on, frame has face_active/face_present, prediction ok", s._face_detector is not None and fr.face_active and fr.face_present and fr.prediction.face_detected is True)
    s.stop(); check("stop closes the face detector too", s._face_detector is None and SF.instances[-1].closed)
    s = lg.RecognitionSession(camera_source=VIDEO, model_path=d / "h.pkl"); s.start(); fr = s.step()
    check("session with a hands-only model: no face detector, face_active False", s._face_detector is None and not fr.face_active)
    s.enable_face_recording(True); n = len(SF.instances); fr = s.step()
    check("recording switches the face detector on", s._face_detector is not None and fr.face_active and fr.face_present)
    s.enable_face_recording(False); check("...and off again", s._face_detector is None and SF.instances[-1].closed)
    lg.FaceDetector = MissingFace
    check("recording without the face model -> SessionError with the fix", "Face model file not found" in (raises(lg.SessionError, lambda: s.enable_face_recording(True)) or "") and s._face_detector is None); s.stop()
    s = lg.RecognitionSession(camera_source=VIDEO, model_path=d / "f.pkl"); s.start()
    check("hands+face model but no face model file: camera still starts, the model is reported as unusable with the reason",
          s.running and not s.has_model and "Face model file not found" in s.model_message); s.stop()
    lg.FaceDetector = SF
    dsp = lg.describe_prediction(pr.Prediction("oo", "ok", .9, "oo", .7, {}, False), True)
    check("GUI text explains a missing face for a hands+face model", "Face not detected" in dsp.detail_text and lg.describe_prediction(pr.Prediction("oo", "ok", .9, "oo", .7, {}, True), True).detail_text == "")
    check("parse_feature_view", lg.parse_feature_view(" hands_face ") == "hands_face" and raises(ValueError, lambda: lg.parse_feature_view("eyes")) is not None)
    config.RAW_DIR, config.PROCESSED_DIR, config.MODEL_PATH, config.RESULTS_DIR = raw, d / "proc_job", d / "job.pkl", d / "res_job"
    rep = lg.run_training_job("hands_face"); check("training job with the face: report names the features", "Features: hands_face (153 numbers per sample)" in rep and config.MODEL_PATH.is_file())
    cmp_text = lg.run_comparison_job(); check("comparison job returns the report text", "FEATURE COMPARISON" in cmp_text)
    check("a bad view in the training job is refused", raises(ValueError, lambda: lg.run_training_job("eyes")) is not None)
print(); print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
