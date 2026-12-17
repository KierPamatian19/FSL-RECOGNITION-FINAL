"""Run from the project root:  python -m tests.test_ui_logic"""
from tests.helpers import VIDEO, MISSING_VIDEO  # noqa: F401
import csv, pathlib, sys, tempfile, threading, time
import numpy as np, cv2
import src.preprocess as pre, src.train as tr, src.collect_data as cd
import ui.logic as lg
from src import config
from src.collect_data import CollectionSession
from src.feature_extraction import extract_full_features
from src.hand_detection import DetectedHand, HandDetectionError
from src.predict import Prediction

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
def hand(ci):
    cnt[0] += 1; g = np.random.default_rng(cnt[0]); lm = np.zeros((21, 3), np.float32); lm[:, 0] = np.linspace(.3, .5, 21); lm[:, 1] = np.linspace(.3, .6, 21)
    return DetectedHand("Right", .9, lm, proto(ci) + g.normal(0, .004, (21, 3)).astype(np.float32))
classes = ["salamat", "kumusta", "oo", "hindi"]
def record(raw, pid, takes=2, n=12):
    s = CollectionSession(pid, "S1", classes, raw)
    for ci, cn in enumerate(classes):
        s.set_class(ci)
        for _ in range(takes):
            s.begin_take()
            for _ in range(n): s.add_sample(extract_full_features([hand(ci)]))
            s.end_take()

print("--- frame_to_image / parse_settings / describe_prediction ---")
im = lg.frame_to_image(np.zeros((960, 1280, 3), np.uint8), 640, 480); check("large frame shrinks to fit, keeps aspect", im.size == (640, 480))
im = lg.frame_to_image(np.zeros((300, 600, 3), np.uint8), 640, 480); check("small frame is not enlarged", im.size == (600, 300))
red = np.zeros((10, 10, 3), np.uint8); red[:, :, 2] = 255; check("BGR converted to RGB (red stays red)", lg.frame_to_image(red, 10, 10).getpixel((0, 0)) == (255, 0, 0))
check("bad frame refused", raises(ValueError, lambda: lg.frame_to_image(np.zeros((0, 0, 3)), 10, 10)) is not None and raises(ValueError, lambda: lg.frame_to_image("x", 10, 10)) is not None)
check("parse_settings valid (floats, strings)", lg.parse_settings(70.0, "5", "0") == (0.7, 5, 0) and lg.parse_settings("85", " 3 ", "2") == (0.85, 3, 2) and lg.parse_settings(0, 1, 9) == (0.0, 1, 9) and lg.parse_settings(100, 30, 0)[0] == 1.0)
for args in [("abc", 5, 0), (101, 5, 0), (-1, 5, 0), (float("nan"), 5, 0), (70, "x", 0), (70, 0, 0), (70, 31, 0), (70, "2.5", 0), (70, 5, "x"), (70, 5, -1), (70, 5, 10), (None, 5, 0)]:
    check(f"parse_settings rejects {args}", raises(ValueError, lambda a=args: lg.parse_settings(*a)) is not None)
P = lambda label, status, conf, best=None, thr=.7: Prediction(label, status, conf, best, thr)
d = lg.describe_prediction(P("salamat", "ok", .954, "salamat"), True)
check("ok -> big name uppercase, percent with 1 decimal, green key", d.sign_text == "SALAMAT" and d.confidence_text == "Confidence: 95.4%" and d.color_key == "ok" and abs(d.confidence_percent - 95.4) < 1e-9 and d.status_text == "Hand detected")
d = lg.describe_prediction(P("Uncertain", "uncertain", .55, "oo"), True); check("uncertain -> best guess explained", d.sign_text == "UNCERTAIN" and "oo" in d.detail_text and "70%" in d.detail_text and d.color_key == "uncertain")
d = lg.describe_prediction(P("No hand", "no_hand", None), False); check("no hand", d.sign_text == "NO HAND" and d.status_text == "No hand detected" and d.confidence_text == "Confidence: -" and d.confidence_percent == 0)
d = lg.describe_prediction(Prediction("No model", lg.STATUS_NO_MODEL, None, None, .7), True); check("no model explains what to do", d.sign_text == "NO MODEL" and "Train Model" in d.detail_text and d.color_key == "no_model")
d = lg.describe_prediction(P("oo", "ok", None, "oo"), True); check("model without probabilities: confidence shown as '-'", d.confidence_text == "Confidence: -" and d.sign_text == "OO")

print("--- PredictionHistory ---")
ok = lambda name, c=.9: P(name, "ok", c, name); nh = P("No hand", "no_hand", None); un = P("Uncertain", "uncertain", .5, "oo")
h = lg.PredictionHistory(stable_frames=3)
r = [h.update(ok("oo")) for _ in range(5)]
check("logged exactly once, after 3 stable frames", [x is not None for x in r] == [False, False, True, False, False] and h.total == 1 and h.entries[0].sign == "oo")
check("entry has time + mean confidence", abs(h.entries[0].confidence - .9) < 1e-9 and len(h.entries[0].time) == 8)
for _ in range(2): h.update(ok("hindi"))
h.update(ok("oo")); h.update(ok("oo")); check("a 2-frame flicker of another sign is not logged", h.total == 1)
for _ in range(3): h.update(ok("hindi"))
check("different stable sign is logged", h.total == 2 and h.entries[-1].sign == "hindi")
h.update(un)
for _ in range(4): h.update(ok("hindi"))
check("'Uncertain' in between does not log the same sign twice", h.total == 2)
h.update(nh)
for _ in range(3): h.update(ok("hindi"))
check("after the hand leaves, the same sign can be logged again", h.total == 3 and h.counts["hindi"] == 2 and h.counts["oo"] == 1)
check("no-model/no-confidence predictions are ignored", h.update(Prediction("x", "no_model", None, None, .7)) is None and h.update(P("oo", "ok", None, "oo")) is None)
with tempfile.TemporaryDirectory() as d:
    path = pathlib.Path(d) / "h.csv"; n = h.export_csv(path)
    rows = list(csv.reader(open(path))); check("export_csv writes header + one row per entry", n == 3 and rows[0] == ["time", "sign", "confidence"] and len(rows) == 4 and rows[1][1] == "oo" and rows[1][2] == "0.9000")
    check("export to a bad path -> HistoryError", raises(lg.HistoryError, lambda: h.export_csv(pathlib.Path(d))) is not None)
h2 = lg.PredictionHistory(stable_frames=1, max_entries=3)
for name in ["a", "b", "c", "d", "e"]: h2.update(ok(name)); h2.update(nh)
check("max_entries keeps the newest, total keeps counting", [e.sign for e in h2.entries] == ["c", "d", "e"] and h2.total == 5)
h2.clear(); check("clear() empties everything", h2.total == 0 and not h2.entries and not h2.counts)
check("empty export -> HistoryError", raises(lg.HistoryError, lambda: h2.export_csv("x.csv")) is not None)
check("invalid history settings refused", raises(ValueError, lambda: lg.PredictionHistory(stable_frames=0)) is not None)

print("--- BackgroundTask ---")
t = lg.BackgroundTask("t", lambda: "done!"); t.start(); time.sleep(.2); r = t.poll()
check("success result", r.success and r.message == "done!" and not t.running)
gate = threading.Event(); t = lg.BackgroundTask("slow", lambda: (gate.wait(5), "late")[1]); t.start()
check("poll() is None and running is True while working", t.poll() is None and t.running); gate.set(); time.sleep(.2)
check("result available after finishing", t.poll().message == "late")
def known(): raise pre.PreprocessError("No valid data found")
t = lg.BackgroundTask("k", known); t.start(); time.sleep(.2); r = t.poll(); check("known error: friendly message only", not r.success and r.message == "No valid data found" and r.details == "")
def odd(): raise KeyError("boom")
t = lg.BackgroundTask("u", odd); t.start(); time.sleep(.2); r = t.poll(); check("unexpected error: type name + traceback kept", not r.success and r.message.startswith("KeyError") and "Traceback" in r.details)

print("--- training / evaluation jobs and data-collection helper (temp folders) ---")
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    config.RAW_DIR, config.PROCESSED_DIR, config.MODEL_PATH, config.RESULTS_DIR, config.CLASS_NAMES = d / "raw", d / "proc", d / "m" / "fsl_model.pkl", d / "res", classes
    t = lg.BackgroundTask("Training", lg.run_training_job); t.start(); time.sleep(.5); r = t.poll()
    check("training with no data fails with a clear message (no crash)", r is not None and not r.success and "No valid data" in r.message)
    for p in ("P01", "P02", "P03", "P04"): record(config.RAW_DIR, p)
    report = lg.run_training_job()
    check("training job saves the model and reports split, counts, accuracy note", config.MODEL_PATH.is_file() and "Split mode: participant" in report and "Classes learned: hindi, kumusta, oo, salamat" in report and "NOT a performance measure" in report and "Saved model" in report)
    ev = lg.run_evaluation_job(); check("evaluation job returns the full report and saves files", "EVALUATION of the 'test' split" in ev and (config.RESULTS_DIR / "evaluation_test" / "confusion_matrix.png").is_file())
    c = lg.start_data_collection("  P77 "); check("start_data_collection strips spaces and builds a Collector", isinstance(c, cd.Collector) and c.session.participant_id == "P77")
    check("invalid participant ID -> CollectionError", raises(cd.CollectionError, lambda: lg.start_data_collection("bad id!")) is not None)

    print("--- RecognitionSession (stub detector, video file as camera) ---")
    class Stub:
        mode = "hands"; instances = []
        def __init__(self, **kw): self.n = 0; self.closed = False; self.kw = kw; Stub.instances.append(self)
        def detect(self, frame):
            self.n += 1
            if Stub.mode == "boom": raise RuntimeError("detector exploded")
            return [] if (Stub.mode == "none" or 10 <= self.n < 15) else [hand(0)]
        def close(self): self.closed = True
    lg.HandDetector = Stub
    s = lg.RecognitionSession(camera_source=VIDEO, threshold=.7, smoothing=1)
    check("before start: not running, class list from config", not s.running and s.class_names == classes)
    check("step before start -> SessionError", raises(lg.SessionError, s.step) is not None)
    s.start(); check("running, model loaded, classes from the model", s.running and s.has_model and s.model_message is None and s.class_names == sorted(classes))
    check("detector told frames are mirrored like in training", Stub.instances[-1].kw["input_is_mirrored"] == config.MIRROR_PREVIEW)
    f = s.step(); check("step -> GuiFrame with image, hands, 153 features, prediction", f.image.shape == (480, 640, 3) and len(f.hands) == 1 and f.features.shape == (153,) and f.prediction.label == "salamat" and f.hand_present and f.fps > 0)
    check("skeleton was drawn on the returned image", (f.image != cv2.VideoCapture(VIDEO).read()[1][:, ::-1]).any())
    labels = [s.step().prediction.label for _ in range(12)]; check("a gap with no hand gives 'No hand'", "No hand" in labels)
    s.set_threshold(1.0); s.set_smoothing(3); check("threshold and smoothing reach the live predictor", s._predictor.confidence_threshold == 1.0 and s._predictor.smoothing_window == 3 and s.threshold == 1.0 and s.smoothing == 3)
    s.stop(); check("stop releases camera and closes the detector", not s.running and Stub.instances[-1].closed); s.stop(); check("stop twice is safe", True)
    s.start(); n = 0
    try:
        while True: s.step(); n += 1
    except lg.SessionError as e: check(f"video end -> SessionError with explanation after {n} frames", n == 60 and "stopped delivering frames" in str(e))
    s.stop()
    moved = config.MODEL_PATH.with_name("moved.pkl"); config.MODEL_PATH.rename(moved)
    s2 = lg.RecognitionSession(camera_source=VIDEO, threshold=.7, smoothing=1); s2.start()
    f = s2.step(); check("no model: still runs, says 'No model', explains why", s2.running and not s2.has_model and "Train a model first" in s2.model_message and f.prediction.status == "no_model" and f.hand_present)
    s2.set_threshold(.9); s2.set_smoothing(2); moved.rename(config.MODEL_PATH); s2.reload_model()
    check("reload_model picks up a newly trained model and keeps the settings", s2.has_model and s2._predictor.confidence_threshold == .9 and s2._predictor.smoothing_window == 2 and s2.model_message is None); s2.stop()
    config.MODEL_PATH.write_bytes(b"junk"); s3 = lg.RecognitionSession(camera_source=VIDEO); s3.start()
    check("damaged model file does not crash the camera start", s3.running and not s3.has_model and "damaged" in s3.model_message); s3.stop()
    s4 = lg.RecognitionSession(camera_source=VIDEO, threshold=5.0)   # invalid threshold must not crash start()
    s4.start(); check("invalid threshold is reported as 'no model' message instead of crashing", s4.running and not s4.has_model and s4.model_message); s4.stop()
    Stub_cls = lg.HandDetector
    class Missing:
        def __init__(self, **kw): raise HandDetectionError("Hand model file not found: x")
    lg.HandDetector = Missing; s5 = lg.RecognitionSession(camera_source=VIDEO)
    check("missing hand model -> SessionError, nothing left open", "Hand model file not found" in (raises(lg.SessionError, s5.start) or "") and not s5.running)
    lg.HandDetector = Stub_cls; Stub.instances.clear(); s6 = lg.RecognitionSession(camera_source=MISSING_VIDEO)
    check("camera cannot open -> SessionError and the detector is closed again", "not found" in (raises(lg.SessionError, s6.start) or "") and Stub.instances[-1].closed and not s6.running)
print(); print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)