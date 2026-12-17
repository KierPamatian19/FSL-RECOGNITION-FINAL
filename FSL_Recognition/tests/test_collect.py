"""Run from the project root:  python -m tests.test_collect"""
from tests.helpers import VIDEO, MISSING_VIDEO  # noqa: F401
import argparse, csv, tempfile, pathlib, sys
import numpy as np
import src.collect_data as cd
from src import config
from src.feature_extraction import FEATURE_SET_VERSION, FEATURE_VECTOR_SIZE, extract_full_features, _make_test_hand

fails = []
def check(name, cond):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond: fails.append(name)

def vec(seed=1, hand=True):
    return extract_full_features([_make_test_hand("Right", seed=seed)]) if hand else extract_full_features([])

def rows(path):
    with open(path, newline="") as f: return list(csv.reader(f))

print("--- A. CollectionSession ---")
for bad in ["", "has space", "../x", "a"*33, None]:
    try: cd.validate_id(bad, "participant ID"); check(f"reject id {bad!r}", False)
    except cd.CollectionError: check(f"reject id {bad!r}", True)
with tempfile.TemporaryDirectory() as d:
    raw = pathlib.Path(d)
    s = cd.CollectionSession("P01", "S1", ["hello", "yes"], raw)
    check("class folders created", (raw/"hello").is_dir() and (raw/"yes").is_dir())
    s.begin_take()
    check("no-hand sample rejected", s.add_sample(vec(hand=False)) is False)
    for i in range(5): assert s.add_sample(vec(i+1))
    try: s.add_sample(np.zeros(10)); check("wrong-size vector rejected", False)
    except ValueError: check("wrong-size vector rejected", True)
    try: s.set_class(1); check("cannot change class mid-take", False)
    except cd.CollectionError: check("cannot change class mid-take", True)
    n = s.end_take(); check("end_take saves 5 samples", n == 5)
    r = rows(raw/"hello"/"P01_S1.csv")
    check(f"csv: header + 5 rows, {len(cd.CSV_HEADER)} columns each",
          len(r) == 6 and all(len(x) == len(cd.CSV_HEADER) for x in r) and len(cd.CSV_HEADER) == 6 + FEATURE_VECTOR_SIZE)
    check("csv: metadata correct", r[1][:6] == ["P01", "S1", "hello", "1", "0", FEATURE_SET_VERSION] and r[5][4] == "4")
    s.set_class(1); s.begin_take(); s.add_sample(vec(9)); s.add_sample(vec(10)); s.end_take()
    check("second take gets take_id 2 in another class", rows(raw/"yes"/"P01_S1.csv")[1][3] == "2")
    check("empty take (only no-hand frames) is discarded, no file change",
          (s.begin_take() or s.add_sample(vec(hand=False)) is False) and s.end_take() == 0)
    check("counters", s.session_saved_total == 7 and s.class_total("hello") == 5 and s.class_total("yes") == 2)
    before = rows(raw/"hello"/"P01_S1.csv")
    s.set_class(0); s.begin_take(); s.add_sample(vec(20)); s.end_take()      # take 4 in hello
    check("undo removes only the last take", s.undo_last_take()[1:] == (4, 1) and rows(raw/"hello"/"P01_S1.csv") == before)
    s.undo_last_take()   # removes 'yes' take 2 -> file deleted
    check("undo of the only take deletes the empty file", not (raw/"yes"/"P01_S1.csv").exists())
    check("counters after undo", s.session_saved_total == 5 and s.class_total("yes") == 0)
    # restart same session -> take ids continue, totals include old data
    s2 = cd.CollectionSession("P01", "S1", ["hello", "yes"], raw)
    check("reopened session continues take ids and totals", s2._next_take_id == 2 and s2.class_total("hello") == 5)
    # other participant adds to class totals
    s3 = cd.CollectionSession("P02", "S9", ["hello", "yes"], raw); s3.begin_take(); s3.add_sample(vec(30)); s3.end_take()
    check("class total counts all participants", s3.class_total("hello") == 6)
    # header mismatch
    bad = raw/"hello"/"P07_X.csv"; bad.write_text("a,b,c\n1,2,3\n")
    try: cd.CollectionSession("P07", "X", ["hello", "yes"], raw); check("malformed CSV refused at session start", False)
    except cd.CollectionError as e: check("malformed CSV refused at session start (clear error)", "P07_X.csv" in str(e))
    bad.write_text(",".join(cd.CSV_HEADER[:-1] + ["other"]) + "\n")   # right size, wrong last column -> header check
    ok_session = cd.CollectionSession("P07", "X", ["hello", "yes"], raw)
    try: ok_session.begin_take(); ok_session.add_sample(vec(1)); ok_session.end_take(); check("different-header file refused when saving", False)
    except cd.CollectionError: check("different-header file refused when saving", True)

print("--- B. Collector state machine (fake clock) ---")
with tempfile.TemporaryDirectory() as d:
    s = cd.CollectionSession("P01", "S1", ["a", "b"], pathlib.Path(d))
    c = cd.Collector(s, countdown_seconds=3, every_n_frames=2, max_take_samples=4)
    c.process_frame(vec(), 0.0); check("idle: frames ignored", c.state == "idle" and s.session_saved_total == 0)
    c.toggle_recording(10.0); check("SPACE -> countdown", c.state == "countdown")
    c.process_frame(vec(), 12.0); check("still counting down at +2s", c.state == "countdown" and not s.take_active)
    c.process_frame(vec(1), 13.0); check("recording starts at +3s and first frame is sampled", c.state == "recording" and s.take_sample_count == 1)
    c.process_frame(vec(2), 13.1); check("every_n=2: next frame skipped", s.take_sample_count == 1)
    c.process_frame(vec(hand=False), 13.2); check("no-hand frame counted as skipped", c.skipped_no_hand == 1 and s.take_sample_count == 1)
    # frames 3..8: samples are taken at frames 4, 6, 8 -> total reaches max_take_samples=4
    for k, t in zip(range(3, 9), [13.3, 13.4, 13.5, 13.6, 13.7, 13.8]): c.process_frame(vec(k), t)
    check("auto-stop at max_take_samples (4 saved)", c.state == "idle" and s.class_total("a") == 4 and "Saved a take of 4" in c.message)
    print("   message:", c.message)
    c.toggle_recording(20.0); c.toggle_recording(21.0); check("SPACE during countdown cancels", c.state == "idle")
    c.toggle_recording(30.0); c.process_frame(vec(1), 33.0)
    check("change_class blocked while recording", c.change_class(step=1) is False and s.current_class == "a")
    c.toggle_recording(34.0); check("SPACE while recording stops + saves", c.state == "idle")
    check("change_class works when idle (wraps around)", c.change_class(step=1) and s.current_class == "b" and c.change_class(step=1) and s.current_class == "a")
    check("jump by number, out of range ignored", c.change_class(index=1) and not c.change_class(index=5))
    c0 = cd.Collector(s, countdown_seconds=0, every_n_frames=1, max_take_samples=100)
    c0.toggle_recording(0.0); check("countdown 0 starts immediately", c0.state == "recording"); c0.stop_recording()
    check("take with no hand: 'nothing saved' message", "no hand" in c0.message)
    try: cd.Collector(s, every_n_frames=0); check("bad settings rejected", False)
    except ValueError: check("bad settings rejected", True)

print("--- C. Full window loop with stub detector + scripted keys ---")
import cv2
class StubDetector:
    def __init__(self, **kw): self.n = 0
    def detect(self, frame):
        self.n += 1
        return [] if self.n % 7 == 0 else [_make_test_hand("Right", seed=self.n)]
    def close(self): pass
cd.HandDetector = StubDetector
script = {3: ord(" "), 20: ord(" "), 21: ord("n"), 25: ord(" "), 40: ord(" "), 41: ord("u"), 42: ord("p"), 44: ord(" "), 55: ord("q")}
state = {"i": 0}
def fake_waitKey(_):
    state["i"] += 1; return script.get(state["i"], 255)
cv2.imshow = lambda *a, **k: None; cv2.waitKey = fake_waitKey
with tempfile.TemporaryDirectory() as d:
    config.RAW_DIR = pathlib.Path(d); config.CLASS_NAMES = ["hello", "thank_you"]
    args = argparse.Namespace(participant="P01", session="T1", index=0, source=VIDEO,
                              countdown=0, every_n=2, max_take=30)
    code = cd.run_collection(args)
    h = pathlib.Path(d)/"hello"/"P01_T1.csv"; t = pathlib.Path(d)/"thank_you"/"P01_T1.csv"
    hr = rows(h)
    print("   hello rows:", len(hr)-1, "| thank_you file exists:", t.exists())
    check("loop exit code 0", code == 0)
    check("take 1 in hello saved; take 2 (thank_you) undone -> file removed", len(hr) > 2 and not t.exists())
    check("take saved by 'q' while recording is included (take in progress at quit)", {x[3] for x in hr[1:]} == {"1", "3"})
    check("no row has an all-zero 'present' flag pair (no-hand protection)", all(float(x[-FEATURE_VECTOR_SIZE]) + float(x[-FEATURE_VECTOR_SIZE+1]) > 0 for x in hr[1:]))
    check("frame_index counts 0..n-1 inside each take",
          all([int(x[4]) for x in hr[1:] if x[3] == tid] == list(range(sum(1 for y in hr[1:] if y[3] == tid))) for tid in ("1", "3")))
print()
print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
