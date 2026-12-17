"""Run from the project root:  python -m tests.test_camera_hand_features

Tests camera.py, hand_detection.py (everything that does not need the real MediaPipe model
file or a webcam) and feature_extraction.py. The live webcam and the real hand detector can
only be checked by running  python -m src.camera  and  python -m src.hand_detection  yourself.
"""
import argparse, contextlib, io, pathlib, sys, tempfile
from types import SimpleNamespace as NS
import cv2, numpy as np
from tests.helpers import VIDEO, MISSING_VIDEO
from src import camera as cam, config, feature_extraction as fe, hand_detection as hd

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

print("--- camera.py (a video file stands in for the webcam) ---")
c = cam.Camera(source=VIDEO, mirror=False); check("not open before open()", not c.is_open and c.read() == (False, None))
c.open(); check("opens and reports the real frame size", c.is_open and c.get_frame_size() == (640, 480))
n = 0
while c.read()[0]: n += 1
check("every frame is delivered (the warm-up frame is not lost): 60", n == 60)
c.release(); c.release(); check("release is safe twice; read after release gives (False, None)", not c.is_open and c.read() == (False, None))
with cam.Camera(source=VIDEO, mirror=False) as c2: ok, plain = c2.read()
check("with-block releases the camera", not c2.is_open and ok and plain.shape == (480, 640, 3))
with cam.Camera(source=VIDEO, mirror=True) as c3: ok, flipped = c3.read()
check("mirror=True flips left-right", np.array_equal(flipped, plain[:, ::-1]) and not np.array_equal(flipped, plain))
check("missing video file -> CameraError with the path", MISSING_VIDEO in (raises(cam.CameraError, cam.Camera(source=MISSING_VIDEO).open) or ""))
err = raises(cam.CameraError, lambda: cam.Camera(source=4).open())
check("camera that does not exist -> CameraError with a checklist (skipped if this PC really has camera 4)", err is None or "Things to check" in err)
check("find_available_cameras returns a list of ints", all(isinstance(i, int) for i in cam.find_available_cameras(2)))
code, out = quiet(lambda: cam.run_camera_test(argparse.Namespace(list=False, index=0, source=VIDEO, width=640, height=480, no_display=True, max_frames=0)))
check("run_camera_test on the video: exit 0 and 60 frames", code == 0 and "Read 60 frames" in out)
code, out = quiet(lambda: cam.run_camera_test(argparse.Namespace(list=False, index=0, source=MISSING_VIDEO, width=640, height=480, no_display=True, max_frames=0)))
check("run_camera_test with a missing file: exit 1 and [ERROR]", code == 1 and "[ERROR]" in out)

print("--- hand_detection.py (no real model needed) ---")
check("skeleton: 21 connections, all 21 landmarks connected",
      len(hd.HAND_CONNECTIONS) == 21 and len(set(i for pair in hd.HAND_CONNECTIONS for i in pair)) == 21)
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    msg = raises(hd.HandDetectionError, lambda: hd.HandDetector(model_path=d / "none.task"))
    check("missing hand model -> error with the download command", msg is not None and "--download" in msg)
    (d / "bad.task").write_bytes(b"not a model" * 1000); (d / "empty.task").write_bytes(b"")
    check("damaged / empty model file -> HandDetectionError (no raw crash)",
          raises(hd.HandDetectionError, lambda: hd.HandDetector(model_path=d / "bad.task")) is not None
          and raises(hd.HandDetectionError, lambda: hd.HandDetector(model_path=d / "empty.task")) is not None)
    check("failed download -> clear error, no half-written file left",
          raises(hd.HandDetectionError, lambda: hd.download_model("http://127.0.0.1:9/x.task", d / "m.task")) is not None
          and not list(d.glob("*.part")) and not (d / "m.task").exists())

lm = lambda n=21, off=0.0: [NS(x=off + i * 0.01, y=0.5, z=0.0) for i in range(n)]
cat = lambda name, s: [NS(category_name=name, score=s)]
fake = NS(hand_landmarks=[lm(21, .6), lm(21, .1), lm(5)], hand_world_landmarks=[lm(), lm(), lm()],
          handedness=[cat("Right", .9), cat("Left", .8), cat("Left", .7)])
hands = hd.HandDetector._convert_result(fake)
check("result conversion keeps 2 good hands, skips the malformed one; float32 (21, 3)", len(hands) == 2 and hands[0].landmarks.shape == (21, 3) and hands[0].landmarks.dtype == np.float32)
check("hands are ordered Left first", [h.handedness for h in hd.order_hands(hands)] == ["Left", "Right"])
check("mirrored input swaps Left/Right (so labels match the real hands)",
      [h.handedness for h in hd.HandDetector._convert_result(fake, True)] == ["Left", "Right"] and [h.handedness for h in hd.HandDetector._convert_result(fake, False)] == ["Right", "Left"])
blank = np.zeros((480, 640, 3), np.uint8); hd.draw_hands(blank, []); check("drawing no hands changes nothing", blank.sum() == 0)
hd.draw_hands(blank, hands); check("drawing hands paints pixels", blank.sum() > 0)
det = hd.HandDetector.__new__(hd.HandDetector); det._last_timestamp_ms = -1
ts = [det._next_timestamp_ms() for _ in range(1000)]; check("timestamps strictly increase", all(b > a for a, b in zip(ts, ts[1:])))
check("empty frame -> ValueError", raises(ValueError, lambda: det.detect(np.zeros((0, 0, 3), np.uint8))) is not None)

print("--- feature_extraction.py ---")
_, out = quiet(fe.run_selftest); check("built-in self-test (20 checks) passes", fe.run_selftest.__name__ and "All checks passed." in out)
check("feature layout: hands 128 = 2 flags + 2 x 63; face 25 = flag + 24 scores; full 153",
      fe.HANDS_VECTOR_SIZE == 128 and fe.FACE_VECTOR_SIZE == 25 and fe.FEATURE_VECTOR_SIZE == 153 and len(fe.get_feature_names()) == 153)

print("--- config.py ---")
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d); saved = (config.RAW_DIR, config.PROCESSED_DIR, config.MODELS_DIR, config.RESULTS_DIR)
    config.RAW_DIR, config.PROCESSED_DIR, config.MODELS_DIR, config.RESULTS_DIR = d / "raw", d / "proc", d / "models", d / "res"
    config.ensure_project_dirs(); config.RAW_DIR, config.PROCESSED_DIR, config.MODELS_DIR, config.RESULTS_DIR = saved
    check("ensure_project_dirs creates a folder for every class", all((d / "raw" / n).is_dir() for n in config.CLASS_NAMES))
check("class names are safe for folder names", all(n.replace("_", "").replace("-", "").isalnum() for n in config.CLASS_NAMES) and len(set(config.CLASS_NAMES)) == len(config.CLASS_NAMES))
print(); print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
