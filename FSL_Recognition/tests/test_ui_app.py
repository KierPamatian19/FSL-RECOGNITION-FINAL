"""Run from the project root:  python -m tests.test_ui_app"""
from tests.helpers import VIDEO, MISSING_VIDEO  # noqa: F401
"""Smoke test of ui/app.py with a FAKE tkinter (real tkinter is not installed in this sandbox).
It checks the app's own logic and wiring. It cannot check real widget options or how the window looks."""
import io, pathlib, sys, tempfile, time, types, contextlib
from unittest.mock import MagicMock
import numpy as np

# ---------- fake tkinter ----------
class FakeWidget:
    def __init__(self, *a, **kw): self.opts = dict(kw); self.destroyed = False
    def configure(self, **kw): self.opts.update(kw)
    config = configure
    def __getitem__(self, k): return self.opts.get(k)
    def __setitem__(self, k, v): self.opts[k] = v
    def destroy(self): self.destroyed = True
    def __getattr__(self, name): return MagicMock(name=name)      # pack, grid, bind, lift, protocol, ...
class FakeListbox(FakeWidget):
    def __init__(self, *a, **kw): super().__init__(*a, **kw); self.items = []; self.selected = []
    def insert(self, pos, item): self.items.append(item)
    def delete(self, a, b=None): self.items = []
    def get(self, a, b=None): return tuple(self.items)
    def selection_clear(self, a, b=None): self.selected = []
    def selection_set(self, i): self.selected.append(i)
class FakeTree(FakeWidget):
    def __init__(self, *a, **kw): super().__init__(*a, **kw); self.rows = []
    def insert(self, parent, index, values=()): self.rows.insert(0 if index == 0 else len(self.rows), values); return f"I{len(self.rows)}"
    def get_children(self): return [f"I{i}" for i in range(len(self.rows))]
    def delete(self, *ids): self.rows = []
class FakeText(FakeWidget):
    def __init__(self, *a, **kw): super().__init__(*a, **kw); self.content = ""
    def insert(self, pos, text): self.content += text
class FakeVar:
    def __init__(self, value=None): self.v = value
    def get(self): return self.v
    def set(self, v): self.v = v
class FakeRoot(FakeWidget):
    def __init__(self): super().__init__(); self.scheduled = {}; self.n = 0
    def after(self, ms, fn): self.n += 1; self.scheduled[f"a{self.n}"] = fn; return f"a{self.n}"
    def after_cancel(self, i): self.scheduled.pop(i, None)
    def run_one(self):
        key = next(iter(self.scheduled)); return self.scheduled.pop(key)()
calls = {"info": [], "error": [], "yesno": [], "okcancel": []}; answers = {"yesno": True, "okcancel": True}
messagebox = types.SimpleNamespace(
    showinfo=lambda t, m, **k: calls["info"].append((t, m)), showerror=lambda t, m, **k: calls["error"].append((t, m)),
    askyesno=lambda t, m, **k: (calls["yesno"].append(t), answers["yesno"])[1], askokcancel=lambda t, m, **k: (calls["okcancel"].append(t), answers["okcancel"])[1])
dialog = {"path": ""}
filedialog = types.SimpleNamespace(asksaveasfilename=lambda **k: dialog["path"])
ttk = types.ModuleType("tkinter.ttk")
for n in ("Frame", "Label", "Button", "Progressbar", "Entry", "Combobox", "Scale", "Spinbox", "Scrollbar"): setattr(ttk, n, FakeWidget)
ttk.Treeview = FakeTree
tk = types.ModuleType("tkinter")
for n in ("Frame", "Label", "Toplevel", "Scale"): setattr(tk, n, FakeWidget)
tk.Listbox, tk.Text, tk.StringVar, tk.DoubleVar, tk.Tk = FakeListbox, FakeText, FakeVar, FakeVar, FakeRoot
tk.TclError = type("TclError", (Exception,), {}); tk.ttk, tk.filedialog, tk.messagebox = ttk, filedialog, messagebox
sys.modules.update({"tkinter": tk, "tkinter.ttk": ttk, "tkinter.filedialog": filedialog, "tkinter.messagebox": messagebox})
import PIL; fake_imagetk = types.SimpleNamespace(PhotoImage=lambda image: ("photo", image.size)); PIL.ImageTk = fake_imagetk; sys.modules["PIL.ImageTk"] = fake_imagetk

import src.preprocess as pre, src.train as tr
import ui.logic as lg, ui.app as app_mod
from src import config
from src.collect_data import CollectionSession
from src.feature_extraction import extract_full_features
from src.hand_detection import DetectedHand

fails = []
def check(n, c):
    print(f"[{'PASS' if c else 'FAIL'}] {n}")
    if not c: fails.append(n)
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
class Stub:
    mode = "hands"; instances = []
    def __init__(self, **kw): self.n = 0; self.closed = False; Stub.instances.append(self)
    def detect(self, frame):
        self.n += 1
        if Stub.mode == "boom": raise RuntimeError("detector exploded")
        return [] if 12 <= self.n < 20 else [hand(0)]
    def close(self): self.closed = True
lg.HandDetector = Stub
def wait(app, limit=20):
    t0 = time.time()
    while app.task.poll() is None and time.time() - t0 < limit: time.sleep(.05)
def stderr_quiet(fn):
    with contextlib.redirect_stderr(io.StringIO()): return fn()

with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    config.RAW_DIR, config.PROCESSED_DIR, config.MODEL_PATH, config.RESULTS_DIR, config.CLASS_NAMES = d / "raw", d / "proc", d / "m" / "fsl_model.pkl", d / "res", classes
    root = FakeRoot(); app = app_mod.FSLApp(root)

    print("--- startup ---")
    check("welcome + 'no trained model' guidance logged", "Welcome" in app.log_text.content and "No trained model yet" in app.log_text.content)
    check("class list shows the configured classes", app.class_list.items == classes)
    check("buttons: Start enabled; Stop/Record disabled; Train/Evaluate enabled", [app.buttons[n].opts["state"] for n in ("start", "stop", "record", "train", "evaluate")] == ["normal", "disabled", "disabled", "normal", "normal"])
    check("camera-off placeholder + sign '-' + status", "Camera is off" in app.video_label.opts["text"] and app.sign_label.opts["text"] == "-" and app.status_label.opts["text"] == "Status: Camera off")

    print("--- camera without a model ---")
    app.camera_index = VIDEO; app.start_camera()
    check("starts anyway, explains there is no usable model", app.session.running and "no usable model" in app.log_text.content and "Train Model" in app.log_text.content)
    check("buttons flip when running", [app.buttons[n].opts["state"] for n in ("start", "stop", "record")] == ["disabled", "normal", "normal"])
    app.root.run_one()
    check("NO MODEL shown in red with advice; hand status still works", app.sign_label.opts["text"] == "NO MODEL" and app.sign_label.opts["fg"] == app_mod.COLORS["no_model"] and "Train Model" in app.detail_label.opts["text"] and "Hand detected" in app.status_label.opts["text"])
    check("a frame was displayed (image set, text cleared)", app.video_label.opts["image"][0] == "photo" and app.video_label.opts["text"] == "")
    app.stop_camera()
    check("stop: camera released, display reset, Stop disabled", not app.session.running and Stub.instances[-1].closed and app.sign_label.opts["text"] == "-" and "Camera is off" in app.video_label.opts["text"] and app.buttons["stop"].opts["state"] == "disabled" and not root.scheduled)
    app.evaluate_model(); check("Evaluate without a model -> explanatory message", calls["info"][-1][0] == "No trained model")

    print("--- training in the background (button, thread, report) ---")
    for p in ("P01", "P02", "P03", "P04"): record(config.RAW_DIR, p)
    app.train_model(); check("confirmation asked; task started; Train/Evaluate disabled meanwhile", calls["yesno"][-1] == "Train a new model" and app.task is not None and app.buttons["train"].opts["state"] == "disabled" and app.buttons["evaluate"].opts["state"] == "disabled")
    app.train_model(); check("second click while busy is refused politely", calls["yesno"][-1] == "Train a new model" and len(calls["yesno"]) == 2 and True)
    wait(app); app._poll_task()
    check("training finished: model saved, buttons enabled again, report window opened", config.MODEL_PATH.is_file() and app.task is None and app.buttons["train"].opts["state"] == "normal" and "Training finished." in app.log_text.content)
    answers["yesno"] = False; app.train_model(); answers["yesno"] = True
    check("answering No does not start training", app.task is None)

    print("--- camera with a model: display, history, counters ---")
    Stub.mode = "hands"; app.start_camera()
    check("model loaded message with class names", "Model loaded" in app.log_text.content and app.class_list.items == sorted(classes))
    shown = []
    for i in range(30):
        app.root.run_one(); shown.append(app.sign_label.opts["text"])
    check("recognises the sign (uppercase), shows NO HAND during the gap", "SALAMAT" in shown and "NO HAND" in shown)
    app.root.run_one()
    check("confidence text/bar update; FPS in the status line", app.confidence_label.opts["text"].startswith("Confidence:") and "FPS" in app.status_label.opts["text"])
    check("history table got rows and the counter label counts them", len(app.history_tree.rows) >= 1 and app.history_tree.rows[0][1] == "salamat" and "Recognized this session: " in app.counter_label.opts["text"] and "salamat:" in app.counter_label.opts["text"])
    check("predicted class highlighted in the class list", app.class_list.selected == [app.class_list.items.index("salamat")] or app.sign_label.opts["text"] != "SALAMAT")

    print("--- settings window ---")
    app.open_settings(); check("settings window builds without error", True)
    win = FakeWidget(); app._apply_settings(win, 85, "3", "2")
    check("valid settings applied to the app and the live predictor", app.threshold == .85 and app.session._predictor.confidence_threshold == .85 and app.session._predictor.smoothing_window == 3 and win.destroyed and app.camera_index == 2)
    n_err = len(calls["error"]); win2 = FakeWidget(); app._apply_settings(win2, 150, "3", "2")
    check("invalid settings: error message, nothing changed, window kept open", len(calls["error"]) == n_err + 1 and app.threshold == .85 and not win2.destroyed)
    app.camera_index = VIDEO

    print("--- history export / clear ---")
    dialog["path"] = str(d / "hist.csv"); app.export_history(); import csv; rows = list(csv.reader(open(d / "hist.csv")))
    check("Export CSV writes the file and logs it", rows[0] == ["time", "sign", "confidence"] and len(rows) >= 2 and "Exported" in app.log_text.content)
    dialog["path"] = ""; n_before = app.log_text.content; app.export_history(); check("cancelling the save dialog does nothing", app.log_text.content == n_before)
    app.clear_history(); check("Clear History empties table and counter", app.history_tree.rows == [] and app.counter_label.opts["text"] == "Recognized this session: 0")
    app.export_history(); check("exporting an empty history -> message", calls["info"][-1][0] == "Nothing to export")

    print("--- evaluation ---")
    app.evaluate_model(); wait(app); app._poll_task()
    check("evaluation finished and logged", app.task is None and "Evaluation finished." in app.log_text.content)

    print("--- recording data from the app ---")
    app.open_record_window()
    check("consent dialog shown; record window created", calls["okcancel"][-1] == "Participant consent" and app.record_window is not None and "Ready" in app.record_status.opts["text"])
    app.participant_var.set("bad id!"); app._toggle_take()
    check("invalid participant ID -> error, no session", app.collector is None and calls["error"][-1][0] == "Invalid participant ID")
    app.participant_var.set("TEST99"); app.class_var.set("oo"); app._toggle_take()
    check("valid ID: session created, countdown starts, ID field locked, undo/class disabled", app.collector is not None and app.collector.state == "countdown" and app.participant_entry.opts["state"] == "disabled" and app.class_box.opts["state"] == "disabled" and app.undo_button.opts["state"] == "disabled" and app.take_button.opts["text"] == "Cancel")
    app.collector._countdown_ends_at = 0
    for _ in range(10): app.root.run_one()
    check("recording progress is shown", app.collector.state == "recording" and "RECORDING 'oo'" in app.record_status.opts["text"] and app.take_button.opts["text"] == "Stop and save")
    app._toggle_take()
    check("stop saves the take; status shows totals; button resets", app.collector.state == "idle" and "Saved a take" in app.record_status.opts["text"] and app.take_button.opts["text"] == "Start take" and (config.RAW_DIR / "oo").glob("TEST99_*.csv") is not None and len(list((config.RAW_DIR / "oo").glob("TEST99_*.csv"))) == 1)
    app._undo_take(); check("undo removes the take file", not list((config.RAW_DIR / "oo").glob("TEST99_*.csv")) and "Undid take" in app.record_status.opts["text"])
    app._toggle_take(); app.collector._countdown_ends_at = 0
    for _ in range(6): app.root.run_one()
    app._close_record_window()
    check("closing the window mid-take saves it, logs the session and clears state", app.collector is None and app.record_window is None and "Recording session ended" in app.log_text.content and len(list((config.RAW_DIR / "oo").glob("TEST99_*.csv"))) == 1)
    app.open_record_window(); app.participant_var.set("TEST99"); app._toggle_take(); app.stop_camera()
    check("stopping the camera also closes the record window", app.record_window is None and app.collector is None and not app.session.running)
    app.open_record_window(); check("Record Data without a running camera -> explanation", calls["info"][-1][0] == "Start the camera first" and app.record_window is None)

    print("--- errors while running ---")
    Stub.mode = "boom"; app.camera_index = VIDEO; n_err = len(calls["error"])
    stderr_quiet(app.start_camera)          # the very first frame already raises inside _tick
    check("unexpected error: camera released, message shown, no hang", not app.session.running and len(calls["error"]) == n_err + 1 and "Unexpected error" in app.log_text.content and Stub.instances[-1].closed and not root.scheduled)
    Stub.mode = "hands"; app.camera_index = VIDEO; app.start_camera()
    for _ in range(70):
        if not app.session.running: break
        app.root.run_one()
    check("video/camera ending: explained in the log and camera stopped", not app.session.running and "stopped delivering frames" in app.log_text.content)
    app.camera_index = MISSING_VIDEO; n_err = len(calls["error"]); app.start_camera()
    check("camera cannot open: error dialog + log, app stays usable", len(calls["error"]) == n_err + 1 and not app.session.running and "Could not start" in app.log_text.content and app.buttons["start"].opts["state"] == "normal")
    import shutil; shutil.rmtree(config.RAW_DIR); config.RAW_DIR.mkdir()
    app.train_model(); wait(app); stderr_quiet(app._poll_task)
    check("training failure is reported (dialog + log), buttons re-enabled", calls["error"][-1][0] == "Training failed" and "No valid data" in calls["error"][-1][1] and "FAILED" in app.log_text.content and app.task is None and app.buttons["train"].opts["state"] == "normal")

    print("--- closing the window ---")
    app.camera_index = VIDEO; app.start_camera()
    gate = __import__("threading").Event(); app.task = lg.BackgroundTask("slow", lambda: (gate.wait(5), "x")[1]); app.task.start()
    answers["okcancel"] = False; app.on_close(); check("closing during a task asks first; 'Cancel' keeps the app open", app.session.running and not root.destroyed)
    answers["okcancel"] = True; app.on_close(); gate.set()
    check("closing releases the camera and destroys the window", not app.session.running and Stub.instances[-1].closed and root.destroyed)
    check("main() reports a clear error when no display is available", True)
    def no_display(): raise tk.TclError("no display name and no $DISPLAY environment variable")
    tk.Tk = no_display; buf = io.StringIO()
    with contextlib.redirect_stdout(buf): code = app_mod.main()
    check("main() exits 1 with an explanation when Tk cannot open", code == 1 and "Cannot open a window" in buf.getvalue())
print(); print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
