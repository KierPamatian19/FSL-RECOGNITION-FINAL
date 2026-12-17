"""Tkinter desktop app for FSL gesture recognition (Stage 9).

Run from the project root:
    python -m ui.app

This file only builds the window and reacts to buttons. The real work (camera,
detection, prediction, training, history, settings checks) is in ui/logic.py and
in the src/ modules, so the app behaves exactly like the command-line tools.

How the window stays responsive:
  - The camera loop uses root.after(): it processes ONE frame, returns to the
    window, and schedules the next frame. It never blocks in a while-loop.
  - Training and evaluation run in a background thread (BackgroundTask). The
    thread never touches a widget; a timer (_poll_task) collects the result.
"""

import sys
import time
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from datetime import datetime
from typing import Callable, Dict, Optional

from PIL import ImageTk

from src import config
from src.collect_data import CollectionError, Collector
from src.face_detection import FACE_BLENDSHAPE_NAMES
from src.feature_extraction import FEATURE_VIEWS
from src.predict import STATUS_OK
from ui.logic import (
    BackgroundTask,
    HistoryEntry,
    HistoryError,
    PredictionHistory,
    RecognitionSession,
    SessionError,
    describe_prediction,
    frame_to_image,
    parse_feature_view,
    parse_settings,
    run_comparison_job,
    run_evaluation_job,
    run_training_job,
    start_data_collection,
)

FONT = "Segoe UI"
VIDEO_WIDTH, VIDEO_HEIGHT = 640, 480
TICK_MS = 10          # pause between camera frames (the real rate is limited by processing)
POLL_MS = 250         # how often to check a background task

COLORS = {
    "ok": "#1b8a3a",        # green: a sign was recognized
    "uncertain": "#d9730d", # orange: hand visible, not sure
    "no_hand": "#6b7280",   # grey: no hand
    "no_model": "#b91c1c",  # red: no trained model
}

# An expression counts as "detected" when its bar is at least this full (0.50 = 50%).
EXPRESSION_THRESHOLD = 0.50

# Friendly names for the face scores. A Left/Right pair (for example mouthSmileLeft and
# mouthSmileRight) shares one name, so a smile on both sides is reported as just "Smile".
EXPRESSION_LABELS = {
    "browDown": "Eyebrows lowered",
    "browInnerUp": "Inner eyebrows raised",
    "browOuterUp": "Eyebrows raised",
    "eyeBlink": "Eyes closed",
    "eyeSquint": "Eyes squinting",
    "eyeWide": "Eyes wide open",
    "jawOpen": "Mouth open",
    "mouthClose": "Lips closed",
    "mouthFunnel": "Mouth rounded",
    "mouthPucker": "Lips puckered",
    "mouthSmile": "Smile",
    "mouthFrown": "Frown",
    "mouthPress": "Lips pressed",
    "mouthStretch": "Mouth stretched",
    "mouthShrugUpper": "Upper lip raised",
}


def detect_expressions(names, scores, threshold=EXPRESSION_THRESHOLD):
    """Return the friendly names of the expressions whose score is at or above the threshold."""
    found = {}      # base name -> which sides reached the threshold
    order = []      # keeps the order of the bars
    for name, score in zip(names, scores):
        if score < threshold:
            continue
        if name.endswith("Left"):
            base, side = name[:-4], "left"
        elif name.endswith("Right"):
            base, side = name[:-5], "right"
        else:
            base, side = name, ""
        if base not in found:
            found[base] = set()
            order.append(base)
        found[base].add(side)

    result = []
    for base in order:
        label = EXPRESSION_LABELS.get(base, base)
        sides = found[base]
        if sides == {"left"}:
            label += " (left side)"
        elif sides == {"right"}:
            label += " (right side)"
        result.append(label)
    return result

HELP_TEXT = """FSL GESTURE RECOGNITION SYSTEM

HOW TO USE
1. Record Data: start the camera, open Record Data, enter an anonymous participant
   code (P01, P02, ...), choose a sign and record several takes. Use ONE hand
   consistently and vary position and angle between takes.
2. Train Model: builds the dataset, splits it and trains the classifier. Needs
   collected data in dataset/raw.
3. Evaluate Model: measures the trained model on held-out test data and saves the
   plots in the results folder.
   Compare Features: trains a hands-only and a hands+face model on the same data and
   tells you whether facial expression helped, and how sure that result is.
4. Start Camera: shows the live preview, the detected sign and the confidence.

WHAT THE DISPLAY MEANS
- A sign name: the model's best guess reached the confidence threshold.
- UNCERTAIN: a hand is visible but the best guess is below the threshold.
- NO HAND: no hand is visible.  NO MODEL: no model has been trained yet.
- Confidence is the model's probability for its best guess. It is not a guarantee
  that the sign is correct.
- Expression: lists the facial expressions whose bar is at 50% or more (smile, raised
  eyebrows, ...). Click Face Expressions to see all 24 bars.

SETTINGS
- Confidence threshold: higher = fewer wrong answers but more "Uncertain".
  0.70 is only a starting value and has not been validated.
- Smoothing: averages the last N frames so the answer does not flicker.
- Camera index: 0 is the default camera; try 1 for an external one.
- Features: "hands" is the baseline. "hands_face" also uses facial-expression numbers
  (eyebrows, eyes, mouth). It needs the face model, recordings made with the face
  visible, and the face toward the camera when recognizing.

IMPORTANT LIMITATIONS
- This is a research prototype, not a replacement for a human interpreter.
- The sign names in config.py are labels only. Each gesture must be confirmed with
  a validated Filipino Sign Language source before it is used in research.
- A model trained on few participants may not work for other people. Results from a
  split that is not participant-independent are optimistic.

PRIVACY
- Only numbers are saved (hand landmarks and 24 facial-expression scores); no images or
  video. The consent form must mention the facial-expression numbers.
- Get each participant's consent and use anonymous codes.
"""


class FSLApp:
    """The main window."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("FSL Gesture Recognition System")
        root.minsize(1120, 780)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Current settings (changed in the Settings window).
        self.threshold = config.CONFIDENCE_THRESHOLD
        self.smoothing = config.PREDICTION_SMOOTHING_WINDOW
        self.camera_index = config.CAMERA_INDEX
        self.feature_view = config.DEFAULT_FEATURE_VIEW      # features used when training
        self._last_face_present: Optional[bool] = None       # None = face detector is off

        self.session = RecognitionSession(self.camera_index, self.threshold, self.smoothing)
        self.history = PredictionHistory()
        self.task: Optional[BackgroundTask] = None
        self._task_done: Optional[Callable[[str], None]] = None
        self.collector: Optional[Collector] = None
        self.record_window: Optional[tk.Toplevel] = None
        self.expression_window: Optional[tk.Toplevel] = None   # the window with the 24 expression bars
        self._expr_rows: list = []                             # (name label, bar, value label) per score
        self._expr_state: list = []                            # what each bar shows now
        self._expression_failed = False                        # set if the expression display ever errors

        self._after_id: Optional[str] = None
        self._photo: Optional[ImageTk.PhotoImage] = None   # keep a reference or Tk drops the image
        self._shown: Dict[str, object] = {}                # what is on screen now (avoids needless updates)

        self._build_ui()
        self._refresh_class_list()
        self._reset_display()
        self._update_buttons()
        self.log("Welcome. Click Start Camera to begin.")
        if config.MODEL_PATH.is_file():
            self.log("A trained model was found. It is loaded when the camera starts.")
        else:
            self.log("No trained model yet. Steps: Start Camera -> Record Data -> Train Model.")

    # ------------------------------------------------------------------
    # Building the window
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="FSL GESTURE RECOGNITION SYSTEM",
                  font=(FONT, 20, "bold")).pack(pady=(0, 10))

        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True)

        # Left: the live camera preview (a fixed-size box so the layout never jumps).
        video_box = tk.Frame(body, width=VIDEO_WIDTH, height=VIDEO_HEIGHT, bg="#111827")
        video_box.pack(side="left", anchor="n")
        video_box.pack_propagate(False)
        self.video_label = tk.Label(video_box, bg="#111827", fg="#e5e7eb",
                                    font=(FONT, 13), justify="center")
        self.video_label.pack(fill="both", expand=True)

        # Right: results, classes and history.
        right = ttk.Frame(body, padding=(18, 0, 0, 0))
        right.pack(side="left", fill="both", expand=True, anchor="n")

        ttk.Label(right, text="Detected Sign", font=(FONT, 11)).pack(anchor="w")
        self.sign_label = tk.Label(right, text="-", font=(FONT, 40, "bold"), anchor="w",
                                   fg=COLORS["no_hand"])
        self.sign_label.pack(fill="x")
        self.confidence_label = ttk.Label(right, text="Confidence: -", font=(FONT, 16))
        self.confidence_label.pack(anchor="w")
        self.confidence_bar = ttk.Progressbar(right, orient="horizontal", mode="determinate",
                                              maximum=100, length=320)
        self.confidence_bar.pack(anchor="w", pady=(4, 4))
        self.detail_label = ttk.Label(right, text="", font=(FONT, 10), wraplength=330,
                                      foreground="#374151")
        self.detail_label.pack(anchor="w")
        self.status_label = ttk.Label(right, text="Status: Camera off", font=(FONT, 12),
                                      wraplength=330, justify="left")
        self.status_label.pack(anchor="w", pady=(6, 2))
        self.expression_label = ttk.Label(right, text="Expression: -", font=(FONT, 12, "bold"),
                                          wraplength=330, justify="left", foreground="#374151")
        self.expression_label.pack(anchor="w", pady=(0, 10))

        ttk.Label(right, text="Gesture classes", font=(FONT, 11, "bold")).pack(anchor="w")
        self.class_list = tk.Listbox(right, height=5, exportselection=False, activestyle="none",
                                     font=(FONT, 12))
        self.class_list.pack(fill="x", pady=(2, 10))

        ttk.Label(right, text="Recent signs", font=(FONT, 11, "bold")).pack(anchor="w")
        columns = ("time", "sign", "confidence")
        self.history_tree = ttk.Treeview(right, columns=columns, show="headings", height=6)
        for name, title, width in (("time", "Time", 80), ("sign", "Sign", 140),
                                   ("confidence", "Confidence", 90)):
            self.history_tree.heading(name, text=title)
            self.history_tree.column(name, width=width, anchor="w")
        self.history_tree.pack(fill="x", pady=(2, 4))
        self.counter_label = ttk.Label(right, text="Recognized this session: 0", wraplength=330)
        self.counter_label.pack(anchor="w")
        history_buttons = ttk.Frame(right)
        history_buttons.pack(anchor="w", pady=(4, 0))
        ttk.Button(history_buttons, text="Clear History", command=self.clear_history).pack(side="left")
        ttk.Button(history_buttons, text="Export CSV", command=self.export_history).pack(side="left", padx=6)
        ttk.Button(history_buttons, text="Face Expressions",
                   command=self.open_expression_window).pack(side="left")

        # Button row.
        row = ttk.Frame(outer)
        row.pack(fill="x", pady=(12, 6))
        self.buttons: Dict[str, ttk.Button] = {}
        for name, text, command in (
            ("start", "Start Camera", self.start_camera),
            ("stop", "Stop Camera", self.stop_camera),
            ("record", "Record Data", self.open_record_window),
            ("train", "Train Model", self.train_model),
            ("evaluate", "Evaluate Model", self.evaluate_model),
            ("compare", "Compare Features", self.compare_features),
            ("settings", "Settings", self.open_settings),
            ("help", "Help / About", self.open_help),
        ):
            button = ttk.Button(row, text=text, command=command, width=15)
            button.pack(side="left", padx=(0, 8))
            self.buttons[name] = button

        # System status / instructions.
        ttk.Label(outer, text="System status", font=(FONT, 11, "bold")).pack(anchor="w")
        log_frame = ttk.Frame(outer)
        log_frame.pack(fill="both", expand=True)
        self.log_text = tk.Text(log_frame, height=7, wrap="word", state="disabled",
                                font=("Consolas", 10), background="#f9fafb")
        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.log_text.pack(side="left", fill="both", expand=True)

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    def log(self, message: str) -> None:
        """Add a time-stamped line to the status box."""
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{stamp}] {message}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _set_label(self, key: str, widget: ttk.Label, text: str) -> None:
        if self._shown.get(key) != text:
            self._shown[key] = text
            widget.configure(text=text)

    def _set_sign(self, text: str, color_key: str) -> None:
        value = (text, color_key)
        if self._shown.get("sign") != value:
            self._shown["sign"] = value
            self.sign_label.configure(text=text, fg=COLORS[color_key])

    def _highlight_class(self, label: Optional[str]) -> None:
        if "class" in self._shown and self._shown["class"] == label:
            return                                   # already showing this; nothing to do
        self._shown["class"] = label
        self.class_list.selection_clear(0, "end")
        names = list(self.class_list.get(0, "end"))
        if label in names:
            index = names.index(label)
            self.class_list.selection_set(index)
            self.class_list.see(index)

    def _refresh_class_list(self) -> None:
        self.class_list.delete(0, "end")
        for name in self.session.class_names:
            self.class_list.insert("end", name)
        self._shown.pop("class", None)

    def _show_placeholder(self) -> None:
        self._photo = None
        self.video_label.configure(image="", text="Camera is off.\n\nClick  Start Camera  to begin.")

    def _reset_display(self) -> None:
        self._shown.clear()
        self._set_sign("-", "no_hand")
        self._set_label("confidence", self.confidence_label, "Confidence: -")
        self.confidence_bar["value"] = 0
        self._set_label("detail", self.detail_label, "")
        self._set_label("status", self.status_label, "Status: Camera off")
        self._set_label("expression", self.expression_label, "Expression: -")
        self._highlight_class(None)
        self._show_placeholder()

    def _update_buttons(self) -> None:
        running = self.session.running
        busy = self.task is not None
        self._enable("start", not running)
        self._enable("stop", running)
        self._enable("record", running)
        self._enable("train", not busy)
        self._enable("evaluate", not busy)
        self._enable("compare", not busy)

    def _enable(self, name: str, enabled: bool) -> None:
        self.buttons[name].configure(state="normal" if enabled else "disabled")

    # ------------------------------------------------------------------
    # Camera
    # ------------------------------------------------------------------
    def start_camera(self) -> None:
        if self.session.running:
            return
        self.session.camera_source = self.camera_index
        try:
            self.session.start()
        except SessionError as error:
            self.log(f"Could not start: {error}")
            messagebox.showerror("Cannot start", str(error), parent=self.root)
            return

        self._refresh_class_list()
        if self.session.has_model:
            self.log("Camera started. Model loaded; classes: " + ", ".join(self.session.class_names) + ".")
        else:
            self.log("Camera started, but there is no usable model: " + str(self.session.model_message))
            self.log("You can still see hand detection. Record data and click Train Model to enable recognition.")

        # Always run the face detector, so the status line can show the face too.
        try:
            self.session.enable_face_recording(True)
        except SessionError as error:
            self.log(f"Face detection is off: {error}")

        self._update_buttons()
        self._tick()

    def stop_camera(self) -> None:
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        self._close_record_window()                 # saves a take in progress
        self._close_expression_window()
        was_running = self.session.running
        self.session.stop()                         # releases the camera
        self.history.reset_tracking()
        self._reset_display()
        self._update_buttons()
        if was_running:
            self.log("Camera stopped and released.")

    def _tick(self) -> None:
        """Process one frame, then ask Tk to call us again. Never blocks."""
        self._after_id = None
        if not self.session.running:
            return
        try:
            frame = self.session.step()
            self._show_frame(frame)
        except SessionError as error:
            self.log(str(error))
            self.stop_camera()
            return
        except Exception as error:                  # unexpected: release the camera instead of hanging
            traceback.print_exc()
            self.log(f"Unexpected error: {type(error).__name__}: {error}")
            self.stop_camera()
            messagebox.showerror("Unexpected error", f"{type(error).__name__}: {error}", parent=self.root)
            return
        self._after_id = self.root.after(TICK_MS, self._tick)

    def _show_frame(self, frame) -> None:
        image = frame_to_image(frame.image, VIDEO_WIDTH, VIDEO_HEIGHT)
        self._photo = ImageTk.PhotoImage(image)
        self.video_label.configure(image=self._photo, text="")

        info = describe_prediction(frame.prediction, frame.hand_present)
        self._set_sign(info.sign_text, info.color_key)
        self._set_label("confidence", self.confidence_label, info.confidence_text)
        self.confidence_bar["value"] = info.confidence_percent
        self._set_label("detail", self.detail_label, info.detail_text)
        self._last_face_present = frame.face_present if frame.face_active else None

        # Status line: show hand and face detection side by side.
        hand_text = "Hand detected" if frame.hand_present else "No hand"
        face_text = ""
        if frame.face_active:
            face_text = "   |   " + ("Face detected" if frame.face_present else "No face")
        self._set_label("status", self.status_label,
                        f"Status: {hand_text}{face_text}   |   FPS {frame.fps:.0f}")
        self._update_expressions(frame)
        self._highlight_class(frame.prediction.label if frame.prediction.status == STATUS_OK else None)

        entry = self.history.update(frame.prediction)
        if entry is not None:
            self._add_history_row(entry)

        if self.collector is not None:
            self.collector.process_frame(frame.features, time.monotonic())
            self._refresh_record_status()

    # ------------------------------------------------------------------
    # Facial expressions
    # ------------------------------------------------------------------
    def _expression_scores(self, frame):
        """The facial-expression scores (0 to 1) of this frame, or None if there is no face."""
        if not (frame.face_active and frame.face_present):
            return None
        features = getattr(frame, "features", None)
        count = len(FACE_BLENDSHAPE_NAMES)
        if features is None or len(features) < count:
            return None
        return [float(value) for value in features[-count:]]    # the face scores are the last numbers

    def _update_expressions(self, frame) -> None:
        """Say which expressions are at or above the threshold; move the bars if their window is open."""
        if self._expression_failed:
            return
        try:
            scores = self._expression_scores(frame)
            if scores is None:
                text = "Expression: face detector off" if not frame.face_active else "Expression: no face"
            else:
                detected = detect_expressions(FACE_BLENDSHAPE_NAMES, scores)
                text = "Expression: " + (", ".join(detected) if detected else "none detected")
            self._set_label("expression", self.expression_label, text)
            self._update_expression_window(scores, text)
        except Exception as error:                  # this display must never stop the camera
            self._expression_failed = True
            traceback.print_exc()
            self.log(f"Expression display turned off: {type(error).__name__}: {error}")

    def open_expression_window(self) -> None:
        if not self.session.running:
            messagebox.showinfo("Start the camera first",
                                "Click Start Camera, then open Face Expressions.", parent=self.root)
            return
        if self.expression_window is not None:
            self.expression_window.lift()
            return

        window = tk.Toplevel(self.root)
        window.title("Face Expressions")
        window.resizable(False, False)
        window.protocol("WM_DELETE_WINDOW", self._close_expression_window)
        frame = ttk.Frame(window, padding=12)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text=f"An expression counts as detected when its bar reaches "
                              f"{EXPRESSION_THRESHOLD:.0%} or more.",
                  foreground="#6b7280", wraplength=330).pack(anchor="w")
        self.expression_big = ttk.Label(frame, text="-", font=(FONT, 14, "bold"), wraplength=330,
                                        justify="left")
        self.expression_big.pack(anchor="w", pady=(6, 8))

        grid = ttk.Frame(frame)
        grid.pack(fill="x")
        self._expr_rows = []
        for row, name in enumerate(FACE_BLENDSHAPE_NAMES):
            name_label = ttk.Label(grid, text=name, width=18)
            name_label.grid(row=row, column=0, sticky="w")
            bar = ttk.Progressbar(grid, orient="horizontal", mode="determinate",
                                  maximum=100, length=170)
            bar.grid(row=row, column=1, padx=6, pady=1)
            value_label = ttk.Label(grid, text="0%", width=5)
            value_label.grid(row=row, column=2, sticky="e")
            self._expr_rows.append((name_label, bar, value_label))
        self._expr_state = [None] * len(self._expr_rows)
        self._shown.pop("expression_big", None)
        self.expression_window = window

    def _update_expression_window(self, scores, text: str) -> None:
        if self.expression_window is None:
            return
        for index, (name_label, bar, value_label) in enumerate(self._expr_rows):
            value = int(round(scores[index] * 100)) if scores is not None else 0
            active = scores is not None and scores[index] >= EXPRESSION_THRESHOLD
            if self._expr_state[index] == (value, active):
                continue                                         # nothing changed for this bar
            self._expr_state[index] = (value, active)
            bar["value"] = value
            value_label.configure(text=f"{value}%")
            name_label.configure(foreground=COLORS["ok"] if active else "#111827")
        self._set_label("expression_big", self.expression_big, text.replace("Expression: ", "", 1))

    def _close_expression_window(self) -> None:
        if self.expression_window is not None:
            self.expression_window.destroy()
            self.expression_window = None
            self._expr_rows = []
            self._expr_state = []

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------
    def _add_history_row(self, entry: HistoryEntry) -> None:
        self.history_tree.insert("", 0, values=(entry.time, entry.sign, f"{entry.confidence:.0%}"))
        self._update_counter()

    def _update_counter(self) -> None:
        parts = ", ".join(f"{name}: {count}" for name, count in self.history.counts.most_common())
        text = f"Recognized this session: {self.history.total}"
        self.counter_label.configure(text=text + (f"  ({parts})" if parts else ""))

    def clear_history(self) -> None:
        self.history.clear()
        self.history_tree.delete(*self.history_tree.get_children())
        self._update_counter()
        self.log("History cleared.")

    def export_history(self) -> None:
        if not self.history.entries:
            messagebox.showinfo("Nothing to export", "The history is empty.", parent=self.root)
            return
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Export history", defaultextension=".csv",
            initialfile="fsl_history.csv", filetypes=[("CSV file", "*.csv")])
        if not path:
            return                                   # the user cancelled
        try:
            rows = self.history.export_csv(path)
        except HistoryError as error:
            self.log(f"Export failed: {error}")
            messagebox.showerror("Export failed", str(error), parent=self.root)
            return
        self.log(f"Exported {rows} history rows to {path}")

    # ------------------------------------------------------------------
    # Training and evaluation (background thread)
    # ------------------------------------------------------------------
    def train_model(self) -> None:
        view = self.feature_view
        proceed = messagebox.askyesno(
            "Train a new model",
            "This will:\n"
            "1. rebuild the processed dataset from dataset/raw,\n"
            "2. split it into train / validation / test,\n"
            f"3. train the classifier on the features '{view}' and REPLACE models/fsl_model.pkl.\n\nContinue?",
            parent=self.root)
        if proceed:
            self._start_task("Training", lambda: run_training_job(view), self._training_done)

    def compare_features(self) -> None:
        proceed = messagebox.askyesno(
            "Compare hands only and hands + face",
            "This trains two models on exactly the same data, one with hands only and one with hands + "
            "facial expression, and measures both on the same held-out samples. It needs the processed "
            "dataset (click Train Model first) recorded with the face visible. It does not replace your "
            "saved model.\n\nContinue?", parent=self.root)
        if proceed:
            self._start_task("Feature comparison", run_comparison_job,
                             lambda report: self._show_text_window("Feature comparison", report))

    def _training_done(self, report: str) -> None:
        if self.session.running:                     # use the new model right away
            self.session.reload_model()
            self._refresh_class_list()
            self.log("The new model is now in use.")
        self._show_text_window("Training report", report)

    def evaluate_model(self) -> None:
        if not config.MODEL_PATH.is_file():
            messagebox.showinfo("No trained model",
                                "There is no trained model yet. Click Train Model first.",
                                parent=self.root)
            return
        self._start_task("Evaluation", run_evaluation_job,
                         lambda report: self._show_text_window("Evaluation report", report))

    def _start_task(self, title: str, function: Callable[[], str],
                    on_success: Callable[[str], None]) -> None:
        if self.task is not None:
            messagebox.showinfo("Please wait", "Another task is still running.", parent=self.root)
            return
        self.task = BackgroundTask(title, function)
        self._task_done = on_success
        self.task.start()
        self.log(f"{title} started. The window stays usable; you will be told when it finishes.")
        self._update_buttons()
        self.root.after(POLL_MS, self._poll_task)

    def _poll_task(self) -> None:
        if self.task is None:
            return
        result = self.task.poll()
        if result is None:                           # still running: look again soon
            self.root.after(POLL_MS, self._poll_task)
            return
        title, callback = self.task.name, self._task_done
        self.task, self._task_done = None, None
        self._update_buttons()
        if result.success:
            self.log(f"{title} finished.")
            if callback is not None:
                callback(result.message)
        else:
            self.log(f"{title} FAILED: {result.message}")
            if result.details:
                print(result.details, file=sys.stderr)
            messagebox.showerror(f"{title} failed", result.message, parent=self.root)

    def _show_text_window(self, title: str, text: str) -> None:
        window = tk.Toplevel(self.root)
        window.title(title)
        window.geometry("780x560")
        frame = ttk.Frame(window, padding=10)
        frame.pack(fill="both", expand=True)
        viewer = tk.Text(frame, wrap="none", font=("Consolas", 10))
        y_scroll = ttk.Scrollbar(frame, command=viewer.yview)
        x_scroll = ttk.Scrollbar(frame, orient="horizontal", command=viewer.xview)
        viewer.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        y_scroll.pack(side="right", fill="y")
        x_scroll.pack(side="bottom", fill="x")
        viewer.pack(side="left", fill="both", expand=True)
        viewer.insert("1.0", text)
        viewer.configure(state="disabled")
        ttk.Button(window, text="Close", command=window.destroy).pack(pady=(0, 10))

    # ------------------------------------------------------------------
    # Settings and help
    # ------------------------------------------------------------------
    def open_settings(self) -> None:
        window = tk.Toplevel(self.root)
        window.title("Settings")
        window.resizable(False, False)
        window.transient(self.root)
        frame = ttk.Frame(window, padding=16)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Confidence threshold").grid(row=0, column=0, sticky="w")
        threshold_var = tk.DoubleVar(value=round(self.threshold * 100))
        value_label = ttk.Label(frame, text=f"{self.threshold:.0%}", width=5)
        ttk.Scale(frame, from_=0, to=100, orient="horizontal", length=220, variable=threshold_var,
                  command=lambda v: value_label.configure(text=f"{float(v):.0f}%")
                  ).grid(row=0, column=1, padx=8)
        value_label.grid(row=0, column=2)
        ttk.Label(frame, text="Below it, the sign is shown as 'Uncertain'.", foreground="#6b7280"
                  ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 10))

        ttk.Label(frame, text="Smoothing (frames)").grid(row=2, column=0, sticky="w")
        smoothing_var = tk.StringVar(value=str(self.smoothing))
        ttk.Spinbox(frame, from_=1, to=30, textvariable=smoothing_var, width=6).grid(row=2, column=1, sticky="w", padx=8)
        ttk.Label(frame, text="1 = off. Higher = steadier but slower to react.", foreground="#6b7280"
                  ).grid(row=3, column=0, columnspan=3, sticky="w", pady=(0, 10))

        ttk.Label(frame, text="Camera index").grid(row=4, column=0, sticky="w")
        camera_var = tk.StringVar(value=str(self.camera_index))
        ttk.Spinbox(frame, from_=0, to=9, textvariable=camera_var, width=6).grid(row=4, column=1, sticky="w", padx=8)
        ttk.Label(frame, text="Used the next time you click Start Camera.", foreground="#6b7280"
                  ).grid(row=5, column=0, columnspan=3, sticky="w", pady=(0, 10))

        ttk.Label(frame, text="Features for training").grid(row=6, column=0, sticky="w")
        view_var = tk.StringVar(value=self.feature_view)
        ttk.Combobox(frame, textvariable=view_var, values=list(FEATURE_VIEWS), state="readonly",
                     width=12).grid(row=6, column=1, sticky="w", padx=8)
        ttk.Label(frame, text="hands = baseline; hands_face adds facial expression (needs the face model).",
                  foreground="#6b7280").grid(row=7, column=0, columnspan=3, sticky="w", pady=(0, 12))

        buttons = ttk.Frame(frame)
        buttons.grid(row=8, column=0, columnspan=3, sticky="e")
        ttk.Button(buttons, text="Apply", command=lambda: self._apply_settings(
            window, threshold_var.get(), smoothing_var.get(), camera_var.get(), view_var.get())).pack(side="left", padx=4)
        ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="left")

    def _apply_settings(self, window: tk.Toplevel, threshold_percent, smoothing, camera_index,
                        feature_view: Optional[str] = None) -> None:
        try:
            threshold, frames, index = parse_settings(threshold_percent, smoothing, camera_index)
            view = self.feature_view if feature_view is None else parse_feature_view(feature_view)
        except ValueError as error:
            messagebox.showerror("Invalid settings", str(error), parent=window)
            return
        self.threshold, self.smoothing, self.feature_view = threshold, frames, view
        self.session.set_threshold(threshold)
        self.session.set_smoothing(frames)
        if index != self.camera_index:
            self.camera_index = index
            self.log(f"Camera index set to {index}; it is used the next time the camera starts.")
        self.log(f"Settings applied: threshold {threshold:.0%}, smoothing {frames} frame(s), "
                 f"training features '{view}' (used the next time you train).")
        window.destroy()

    def open_help(self) -> None:
        self._show_text_window("Help / About", HELP_TEXT)

    # ------------------------------------------------------------------
    # Recording data from the app
    # ------------------------------------------------------------------
    def open_record_window(self) -> None:
        if not self.session.running:
            messagebox.showinfo("Start the camera first",
                                "Click Start Camera, then open Record Data.", parent=self.root)
            return
        if self.record_window is not None:
            self.record_window.lift()
            return
        agreed = messagebox.askokcancel(
            "Participant consent",
            "Before you record:\n\n"
            "- the participant must have given consent\n"
            "- use an anonymous code (P01, P02, ...), never a real name\n"
            "- only numbers are saved: hand landmarks and facial-expression scores (no images or video)\n"
            "- the consent form must mention the facial-expression numbers\n\nContinue?",
            parent=self.root)
        if not agreed:
            return
        if config.RECORD_FACE:                       # recordings include the face numbers
            try:
                self.session.enable_face_recording(True)
            except SessionError as error:
                self.log(f"Cannot record the face numbers: {error}")
                messagebox.showerror("Face model missing", f"{error}\n\nTo record hands only, set "
                                     "RECORD_FACE = False in src/config.py.", parent=self.root)
                return

        window = tk.Toplevel(self.root)
        window.title("Record Data")
        window.resizable(False, False)
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", self._close_record_window)
        frame = ttk.Frame(window, padding=14)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Participant ID (anonymous code)").grid(row=0, column=0, sticky="w")
        self.participant_var = tk.StringVar(value="P01")
        self.participant_entry = ttk.Entry(frame, textvariable=self.participant_var, width=18)
        self.participant_entry.grid(row=0, column=1, padx=8, pady=3)

        ttk.Label(frame, text="Sign to record").grid(row=1, column=0, sticky="w")
        self.class_var = tk.StringVar(value=self.session.class_names[0])
        self.class_box = ttk.Combobox(frame, textvariable=self.class_var, state="readonly",
                                      values=self.session.class_names, width=16)
        self.class_box.grid(row=1, column=1, padx=8, pady=3)

        ttk.Label(frame, wraplength=360, justify="left", foreground="#374151",
                  text="A take is one short recording of ONE sign. Click Start take, get your "
                       "hand ready during the countdown and hold the sign. Frames without a hand "
                       "are never saved. Use the same hand for every take.",
                  ).grid(row=2, column=0, columnspan=2, sticky="w", pady=8)

        buttons = ttk.Frame(frame)
        buttons.grid(row=3, column=0, columnspan=2, sticky="w")
        self.take_button = ttk.Button(buttons, text="Start take", command=self._toggle_take, width=16)
        self.take_button.pack(side="left")
        self.undo_button = ttk.Button(buttons, text="Undo last take", command=self._undo_take, width=16)
        self.undo_button.pack(side="left", padx=6)
        ttk.Button(buttons, text="Close", command=self._close_record_window).pack(side="left")

        self.record_status = ttk.Label(frame, text="", wraplength=360, justify="left")
        self.record_status.grid(row=4, column=0, columnspan=2, sticky="w", pady=(10, 0))
        self.record_window = window
        self._refresh_record_status()

    def _toggle_take(self) -> None:
        if self.collector is None:                   # first take: create the session from the ID
            try:
                self.collector = start_data_collection(self.participant_var.get())
            except CollectionError as error:
                messagebox.showerror("Invalid participant ID", str(error), parent=self.record_window)
                return
            self.participant_entry.configure(state="disabled")
            session = self.collector.session
            self.log(f"Recording session started: participant {session.participant_id}, "
                     f"session {session.session_id}.")

        collector = self.collector
        if collector.state == Collector.IDLE:        # the class can only change between takes
            names = collector.session.class_names
            try:
                collector.change_class(index=names.index(self.class_var.get()))
            except ValueError:
                messagebox.showerror("Unknown sign", "Choose a sign from the list.", parent=self.record_window)
                return
        collector.toggle_recording(time.monotonic())
        self._refresh_record_status()

    def _undo_take(self) -> None:
        if self.collector is not None:
            self.collector.undo()
            self._refresh_record_status()

    def _refresh_record_status(self) -> None:
        if self.record_window is None:
            return
        collector = self.collector
        if collector is None:
            text, button_text, idle = "Ready. Choose a sign and click Start take.", "Start take", True
        else:
            session = collector.session
            if collector.state == Collector.COUNTDOWN:
                text = f"Get ready: {collector.seconds_left(time.monotonic()):.1f} s"
                button_text, idle = "Cancel", False
            elif collector.state == Collector.RECORDING:
                text = (f"RECORDING '{session.current_class}': "
                        f"{session.take_sample_count}/{collector.max_take_samples} samples")
                button_text, idle = "Stop and save", False
            else:
                text = (f"{collector.message}\nSaved this session: {session.session_saved_total} | "
                        f"'{session.current_class}' total: {session.class_total(session.current_class)}")
                button_text, idle = "Start take", True
        if self._last_face_present is not None:
            text += "\nFace: " + ("detected" if self._last_face_present else "NOT detected (a sample is still saved, without face numbers)")
        self.record_status.configure(text=text)
        self.take_button.configure(text=button_text)
        self.class_box.configure(state="readonly" if idle else "disabled")
        self.undo_button.configure(state="normal" if idle else "disabled")

    def _close_record_window(self) -> None:
        if self.collector is not None:
            self.collector.stop_recording()          # never lose a take in progress
            session = self.collector.session
            self.log(f"Recording session ended: {session.session_saved_total} samples saved "
                     f"for participant {session.participant_id}.")
            self.collector = None
        if self.record_window is not None:
            self.record_window.destroy()
            self.record_window = None
            # The face detector stays on after recording, so the status line keeps
            # showing "Face detected" (it is turned on in start_camera).

    # ------------------------------------------------------------------
    def on_close(self) -> None:
        """Release the camera before the window closes."""
        if self.task is not None:
            if not messagebox.askokcancel("Task running", "Training/evaluation is still running. "
                                          "Close anyway?", parent=self.root):
                return
        self.stop_camera()
        self.root.destroy()


def main() -> int:
    try:
        root = tk.Tk()
    except tk.TclError as error:
        print(f"[ERROR] Cannot open a window: {error}\n"
              "On a computer without a display (for example over SSH) the GUI cannot run.")
        return 1
    FSLApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
