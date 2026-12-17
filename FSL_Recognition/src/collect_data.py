"""Data collection for the FSL Recognition project (Stage 5).

Records labelled samples from the webcam into CSV files: hand landmarks and, since
Stage 11, facial-expression scores. ONLY NUMBERS ARE SAVED: no images, no video, no
face pictures. (The face numbers are 24 scores such as "eyebrows raised" or "jaw open".)

Start it from the project root:
    python -m src.collect_data --participant P01

How it works:
  * Pick the sign (class) you will record, then press SPACE.
  * After a short countdown the program records a "take": a short series of
    samples, kept in time order. The take stops when you press SPACE again or
    when it reaches the maximum length.
  * Frames where no hand is visible are never saved. A frame with a hand but no
    visible face IS saved; its face numbers are zero and face_present is 0.
  * Every row holds the full feature vector (hands + face), so one recording can
    train both a hands-only and a hands+face model. The face model is needed:
    python -m src.face_detection --download   (use --no-face to record hands only)
  * Samples go to  dataset/raw/<class>/<participant>_<session>.csv

Keys:   SPACE start/stop a take   n / p next / previous class
        1-9 jump to a class       u undo the last take
        q or ESC quit (a take in progress is saved first)

Why takes? Neighbouring frames of one take look almost identical. Later, when we
split data into training and test sets, we must keep every take (and every
participant) entirely on one side. Otherwise the test score is inflated. The
CSV stores participant_id, session_id and take_id so we can do that correctly.

PRIVACY: use an anonymous participant code such as P01, never a real name, and
get the participant's consent before recording.
"""

import argparse
import csv
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from src import config
from src.camera import Camera, CameraError
from src.feature_extraction import (
    FEATURE_SET_VERSION,
    extract_full_features,
    get_feature_names,
    validate_feature_vector,
)
from src.face_detection import FaceDetectionError, FaceDetector
from src.hand_detection import HandDetectionError, HandDetector, draw_hands

# The first columns identify where each row came from; the rest are the features.
META_COLUMNS = ["participant_id", "session_id", "class_name",
                "take_id", "frame_index", "feature_set_version"]
CSV_HEADER = META_COLUMNS + get_feature_names()

_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


class CollectionError(Exception):
    """Raised for problems with IDs, class names, or the CSV files."""


def validate_id(value: str, what: str) -> str:
    """Accept only simple IDs (letters, digits, - and _). Safe for file names."""
    if not isinstance(value, str) or not _ID_PATTERN.match(value):
        raise CollectionError(
            f"Invalid {what} {value!r}. Use 1-32 letters, digits, '-' or '_' (no spaces)."
        )
    return value


# ----------------------------------------------------------------------
# Part 1: storing samples (no camera, no window)
# ----------------------------------------------------------------------
class CollectionSession:
    """Owns the CSV files for one participant and one session.

    Samples of a take are kept in memory and written to disk only when the take
    ends, so a crash can never leave a half-written take in the CSV.
    """

    def __init__(self, participant_id: str, session_id: Optional[str] = None,
                 class_names: Optional[List[str]] = None,
                 raw_dir: Optional[Path] = None) -> None:
        self.participant_id = validate_id(participant_id, "participant ID")
        if session_id is None:
            session_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.session_id = validate_id(session_id, "session ID")

        # Read the defaults when the session is created (not when the file is
        # loaded), so changes to config.py are always picked up.
        self.class_names = list(class_names if class_names is not None else config.CLASS_NAMES)
        self.raw_dir = Path(raw_dir if raw_dir is not None else config.RAW_DIR)

        if not self.class_names:
            raise CollectionError("No classes are defined. Add names to CLASS_NAMES in src/config.py.")
        if len(set(self.class_names)) != len(self.class_names):
            raise CollectionError("CLASS_NAMES contains duplicates.")
        for name in self.class_names:
            validate_id(name, "class name")
            (self.raw_dir / name).mkdir(parents=True, exist_ok=True)

        self.class_index = 0
        self._take_rows: List[np.ndarray] = []
        self._take_id: Optional[int] = None
        self._take_class: Optional[str] = None
        self._finished_takes: List[Tuple[str, int, int]] = []   # (class, take_id, n_samples)
        self.session_saved_total = 0
        self._class_totals: Dict[str, int] = {n: self._count_class_rows(n) for n in self.class_names}
        self._next_take_id = self._find_last_take_id() + 1

    # -- information ---------------------------------------------------
    @property
    def current_class(self) -> str:
        return self.class_names[self.class_index]

    @property
    def take_active(self) -> bool:
        return self._take_id is not None

    @property
    def take_sample_count(self) -> int:
        return len(self._take_rows)

    def class_total(self, class_name: str) -> int:
        """Samples saved for a class by ALL participants and sessions."""
        return self._class_totals[class_name]

    def csv_path(self, class_name: str) -> Path:
        return self.raw_dir / class_name / f"{self.participant_id}_{self.session_id}.csv"

    # -- choosing the class -------------------------------------------
    def set_class(self, index: int) -> None:
        if self.take_active:
            raise CollectionError("Finish the current take before changing class.")
        if not 0 <= index < len(self.class_names):
            raise CollectionError(f"Class index {index} is out of range.")
        self.class_index = index

    # -- recording a take ---------------------------------------------
    def begin_take(self) -> None:
        if self.take_active:
            raise CollectionError("A take is already in progress.")
        self._take_id = self._next_take_id
        self._next_take_id += 1
        self._take_class = self.current_class
        self._take_rows = []

    def add_sample(self, features: np.ndarray) -> bool:
        """Add one feature vector to the take. Returns False if no hand is present."""
        if not self.take_active:
            raise CollectionError("Call begin_take() first.")
        validate_feature_vector(features)       # rejects wrong size / NaN / infinity
        if not features[:2].any():              # both "present" flags are 0 -> no hand
            return False
        self._take_rows.append(np.array(features, dtype=np.float32))
        return True

    def end_take(self) -> int:
        """Write the take to the CSV. Returns the number of samples saved."""
        if not self.take_active:
            return 0
        rows, take_id, class_name = self._take_rows, self._take_id, self._take_class
        self._take_rows, self._take_id, self._take_class = [], None, None
        if not rows:
            return 0                            # nothing worth saving

        path = self.csv_path(class_name)
        self._ensure_header(path)
        with open(path, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            for frame_index, vector in enumerate(rows):
                meta = [self.participant_id, self.session_id, class_name,
                        take_id, frame_index, FEATURE_SET_VERSION]
                writer.writerow(meta + [f"{value:.6f}" for value in vector])

        self._finished_takes.append((class_name, take_id, len(rows)))
        self.session_saved_total += len(rows)
        self._class_totals[class_name] += len(rows)
        return len(rows)

    def undo_last_take(self) -> Optional[Tuple[str, int, int]]:
        """Delete the most recent saved take of this session.

        Returns (class_name, take_id, n_samples) or None if there is nothing to undo.
        """
        if self.take_active:
            raise CollectionError("Finish the current take before undoing.")
        if not self._finished_takes:
            return None
        class_name, take_id, count = self._finished_takes.pop()
        path = self.csv_path(class_name)
        # Read everything as text so the other rows are written back unchanged.
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        remaining = table[table["take_id"] != str(take_id)]
        if remaining.empty:
            path.unlink()
        else:
            remaining.to_csv(path, index=False, lineterminator="\r\n")
        self.session_saved_total -= count
        self._class_totals[class_name] -= count
        return class_name, take_id, count

    # -- internal helpers ---------------------------------------------
    def _ensure_header(self, path: Path) -> None:
        """Create the file with a header, or check an existing file's header."""
        if not path.is_file() or path.stat().st_size == 0:
            with open(path, "w", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow(CSV_HEADER)
            return
        with open(path, "r", newline="", encoding="utf-8") as file:
            existing = next(csv.reader(file), [])
        if existing != CSV_HEADER:
            raise CollectionError(
                f"{path.name} has different columns than the current feature set "
                f"({FEATURE_SET_VERSION}). Use a new --session ID, or move the old file away."
            )

    def _count_class_rows(self, class_name: str) -> int:
        total = 0
        for path in (self.raw_dir / class_name).glob("*.csv"):
            with open(path, "r", encoding="utf-8") as file:
                total += max(sum(1 for _ in file) - 1, 0)    # minus the header line
        return total

    def _find_last_take_id(self) -> int:
        """Highest take_id already used by this participant+session (0 if none)."""
        last = 0
        for name in self.class_names:
            path = self.csv_path(name)
            if path.is_file() and path.stat().st_size > 0:
                try:
                    ids = pd.read_csv(path, usecols=["take_id"])["take_id"]
                except (ValueError, pd.errors.ParserError) as error:
                    raise CollectionError(f"Cannot read {path.name}: {error}") from error
                if len(ids):
                    last = max(last, int(ids.max()))
        return last


# ----------------------------------------------------------------------
# Part 2: the recording logic (no camera, no window)
# ----------------------------------------------------------------------
class Collector:
    """Decides what to do with each frame: wait, count down, or record.

    States: idle -> countdown -> recording -> idle.
    The time is passed in by the caller, which makes this class easy to test.
    """

    IDLE, COUNTDOWN, RECORDING = "idle", "countdown", "recording"

    def __init__(self, session: CollectionSession,
                 countdown_seconds: float = config.COLLECT_COUNTDOWN_SECONDS,
                 every_n_frames: int = config.COLLECT_EVERY_N_FRAMES,
                 max_take_samples: int = config.COLLECT_MAX_TAKE_SAMPLES) -> None:
        if countdown_seconds < 0 or every_n_frames < 1 or max_take_samples < 1:
            raise ValueError("countdown must be >= 0; every_n_frames and max_take_samples >= 1.")
        self.session = session
        self.countdown_seconds = countdown_seconds
        self.every_n_frames = every_n_frames
        self.max_take_samples = max_take_samples
        self.state = self.IDLE
        self.message = "Press SPACE to start recording."
        self.skipped_no_hand = 0
        self._countdown_ends_at = 0.0
        self._frames_seen = 0

    def toggle_recording(self, now: float) -> None:
        """SPACE: start (with countdown), cancel the countdown, or stop and save."""
        if self.state == self.IDLE:
            if self.countdown_seconds == 0:
                self._start_take()
            else:
                self.state = self.COUNTDOWN
                self._countdown_ends_at = now + self.countdown_seconds
                self.message = "Get ready..."
        elif self.state == self.COUNTDOWN:
            self.state = self.IDLE
            self.message = "Countdown cancelled."
        else:
            self.stop_recording()

    def process_frame(self, features: np.ndarray, now: float) -> None:
        """Call once per camera frame with that frame's feature vector."""
        if self.state == self.COUNTDOWN and now >= self._countdown_ends_at:
            self._start_take()
        if self.state != self.RECORDING:
            return

        frame_number = self._frames_seen
        self._frames_seen += 1
        if frame_number % self.every_n_frames != 0:
            return                                   # skip: keep only every Nth frame

        if self.session.add_sample(features):
            if self.session.take_sample_count >= self.max_take_samples:
                self.stop_recording()
        else:
            self.skipped_no_hand += 1                # no-hand protection: nothing saved

    def stop_recording(self) -> None:
        """Save the take in progress (if any) and go back to idle."""
        if self.state != self.RECORDING:
            return
        saved = self.session.end_take()
        self.state = self.IDLE
        if saved:
            self.message = f"Saved a take of {saved} samples. Press SPACE for another."
        else:
            self.message = "Nothing saved: no hand was seen during that take."

    def change_class(self, step: Optional[int] = None, index: Optional[int] = None) -> bool:
        """Move to another class by `step` (+1/-1) or jump to `index`."""
        if self.state != self.IDLE:
            self.message = "Stop recording before changing class."
            return False
        count = len(self.session.class_names)
        target = (self.session.class_index + step) % count if step is not None else index
        if target is None or not 0 <= target < count:
            return False
        self.session.set_class(target)
        self.message = f"Class: {self.session.current_class}"
        return True

    def undo(self) -> None:
        if self.state != self.IDLE:
            self.message = "Stop recording before undoing."
            return
        result = self.session.undo_last_take()
        self.message = ("Nothing to undo." if result is None
                        else f"Undid take {result[1]} ({result[0]}, {result[2]} samples).")

    def seconds_left(self, now: float) -> float:
        return max(0.0, self._countdown_ends_at - now)

    def _start_take(self) -> None:
        self.session.begin_take()
        self.state = self.RECORDING
        self._frames_seen = 0
        self.skipped_no_hand = 0
        self.message = "Recording..."


# ----------------------------------------------------------------------
# Part 3: the OpenCV window
# ----------------------------------------------------------------------
def _put_text(frame: np.ndarray, text: str, y: int, color=(255, 255, 255), scale: float = 0.6) -> None:
    """Text with a dark outline so it is readable on any background."""
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def _draw_overlay(frame: np.ndarray, collector: Collector, hand_visible: bool, now: float,
                  face_visible: Optional[bool] = None) -> None:
    session = collector.session
    index, total = session.class_index + 1, len(session.class_names)
    _put_text(frame, f"SIGN: {session.current_class.upper()}  ({index}/{total})", 32,
              (0, 255, 255), 0.9)
    _put_text(frame, f"Participant {session.participant_id} | Session {session.session_id}", 58)

    if collector.state == Collector.COUNTDOWN:
        _put_text(frame, f"GET READY: {collector.seconds_left(now):.1f}", 92, (0, 165, 255), 0.8)
    elif collector.state == Collector.RECORDING:
        _put_text(frame, f"RECORDING  {session.take_sample_count}/{collector.max_take_samples}",
                  92, (0, 0, 255), 0.8)
        if not hand_visible:
            _put_text(frame, "NO HAND - frames are not saved", 120, (0, 0, 255), 0.7)
    else:
        status = "Hand detected" if hand_visible else "No hand detected"
        _put_text(frame, f"READY | {status}", 92, (0, 255, 0) if hand_visible else (200, 200, 200), 0.7)

    if face_visible is not None:                        # None = face numbers are not being recorded
        _put_text(frame, "Face: detected" if face_visible else "Face: NOT detected (saved without face)",
                  148, (0, 255, 0) if face_visible else (0, 165, 255), 0.55)

    height = frame.shape[0]
    _put_text(frame, f"Saved this session: {session.session_saved_total} | "
                     f"'{session.current_class}' total: {session.class_total(session.current_class)}",
              height - 62)
    _put_text(frame, collector.message, height - 38, (0, 255, 255))
    _put_text(frame, "SPACE rec/stop | n/p class | 1-9 jump | u undo | q quit", height - 12,
              (200, 200, 200), 0.5)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect FSL hand-landmark data.")
    parser.add_argument("--participant", required=True,
                        help="anonymous participant code, e.g. P01 (never a real name)")
    parser.add_argument("--session", default=None,
                        help="session ID (default: current date and time)")
    parser.add_argument("--index", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--source", default=None,
                        help="video file instead of a webcam (for testing only)")
    parser.add_argument("--countdown", type=float, default=config.COLLECT_COUNTDOWN_SECONDS)
    parser.add_argument("--every-n", type=int, default=config.COLLECT_EVERY_N_FRAMES,
                        help="keep 1 of every N frames")
    parser.add_argument("--no-face", action="store_true",
                        help="do not record face numbers (face_present stays 0; no hands+face model possible)")
    parser.add_argument("--max-take", type=int, default=config.COLLECT_MAX_TAKE_SAMPLES,
                        help="samples per take before it stops by itself")
    return parser.parse_args()


def run_collection(args: argparse.Namespace) -> int:
    """Run the collection window. Returns 0 on success and 1 on failure."""
    print("Reminder: get the participant's consent first (the consent form must mention the "
          "facial-expression numbers). Only numbers are saved: no images or video.")
    try:
        session = CollectionSession(args.participant, args.session)
        collector = Collector(session, args.countdown, args.every_n, args.max_take)
    except (CollectionError, ValueError) as error:
        print(f"[ERROR] {error}")
        return 1

    source = args.source if args.source else args.index
    mirrored = isinstance(source, int)
    try:
        detector = HandDetector(input_is_mirrored=mirrored)
    except HandDetectionError as error:
        print(f"[ERROR] {error}")
        return 1
    face_detector = None
    if config.RECORD_FACE and not getattr(args, "no_face", False):
        try:
            face_detector = FaceDetector(input_is_mirrored=mirrored)
        except FaceDetectionError as error:
            detector.close()
            print(f"[ERROR] {error}\n(To record hands only, add --no-face.)")
            return 1
    else:
        print("NOTE: face numbers are NOT being recorded (face_present will be 0 in every row). "
              "A hands+face model cannot be trained from this data.")
    camera = Camera(source=source, mirror=mirrored)
    try:
        camera.open()
    except CameraError as error:
        detector.close()
        if face_detector is not None:
            face_detector.close()
        print(f"[ERROR] {error}")
        return 1

    print(f"Participant {session.participant_id}, session {session.session_id}. "
          f"Classes: {', '.join(session.class_names)}")
    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Camera stopped delivering frames.")
                break

            hands = detector.detect(frame)
            face = face_detector.detect(frame) if face_detector is not None else None
            features = extract_full_features(hands, face)
            now = time.monotonic()
            collector.process_frame(features, now)

            draw_hands(frame, hands)
            _draw_overlay(frame, collector, bool(features[:2].any()), now,
                          None if face_detector is None else face is not None)
            try:
                cv2.imshow("FSL Data Collection", frame)
            except cv2.error:
                print("[ERROR] OpenCV cannot open a window (is opencv-python-headless installed?).")
                return 1

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                collector.toggle_recording(now)
            elif key == ord("n"):
                collector.change_class(step=1)
            elif key == ord("p"):
                collector.change_class(step=-1)
            elif ord("1") <= key <= ord("9"):
                collector.change_class(index=key - ord("1"))
            elif key == ord("u"):
                collector.undo()
    finally:
        collector.stop_recording()          # never lose a take in progress
        camera.release()
        detector.close()
        if face_detector is not None:
            face_detector.close()
        cv2.destroyAllWindows()

    print(f"Done. Saved {session.session_saved_total} samples this session.")
    for name in session.class_names:
        print(f"  {name}: {session.class_total(name)} samples in total (all sessions)")
    return 0


if __name__ == "__main__":
    sys.exit(run_collection(_parse_args()))
