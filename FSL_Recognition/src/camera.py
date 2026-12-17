"""Webcam handling for the FSL Recognition project.

This module only deals with getting frames from a camera. It knows nothing
about hands, features, or machine learning, so it can be reused by the data
collector, the real-time predictor, and the Tkinter app.

Run a webcam test from the project root:
    python -m src.camera
"""

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

from src import config


class CameraError(Exception):
    """Raised when the camera cannot be opened or stops working."""


class Camera:
    """A small, safe wrapper around cv2.VideoCapture.

    Usage:
        with Camera() as cam:
            ok, frame = cam.read()

    The `source` can be a camera index (0, 1, ...) or the path to a video file.
    Video files are handy for testing on a computer without a webcam.
    """

    def __init__(
        self,
        source: Union[int, str] = config.CAMERA_INDEX,
        width: int = config.FRAME_WIDTH,
        height: int = config.FRAME_HEIGHT,
        mirror: bool = config.MIRROR_PREVIEW,
        backend: Optional[int] = None,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.mirror = mirror
        self.backend = backend  # e.g. cv2.CAP_DSHOW on Windows; None = automatic
        self._capture: Optional[cv2.VideoCapture] = None
        # Frame read during the warm-up check in open(); handed out by the first read().
        self._warmup_frame: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Opening and closing
    # ------------------------------------------------------------------
    @property
    def is_open(self) -> bool:
        """True if the camera is currently open and usable."""
        return self._capture is not None and self._capture.isOpened()

    def open(self) -> None:
        """Open the camera, or raise CameraError with a helpful message."""
        if self.is_open:
            return  # already open, nothing to do

        capture = self._create_capture()
        if not capture.isOpened():
            capture.release()
            raise CameraError(self._not_opened_message())

        # Only ask the camera for a size when it is a real webcam.
        if isinstance(self.source, int):
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        # Some cameras report "open" but never deliver frames (for example when
        # another app is using them). Try a few reads to confirm it really works.
        # Webcams can be slow to start, so wait up to a few seconds.
        # (Video files answer immediately, so they never wait.)
        warmup_frame = self._read_warmup_frame(capture, config.CAMERA_WARMUP_SECONDS)
        if warmup_frame is None:
            capture.release()
            raise CameraError(
                f"The camera ({self.source!r}) opened but did not deliver any "
                f"frames within {config.CAMERA_WARMUP_SECONDS:.0f} seconds. Close other apps that may be using it (Zoom, Teams, "
                "browser tabs) and try again."
            )

        self._capture = capture
        self._warmup_frame = warmup_frame

    def release(self) -> None:
        """Release the camera so other programs can use it. Safe to call twice."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._warmup_frame = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()

    # ------------------------------------------------------------------
    # Reading frames
    # ------------------------------------------------------------------
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read one BGR frame.

        Returns (True, frame) on success. Returns (False, None) if the camera
        is closed, disconnected, or a video file has ended.
        """
        if not self.is_open:
            return False, None

        if self._warmup_frame is not None:
            success, frame = True, self._warmup_frame
            self._warmup_frame = None
        else:
            success, frame = self._capture.read()
        if not success or frame is None:
            return False, None

        if self.mirror:
            frame = cv2.flip(frame, 1)  # 1 = flip around the vertical axis
        return True, frame

    def get_frame_size(self) -> Tuple[int, int]:
        """Return the (width, height) the camera is really using."""
        if not self.is_open:
            raise CameraError("Camera is not open.")
        actual_width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return actual_width, actual_height

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _create_capture(self) -> cv2.VideoCapture:
        """Create the VideoCapture, validating video-file paths first."""
        if isinstance(self.source, str):
            if not Path(self.source).is_file():
                raise CameraError(f"Video file not found: {self.source}")
        if self.backend is not None:
            return cv2.VideoCapture(self.source, self.backend)
        return cv2.VideoCapture(self.source)

    @staticmethod
    def _read_warmup_frame(capture: cv2.VideoCapture, timeout_seconds: float) -> Optional[np.ndarray]:
        """Keep trying to read a frame for up to `timeout_seconds`.

        Webcams often need a moment to warm up. Returns the first good frame,
        or None if the camera never delivers one in time.
        """
        deadline = time.perf_counter() + timeout_seconds
        while time.perf_counter() < deadline:
            success, frame = capture.read()
            if success and frame is not None:
                return frame
            time.sleep(0.1)
        return None

    def _not_opened_message(self) -> str:
        if isinstance(self.source, str):
            return f"Could not open the video file: {self.source}"
        return (
            f"Could not open camera index {self.source}. Things to check:\n"
            "  - Is a webcam connected and enabled?\n"
            "  - Is another app using it (Zoom, Teams, browser)?\n"
            "  - Does the OS allow camera access for your terminal/IDE "
            "(Windows: Settings > Privacy > Camera; macOS: System Settings > "
            "Privacy & Security > Camera)?\n"
            "  - Try another index, e.g. python -m src.camera --index 1\n"
            "  - Run python -m src.camera --list to see which indexes work."
        )


def find_available_cameras(max_index: int = 5) -> List[int]:
    """Return the camera indexes (0..max_index-1) that can be opened."""
    available = []
    for index in range(max_index):
        capture = cv2.VideoCapture(index)
        if capture.isOpened():
            available.append(index)
        capture.release()
    return available


# ----------------------------------------------------------------------
# Stand-alone webcam test
# ----------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Webcam test for the FSL project.")
    parser.add_argument("--index", type=int, default=config.CAMERA_INDEX,
                        help="camera index to open (default: %(default)s)")
    parser.add_argument("--source", type=str, default=None,
                        help="path to a video file to use instead of a webcam")
    parser.add_argument("--width", type=int, default=config.FRAME_WIDTH)
    parser.add_argument("--height", type=int, default=config.FRAME_HEIGHT)
    parser.add_argument("--list", action="store_true",
                        help="list working camera indexes and exit")
    parser.add_argument("--no-display", action="store_true",
                        help="do not open a window; just read frames and print stats")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="stop after this many frames (0 = run until you quit)")
    return parser.parse_args()


def run_camera_test(args: argparse.Namespace) -> int:
    """Open the camera, show the preview with FPS, and exit cleanly.

    Returns 0 on success and 1 on failure (used as the process exit code).
    """
    if args.list:
        found = find_available_cameras()
        print(f"Working camera indexes: {found if found else 'none found'}")
        return 0 if found else 1

    source = args.source if args.source else args.index
    # Mirroring only makes sense for a live webcam, not a recorded file.
    camera = Camera(source=source, width=args.width, height=args.height,
                    mirror=isinstance(source, int))

    try:
        camera.open()
    except CameraError as error:
        print(f"[ERROR] {error}")
        return 1

    try:
        actual_w, actual_h = camera.get_frame_size()
        print(f"Camera opened: source={source!r}, frame size={actual_w}x{actual_h}")
        if not args.no_display:
            print("Showing preview. Press 'q' or ESC in the window to quit.")

        frames_read = 0
        start_time = time.perf_counter()
        fps = 0.0
        last_tick = start_time

        while True:
            success, frame = camera.read()
            if not success:
                print("Stopped: no more frames (camera disconnected or video ended).")
                break
            frames_read += 1

            # Smooth FPS estimate so the number does not jump around.
            now = time.perf_counter()
            instant_fps = 1.0 / max(now - last_tick, 1e-6)
            fps = instant_fps if fps == 0.0 else 0.9 * fps + 0.1 * instant_fps
            last_tick = now

            if not args.no_display:
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                try:
                    cv2.imshow("FSL Camera Test (q / ESC to quit)", frame)
                except cv2.error:
                    print("[ERROR] OpenCV cannot open a window. If you installed "
                          "'opencv-python-headless', uninstall it and install "
                          "'opencv-python' instead. Or use --no-display.")
                    return 1
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # 27 is the ESC key
                    break

            if args.max_frames and frames_read >= args.max_frames:
                break

        elapsed = time.perf_counter() - start_time
        average_fps = frames_read / elapsed if elapsed > 0 else 0.0
        print(f"Read {frames_read} frames in {elapsed:.2f}s (average {average_fps:.1f} FPS).")
        return 0 if frames_read > 0 else 1
    finally:
        # Always release the camera and close windows, even after an error.
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(run_camera_test(_parse_args()))
