"""Hand landmark detection for the FSL Recognition project (Stage 3).

This module finds hands in a camera frame and returns the 21 landmark points
of each hand. It does NOT build features or predict signs; that comes later.

It uses the MediaPipe *Tasks* API (HandLandmarker). Newer MediaPipe versions
removed the old `mp.solutions.hands` API, so the old tutorials will not work.
The Tasks API needs a model file. Download it once with:

    python -m src.hand_detection --download

Then test the detector on your webcam:

    python -m src.hand_detection

About Left/Right labels: MediaPipe labels a hand by how it LOOKS in the image.
Our camera preview is mirrored (like a mirror), and a mirror reverses hands: your
real right hand looks like a left hand. So with a mirrored frame the raw label is
the opposite of the signer's real hand (confirmed on MediaPipe 1.2.3 with a real
webcam). HandDetector fixes this by swapping the label when `input_is_mirrored`
is True, so "Right" always means the signer's real right hand.
"""

import argparse
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from src import config
from src.camera import Camera, CameraError

NUM_LANDMARKS = 21  # MediaPipe always returns 21 points per hand

# Pairs of landmark indexes that are joined by a line when drawing the skeleton.
# Index 0 is the wrist; 4, 8, 12, 16, 20 are the fingertips.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index finger
    (9, 10), (10, 11), (11, 12),               # middle finger
    (13, 14), (14, 15), (15, 16),              # ring finger
    (17, 18), (18, 19), (19, 20),              # pinky
    (5, 9), (9, 13), (13, 17), (0, 17),        # palm
)

# Drawing colors in BGR order (OpenCV uses BGR, not RGB).
HAND_COLORS = {"Left": (255, 140, 0), "Right": (0, 200, 0)}
DEFAULT_COLOR = (0, 200, 255)


class HandDetectionError(Exception):
    """Raised when the hand detector cannot be created or used."""


@dataclass
class DetectedHand:
    """One detected hand.

    Attributes:
        handedness: "Left" or "Right" (the signer's real hand, after the mirror fix).
        score: MediaPipe's confidence (0-1) that the handedness label is right.
        landmarks: array of shape (21, 3). x and y are fractions of the image
            width/height (0-1); z is relative depth (smaller = closer to camera).
        world_landmarks: array of shape (21, 3) in meters, with the origin near
            the hand's center. This is not affected by where the hand is in the
            frame, which will be useful for feature extraction (Stage 4).
    """

    handedness: str
    score: float
    landmarks: np.ndarray
    world_landmarks: np.ndarray

    @property
    def wrist_x(self) -> float:
        """Horizontal position of the wrist (0 = left edge, 1 = right edge)."""
        return float(self.landmarks[0, 0])


def order_hands(hands: List[DetectedHand]) -> List[DetectedHand]:
    """Return hands in a fixed, repeatable order: Left first, then Right.

    If two hands get the same label (MediaPipe sometimes does this), the one
    further to the left in the image comes first. A fixed order is important
    later, so the feature vector always has the same layout.
    """
    return sorted(hands, key=lambda hand: (hand.handedness != "Left", hand.wrist_x))


class HandDetector:
    """Finds hands in BGR frames using MediaPipe's HandLandmarker.

    Usage:
        with HandDetector() as detector:
            hands = detector.detect(frame)   # list of DetectedHand (can be empty)
    """

    def __init__(
        self,
        model_path: Path = config.HAND_MODEL_PATH,
        max_hands: int = config.MAX_HANDS,
        min_detection_confidence: float = config.HAND_MIN_DETECTION_CONFIDENCE,
        min_presence_confidence: float = config.HAND_MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = config.HAND_MIN_TRACKING_CONFIDENCE,
        input_is_mirrored: bool = config.MIRROR_PREVIEW,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file() or model_path.stat().st_size == 0:
            raise HandDetectionError(
                f"Hand model file not found: {model_path}\n"
                "Download it by running:\n"
                "    python -m src.hand_detection --download\n"
                f"or manually download it from:\n    {config.HAND_MODEL_URL}\n"
                f"and save it as: {model_path}"
            )
        if max_hands < 1:
            raise ValueError("max_hands must be at least 1.")

        try:
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                # VIDEO mode tracks hands between frames, which is faster and
                # steadier than detecting from scratch on every frame.
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as error:  # MediaPipe raises generic RuntimeError/ValueError
            raise HandDetectionError(
                f"Could not load the hand model ({model_path.name}). The file may "
                "be damaged or incomplete. Delete it and download it again.\n"
                f"Details: {error}"
            ) from error

        self._last_timestamp_ms = -1
        # True when the frames we receive were flipped like a mirror (webcam preview).
        self._input_is_mirrored = input_is_mirrored

    # ------------------------------------------------------------------
    def detect(self, frame_bgr: np.ndarray) -> List[DetectedHand]:
        """Detect hands in one BGR frame. Returns [] when no hand is visible."""
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.size == 0:
            raise ValueError("detect() needs a non-empty BGR image array (height, width, 3).")

        # OpenCV frames are BGR, but MediaPipe expects RGB.
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())
        return order_hands(self._convert_result(result, self._input_is_mirrored))

    def close(self) -> None:
        """Free the MediaPipe resources. Safe to call more than once."""
        landmarker = getattr(self, "_landmarker", None)
        if landmarker is not None:
            landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    # ------------------------------------------------------------------
    def _next_timestamp_ms(self) -> int:
        """VIDEO mode needs timestamps that strictly increase."""
        timestamp = int(time.monotonic() * 1000)
        if timestamp <= self._last_timestamp_ms:
            timestamp = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp
        return timestamp

    @staticmethod
    def _convert_result(result, input_is_mirrored: bool = False) -> List[DetectedHand]:
        """Turn MediaPipe's result object into a simple list of DetectedHand.

        If the frame was mirrored, the Left/Right labels are swapped so they
        describe the signer's real hands.
        """
        hands: List[DetectedHand] = []
        for index, landmark_list in enumerate(result.hand_landmarks):
            if len(landmark_list) != NUM_LANDMARKS:
                continue  # malformed result; skip rather than crash later
            if index >= len(result.handedness) or index >= len(result.hand_world_landmarks):
                continue

            landmarks = np.array([[p.x, p.y, p.z] for p in landmark_list], dtype=np.float32)
            world = np.array(
                [[p.x, p.y, p.z] for p in result.hand_world_landmarks[index]],
                dtype=np.float32,
            )
            label = result.handedness[index][0]
            name = label.category_name
            if input_is_mirrored:
                name = {"Left": "Right", "Right": "Left"}.get(name, name)
            hands.append(DetectedHand(
                handedness=name,
                score=float(label.score),
                landmarks=landmarks,
                world_landmarks=world,
            ))
        return hands


def draw_hands(frame: np.ndarray, hands: List[DetectedHand]) -> np.ndarray:
    """Draw the hand skeletons and labels onto `frame` (modified in place)."""
    height, width = frame.shape[:2]
    for hand in hands:
        color = HAND_COLORS.get(hand.handedness, DEFAULT_COLOR)
        # Landmarks are fractions (0-1); convert to pixel positions.
        points = (hand.landmarks[:, :2] * np.array([width, height])).astype(int)

        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, tuple(points[start]), tuple(points[end]), color, 2)
        for x, y in points:
            cv2.circle(frame, (int(x), int(y)), 4, (255, 255, 255), -1)
            cv2.circle(frame, (int(x), int(y)), 4, color, 1)

        wrist_x, wrist_y = points[0]
        cv2.putText(frame, f"{hand.handedness} {hand.score:.2f}",
                    (int(wrist_x) - 30, int(wrist_y) + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame


def download_model(url: str = config.HAND_MODEL_URL,
                   destination: Path = config.HAND_MODEL_PATH) -> Path:
    """Download the hand landmarker model file into the models/ folder."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(destination.suffix + ".part")

    print(f"Downloading hand model from:\n  {url}")
    try:
        urllib.request.urlretrieve(url, temp_path)
    except (urllib.error.URLError, OSError) as error:
        temp_path.unlink(missing_ok=True)
        raise HandDetectionError(
            f"Download failed: {error}\n"
            "Check your internet connection, or download the file manually "
            f"from the link above and save it as:\n  {destination}"
        ) from error

    # A real model is several MB; a tiny file is probably an error page.
    if temp_path.stat().st_size < 100_000:
        temp_path.unlink(missing_ok=True)
        raise HandDetectionError("The downloaded file is too small to be a valid model.")

    temp_path.replace(destination)  # only rename once the download is complete
    size_mb = destination.stat().st_size / 1_000_000
    print(f"Saved: {destination} ({size_mb:.1f} MB)")
    return destination


# ----------------------------------------------------------------------
# Stand-alone test: show landmarks on the live camera
# ----------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hand landmark test for the FSL project.")
    parser.add_argument("--download", action="store_true",
                        help="download the hand model file and exit")
    parser.add_argument("--index", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--source", type=str, default=None,
                        help="path to a video file to use instead of a webcam")
    parser.add_argument("--max-hands", type=int, default=config.MAX_HANDS)
    parser.add_argument("--no-display", action="store_true",
                        help="do not open a window; just print a summary")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="stop after this many frames (0 = until you quit)")
    return parser.parse_args()


def run_hand_test(args: argparse.Namespace) -> int:
    """Run the live hand-landmark test. Returns 0 on success, 1 on failure."""
    if args.download:
        if config.HAND_MODEL_PATH.is_file():
            print(f"Model already exists: {config.HAND_MODEL_PATH}\n"
                  "Delete it first if you want to download it again.")
            return 0
        try:
            download_model()
        except HandDetectionError as error:
            print(f"[ERROR] {error}")
            return 1
        return 0

    source = args.source if args.source else args.index
    camera = Camera(source=source, mirror=isinstance(source, int))
    try:
        # Only webcams are mirrored by our Camera class; video files are not.
        detector = HandDetector(max_hands=args.max_hands,
                                input_is_mirrored=isinstance(source, int))
    except HandDetectionError as error:
        print(f"[ERROR] {error}")
        return 1

    try:
        camera.open()
    except CameraError as error:
        detector.close()
        print(f"[ERROR] {error}")
        return 1

    if not args.no_display:
        print("Showing hand landmarks. Press 'q' or ESC in the window to quit.")

    frames_read = 0
    frames_with_hand = 0
    first_detection_printed = False
    fps = 0.0
    last_tick = time.perf_counter()

    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Stopped: no more frames.")
                break
            frames_read += 1

            hands = detector.detect(frame)
            if hands:
                frames_with_hand += 1
                if not first_detection_printed:
                    first_detection_printed = True
                    hand = hands[0]
                    print(f"First detection: {hand.handedness} hand, "
                          f"landmarks shape={hand.landmarks.shape}, "
                          f"world shape={hand.world_landmarks.shape}, "
                          f"wrist=({hand.landmarks[0, 0]:.2f}, {hand.landmarks[0, 1]:.2f})")

            now = time.perf_counter()
            fps_now = 1.0 / max(now - last_tick, 1e-6)
            fps = fps_now if fps == 0.0 else 0.9 * fps + 0.1 * fps_now
            last_tick = now

            if not args.no_display:
                draw_hands(frame, hands)
                if hands:
                    status = "Hands: " + ", ".join(f"{h.handedness} {h.score:.2f}" for h in hands)
                    status_color = (0, 255, 0)
                else:
                    status = "No hand detected"
                    status_color = (0, 0, 255)
                cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                try:
                    cv2.imshow("FSL Hand Detection (q / ESC to quit)", frame)
                except cv2.error:
                    print("[ERROR] OpenCV cannot open a window (is opencv-python-headless installed?).")
                    return 1
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

            if args.max_frames and frames_read >= args.max_frames:
                break
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()

    print(f"Frames read: {frames_read} | frames with a hand: {frames_with_hand}")
    return 0 if frames_read > 0 else 1


if __name__ == "__main__":
    sys.exit(run_hand_test(_parse_args()))