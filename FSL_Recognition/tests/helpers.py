"""Shared helpers for the test scripts.

The tests never touch your real dataset or model: they work in temporary folders and
use SYNTHETIC data (made-up landmark numbers). Results from synthetic data only prove
that the code works; they say nothing about how well the system recognizes real signs.
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np

# A tiny 60-frame video that stands in for a webcam, created once in the temp folder.
VIDEO = str(Path(tempfile.gettempdir()) / "fsl_test_video.avi")
# A path that does not exist.
MISSING_VIDEO = str(Path(tempfile.gettempdir()) / "fsl_definitely_missing_video.avi")


def make_test_video(path: str = VIDEO, frames: int = 60) -> str:
    """Write a small synthetic video (640x480, 30 FPS) if it does not exist yet."""
    if Path(path).is_file() and Path(path).stat().st_size > 0:
        return path
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the synthetic test video (MJPG codec missing?).")
    for i in range(frames):
        frame = np.full((480, 640, 3), i * 4 % 255, np.uint8)
        cv2.putText(frame, str(i), (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 4)
        writer.write(frame)
    writer.release()
    return path


make_test_video()
