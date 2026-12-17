"""Local video file codecs shared by uploads, replay and the simulator."""

from pathlib import Path
import sys

import cv2


def open_local_video(path: Path) -> cv2.VideoCapture:
    if sys.platform == "darwin" and path.suffix.lower() == ".avi":
        # The Intel build uses OpenCV's built-in MJPEG backend for its fixtures.
        reader = cv2.VideoCapture(str(path), cv2.CAP_OPENCV_MJPEG)
        if reader.isOpened():
            return reader
        reader.release()
    # Do not broaden network protocols or remove the FFmpeg timeouts.
    return cv2.VideoCapture(str(path), cv2.CAP_FFMPEG,
                            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])


def synthetic_avi_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    if sys.platform == "darwin":
        return cv2.VideoWriter(str(path), cv2.CAP_OPENCV_MJPEG, fourcc, fps, size)
    return cv2.VideoWriter(str(path), fourcc, fps, size)
