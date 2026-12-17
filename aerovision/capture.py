from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Iterator

import cv2
import numpy as np

from .domain import AeroVisionError, Frame
from .video_files import open_local_video as file_capture


_CAMERA_LOCK = Lock()
_CAMERAS_IN_USE: set[str] = set()


@dataclass(frozen=True)
class Packet:
    image: Frame | None
    received: float
    sequence: int | None


def decode_image(path: Path) -> Frame:
    try:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error) as error:
        raise AeroVisionError("Файл изображения не удалось декодировать.") from error
    if image is None:
        raise AeroVisionError("Файл изображения не удалось декодировать.")
    if max(image.shape[:2]) > 4096:
        raise AeroVisionError("Размер изображения превышает 4096 пикселей по одной из сторон.")
    return image


@contextmanager
def reserve_camera(path: Path, bus: str | None):
    keys = {str(path.resolve())}
    if bus:
        keys.add("bus:" + bus)
    with _CAMERA_LOCK:
        if not _CAMERAS_IN_USE.isdisjoint(keys):
            raise AeroVisionError("Устройство занято другим сеансом Studio. Остановите его перед захватом.")
        _CAMERAS_IN_USE.update(keys)
    try:
        yield
    finally:
        with _CAMERA_LOCK:
            _CAMERAS_IN_USE.difference_update(keys)


@contextmanager
def open_video(path: Path) -> Iterator[cv2.VideoCapture]:
    capture = file_capture(path)
    try:
        if not capture.isOpened():
            raise AeroVisionError("Не удалось открыть выбранный источник видео.")
        yield capture
    finally:
        capture.release()


def read_frames(capture: cv2.VideoCapture) -> Iterator[tuple[int, float, Frame]]:
    index = 0
    while True:
        success, frame = capture.read()
        if not success or frame is None:
            if index == 0:
                raise AeroVisionError("Источник видео не выдал кадр.")
            break
        if max(frame.shape[:2]) > 4096:
            raise AeroVisionError("Размер кадра превышает 4096 пикселей по одной из сторон.")
        yield index, capture.get(cv2.CAP_PROP_POS_MSEC), frame
        index += 1
