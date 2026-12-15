from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import sys
from pathlib import Path
from threading import Lock
from typing import Iterator

import cv2
import numpy as np

from .config import CameraOptions
from .domain import AeroVisionError, Frame


if sys.platform == "linux":
    from .linux_camera import camera_capture, devices, inspect_device
else:
    # Live OCR is a Linux-only feature. DirectShow is preview-only.
    def devices():
        return []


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


def file_capture(path: Path) -> cv2.VideoCapture:
    return cv2.VideoCapture(str(path), cv2.CAP_FFMPEG,
                            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])


@contextmanager
def open_video(path: Path, camera: CameraOptions | None = None) -> Iterator[cv2.VideoCapture]:
    with ExitStack() as cleanup:
        if camera:
            if sys.platform != "linux":
                raise AeroVisionError("USB-предпросмотр доступен в FPV-мониторе.")
            device = inspect_device(path)
            if device is None:
                raise AeroVisionError("Интерфейс видеозахвата V4L2 недоступен. Проверьте подключение и права доступа.")
            cleanup.enter_context(reserve_camera(path, device.bus))
        capture = camera_capture(path) if camera else file_capture(path)
        cleanup.callback(capture.release)
        if not capture.isOpened():
            if camera:
                raise AeroVisionError("Не удалось открыть выбранное устройство. Проверьте, не занято ли оно другой программой.")
            raise AeroVisionError("Не удалось открыть выбранный источник видео.")
        if camera:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*camera.fourcc))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, camera.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, camera.height)
            capture.set(cv2.CAP_PROP_FPS, camera.fps)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        yield capture


def read_frames(capture: cv2.VideoCapture, *, live: bool) -> Iterator[tuple[int, float | None, Frame]]:
    index = 0
    while True:
        success, frame = capture.read()
        if not success or frame is None:
            if live or index == 0:
                raise AeroVisionError("Источник видео не выдал кадр.")
            break
        if max(frame.shape[:2]) > 4096:
            raise AeroVisionError("Размер кадра превышает 4096 пикселей по одной из сторон.")
        pts = None if live else capture.get(cv2.CAP_PROP_POS_MSEC)
        yield index, pts, frame
        index += 1
