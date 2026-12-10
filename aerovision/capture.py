from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import re
import struct
from threading import Lock
from typing import Iterator

import cv2
import numpy as np

from .config import CameraOptions
from .domain import AeroVisionError, Frame


CAPABILITY = struct.Struct("=16s32s32s6I")
VIDIOC_QUERYCAP = (2 << 30) | (CAPABILITY.size << 16) | (ord("V") << 8)
DEVICE_CAPS = 0x80000000
VIDEO_CAPTURE = 0x00000001
VIDEO_CAPTURE_MPLANE = 0x00001000
MEMORY_TO_MEMORY = 0x0000C000
READWRITE = 0x01000000
STREAMING = 0x04000000
_CAMERA_LOCK = Lock()
_CAMERAS_IN_USE: set[str] = set()


@dataclass(frozen=True)
class VideoDevice:
    path: str
    label: str
    driver: str
    bus: str
    usb_id: str | None


def is_capture(capabilities: int, device_caps: int) -> bool:
    flags = device_caps if capabilities & DEVICE_CAPS else capabilities
    return bool(flags & (VIDEO_CAPTURE | VIDEO_CAPTURE_MPLANE)
                and flags & (READWRITE | STREAMING) and not flags & MEMORY_TO_MEMORY)


def usb_id(node: Path) -> str | None:
    device = Path("/sys/class/video4linux") / node.name / "device"
    if device.exists():
        for parent in (device.resolve(), *device.resolve().parents):
            try:
                vendor = (parent / "idVendor").read_text().strip()
                product = (parent / "idProduct").read_text().strip()
                return f"{vendor}:{product}"
            except OSError:
                continue
    return None


def inspect_device(node: Path) -> VideoDevice | None:
    data = bytearray(CAPABILITY.size)
    try:
        fd = os.open(node, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            fcntl.ioctl(fd, VIDIOC_QUERYCAP, data, True)
        finally:
            os.close(fd)
    except OSError:
        return None
    driver, card, bus, _, caps, device_caps, *_ = CAPABILITY.unpack(data)
    if not is_capture(caps, device_caps):
        return None
    driver, card, bus = (value.split(b"\0", 1)[0].decode(errors="replace") for value in (driver, card, bus))
    return VideoDevice(str(node), card, driver, bus, usb_id(node))


def devices() -> list[VideoDevice]:
    result = []
    for node in sorted(Path("/dev").glob("video*")):
        if re.fullmatch(r"video[0-9]+", node.name) and (device := inspect_device(node)):
            result.append(device)
    return sorted(result, key=lambda device: (device.usb_id is None, int(device.path[10:])))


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
            device = inspect_device(path)
            if device is None:
                raise AeroVisionError("Интерфейс видеозахвата V4L2 недоступен. Проверьте подключение и права доступа.")
            cleanup.enter_context(reserve_camera(path, device.bus))
        capture = cv2.VideoCapture(str(path), cv2.CAP_V4L2) if camera else file_capture(path)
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
