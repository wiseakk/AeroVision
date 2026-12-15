"""DirectShow preview. Enumeration never opens a camera."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import monotonic

import cv2

from .capture import Packet, reserve_camera
from .config import CameraOptions
from .domain import AeroVisionError


FORMATS = {"YUY2", "MJPG", "UYVY"}
TARGET = "534d:0021"


def enumerate_devices():
    try:
        from cv2_enumerate_cameras import enumerate_cameras
        return enumerate_cameras(cv2.CAP_DSHOW)
    except (ImportError, OSError, RuntimeError, cv2.error) as error:
        raise AeroVisionError(f"Ошибка перечисления устройств DirectShow: {error}") from error


def inventory(*, modes=True):
    rows = []
    for device in enumerate_devices():
        usb = (f"{device.vid:04x}:{device.pid:04x}"
               if device.vid is not None and device.pid is not None else None)
        identity = sha256(device.path.casefold().encode()).hexdigest()[:16] if device.path else None
        rows.append(dict(path=f"dshow-{identity}", label=device.name, usb_id=usb,
                         backend="DirectShow", index=device.index, driver=None, bus=None,
                         kind="capture", formats=[], streamable=bool(identity),
                         error=None if identity else "Нет устойчивого идентификатора DirectShow."))
    return sorted(rows, key=lambda row: row["usb_id"] != TARGET)


def resolve(path):
    matches = [row for row in inventory(modes=False) if row["path"] == path and row["streamable"]]
    if len(matches) != 1:
        raise AeroVisionError("Приёмник отсутствует или не определён однозначно. Проверьте подключение.")
    return matches[0]["index"]


class DeviceSource:
    def __init__(self, path: str, camera: CameraOptions):
        resolve(path)
        if camera.fourcc not in FORMATS:
            raise AeroVisionError("Формат DirectShow не поддерживается.")
        self.path, self.camera = path, camera

    @contextmanager
    def open(self):
        with reserve_camera(Path(self.path), self.path):
            index = resolve(self.path)
            capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            try:
                if not capture.isOpened():
                    raise AeroVisionError("DirectShow не открыл приёмник. Проверьте доступ к камере и другие приложения.")
                if resolve(self.path) != index:
                    raise AeroVisionError("Список камер изменился во время подключения.")
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera.width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera.height)
                capture.set(cv2.CAP_PROP_FPS, self.camera.fps)
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.camera.fourcc))
                # OpenCV can echo requested properties. Only dimensions of decoded frames are certain.
                self.settings = dict(path="DirectShow", format=None, width=None, height=None, fps=None)
                self.capture = capture
                yield self
            finally:
                capture.release()

    def read(self, stop):
        if stop.is_set():
            return None
        ok, image = self.capture.read()
        if not ok or image is None:
            raise AeroVisionError("Нет кадров DirectShow. Проверьте режим захвата и подключение приёмника.")
        height, width = image.shape[:2]
        if max(width, height) > 4096:
            raise AeroVisionError("Превышен допустимый размер кадра.")
        self.settings.update(width=width, height=height)
        return Packet(image, monotonic(), None)
