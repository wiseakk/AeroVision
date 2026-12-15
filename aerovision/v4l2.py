"""V4L2 UAPI для диагностики и одноплоскостного MMAP-захвата на Linux x86-64."""

from contextlib import contextmanager, ExitStack, suppress
import errno
import fcntl
from fractions import Fraction
import mmap
import os
from pathlib import Path
import re
import select
import struct
from threading import Event
from time import monotonic

import cv2
import numpy as np

from .linux_camera import CAPABILITY, DEVICE_CAPS, MEMORY_TO_MEMORY, STREAMING, VIDEO_CAPTURE, VIDEO_CAPTURE_MPLANE, VIDIOC_QUERYCAP
from .capture import Packet, reserve_camera
from .linux_camera import usb_id
from .config import CameraOptions
from .domain import AeroVisionError, Frame


META_CAPTURE = 0x00800000
DECODERS = {"YUYV": (2, cv2.COLOR_YUV2BGR_YUY2), "UYVY": (2, cv2.COLOR_YUV2BGR_UYVY),
            "GREY": (1, cv2.COLOR_GRAY2BGR), "RGB3": (3, cv2.COLOR_RGB2BGR), "BGR3": (3, None)}
COMPRESSED = {"MJPG", "JPEG"}
FORMATS = frozenset(DECODERS) | COMPRESSED
SINGLE, MULTI = 1, 9
BUFFER_SIZE = 88
ERROR_FLAG = 0x0040


def ioctl(fd: int, number: int, data: bytearray, direction=3) -> bytearray:
    fcntl.ioctl(fd, (direction << 30) | (len(data) << 16) | (ord("V") << 8) | number, data, True)
    return data


def payload(size: int, *values: int, offset: int = 0) -> bytearray:
    data = bytearray(size)
    struct.pack_into(f"={len(values)}I", data, offset, *values)
    return data


@contextmanager
def opened(path: Path, flags: int):
    fd = os.open(path, flags | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        yield fd
    finally:
        os.close(fd)


def capability(fd: int):
    data = bytearray(CAPABILITY.size)
    fcntl.ioctl(fd, VIDIOC_QUERYCAP, data, True)
    driver, card, bus, _, caps, local, *_ = CAPABILITY.unpack(data)
    flags = local if caps & DEVICE_CAPS else caps
    return (*[value.split(b"\0", 1)[0].decode(errors="replace") for value in (driver, card, bus)], flags)


def classification(flags: int) -> str:
    if flags & MEMORY_TO_MEMORY:
        return "other"
    if flags & VIDEO_CAPTURE:
        return "capture"
    if flags & VIDEO_CAPTURE_MPLANE:
        return "multiplanar"
    if flags & META_CAPTURE:
        return "metadata"
    return "other"


def fourcc(value: int) -> str:
    return value.to_bytes(4, "little").decode("ascii", "replace")


def enumerated(fd: int, number: int, size: int, *values: int):
    for index in range(256):
        try:
            yield ioctl(fd, number, payload(size, index, *values))
        except OSError as error:
            if error.errno in (errno.EINVAL, errno.ENOTTY):
                return
            raise


def intervals(fd, code, width, height):
    rates = []
    for data in enumerated(fd, 75, 52, code, width, height):
        mode, a, b, c, d, _, _ = struct.unpack_from("=7I", data, 16)
        if mode == 1 and a:
            rates.append({"numerator": b, "denominator": a, "fps": b / a})
        elif mode in (2, 3) and a and c:
            return {"rates": rates, "fps_range": [d / c, b / a]}
    return {"rates": rates}


def formats(fd: int, buffer_type: int):
    for data in enumerated(fd, 2, 64, buffer_type):
        code, = struct.unpack_from("=I", data, 44)
        name = fourcc(code)
        sizes = []
        for size in enumerated(fd, 74, 44, code):
            mode, a, b, c, d, e, f = struct.unpack_from("=7I", size, 8)
            if mode == 1:
                sizes.append({"width": a, "height": b, **intervals(fd, code, a, b)})
            elif mode in (2, 3):
                sizes.append({"width_range": [a, b, c], "height_range": [d, e, f]})
                break
        yield {"format": name, "description": data[12:44].split(b"\0", 1)[0].decode(errors="replace"),
               "supported": buffer_type == SINGLE and name in FORMATS, "sizes": sizes}


def kernel_error(error: OSError) -> str:
    return {
        errno.EACCES: "Нет разрешения на доступ к V4L2. Проверьте права устройства и ACL текущего пользователя.",
        errno.EPERM: "Доступ к V4L2 запрещён.",
        errno.EBUSY: "Устройство занято. Остановите другое приложение или сеанс захвата.",
        errno.ENOENT: "Приёмник отсутствует.",
        errno.ENODEV: "Интерфейс отключён.",
        errno.EIO: "Драйвер сообщил об ошибке ввода-вывода.",
        errno.EINVAL: "Драйвер отклонил запрошенный формат или режим захвата.",
    }.get(error.errno, f"Ошибка V4L2: {error.strerror or error}.")


def v4l2_inventory(*, modes: bool = True, root: Path = Path("/dev")) -> list[dict]:
    result = []
    for path in sorted(root.glob("video*"), key=lambda item: int(item.name[5:]) if item.name[5:].isdigit() else -1):
        if not re.fullmatch(r"video[0-9]+", path.name):
            continue
        row = {"path": str(path), "usb_id": usb_id(path), "kind": "inaccessible", "label": path.name,
               "driver": None, "bus": None, "identity": None, "formats": [], "error": None, "streamable": False}
        try:
            with opened(path, os.O_RDONLY) as fd:
                driver, label, bus, flags = capability(fd)
                kind = classification(flags)
                # Bus info у USB содержит путь порта. При переподключении номер video может измениться.
                row.update(driver=driver, label=label, bus=bus, kind=kind,
                           identity=f"{driver}|{bus}|{label}|{row['usb_id'] or ''}" if bus else None,
                           streamable=kind == "capture" and bool(flags & STREAMING))
                if modes and kind in ("capture", "multiplanar"):
                    row["formats"] = list(formats(fd, SINGLE if kind == "capture" else MULTI))
        except OSError as error:
            row["error"] = kernel_error(error)
        result.append(row)
    return result


def decode_payload(blob: bytes, width: int, height: int, stride: int, name: str) -> Frame | None:
    raw = np.frombuffer(blob, np.uint8)
    if name in COMPRESSED:
        pixels = cv2.imdecode(raw, cv2.IMREAD_COLOR) if len(raw) else None
        return pixels if pixels is not None and pixels.shape[:2] == (height, width) else None
    channels, conversion = DECODERS[name]
    if stride < width * channels or len(raw) < stride * height or (name in {"YUYV", "UYVY"} and width % 2):
        return None
    pixels = raw[:stride * height].reshape(height, stride)[:, :width * channels].reshape(height, width, channels)
    return cv2.cvtColor(pixels, conversion) if conversion is not None else pixels.copy()


def buffer(index=0):
    data = payload(BUFFER_SIZE, index, SINGLE)
    struct.pack_into("=I", data, 60, 1)  # V4L2_MEMORY_MMAP
    return data


class KernelSource:
    def __init__(self, path: Path, camera: CameraOptions, identity: str | None, bus: str | None = None):
        self.path, self.camera, self.identity = path, camera, identity
        self.bus = bus
        self.resources = ExitStack()
        self.maps = []
        self.settings = {}

    def __enter__(self):
        if os.uname().machine != "x86_64":
            raise AeroVisionError("MMAP-захват этой сборки рассчитан на Linux x86-64.")
        try:
            self.resources.enter_context(reserve_camera(self.path, self.bus))
            fd = self.resources.enter_context(opened(self.path, os.O_RDWR))
            driver, label, bus, flags = capability(fd)
            if self.identity and self.identity != f"{driver}|{bus}|{label}|{usb_id(self.path) or ''}":
                raise AeroVisionError("Интерфейс захвата изменился. Выберите устройство заново.")
            if classification(flags) != "capture" or not flags & STREAMING:
                raise AeroVisionError("Монитор требует одноплоскостный V4L2-интерфейс с потоковым MMAP.")
            self.fd = fd
            request = payload(208, SINGLE)
            struct.pack_into("=4I", request, 8, self.camera.width, self.camera.height,
                             int.from_bytes(self.camera.fourcc.encode(), "little"), 0)
            fmt = ioctl(fd, 5, request)
            w, h, code, _, self.stride = struct.unpack_from("=5I", fmt, 8)
            name = fourcc(code)
            if name not in FORMATS or not (0 < w <= 4096 and 0 < h <= 4096):
                raise AeroVisionError(f"Драйвер согласовал неподдерживаемый режим {name} {w}×{h}.")
            try:
                requested_rate = payload(204, SINGLE)
                numerator, denominator = Fraction(self.camera.fps).limit_denominator(1001).as_integer_ratio()
                struct.pack_into("=2I", requested_rate, 12, denominator, numerator)
                ioctl(fd, 22, requested_rate)
            except OSError as error:
                if error.errno not in (errno.EINVAL, errno.ENOTTY):
                    raise
            rate = None
            try:
                rate_data = ioctl(fd, 21, payload(204, SINGLE))
                numerator, denominator = struct.unpack_from("=2I", rate_data, 12)
                if numerator and denominator:
                    rate = denominator / numerator
            except OSError as error:
                if error.errno not in (errno.EINVAL, errno.ENOTTY):
                    raise
            self.settings = {"format": name, "width": w, "height": h, "fps": rate, "path": str(self.path)}
            requested = ioctl(fd, 8, payload(20, 4, SINGLE, 1))
            count, = struct.unpack_from("=I", requested)
            if not 1 <= count <= 64:
                raise AeroVisionError("Драйвер не выделил допустимый набор буферов V4L2.")
            for index in range(count):
                info = ioctl(fd, 9, buffer(index))
                offset, _, length = struct.unpack_from("=3I", info, 64)
                self.maps.append(self.resources.enter_context(mmap.mmap(fd, length, offset=offset)))
                ioctl(fd, 15, buffer(index))
            ioctl(fd, 18, payload(4, SINGLE), direction=1)
            self.resources.callback(self.stop_stream)
            self.poller = select.poll()
            self.poller.register(fd, select.POLLIN | select.POLLERR | select.POLLHUP)
            return self
        except BaseException:
            self.resources.close()
            raise

    def stop_stream(self):
        with suppress(OSError):
            ioctl(self.fd, 19, payload(4, SINGLE), direction=1)

    def __exit__(self, *exc):
        self.resources.close()

    def read(self, stop: Event) -> Packet | None:
        deadline = monotonic() + 2.0
        while not stop.is_set() and monotonic() < deadline:
            events = self.poller.poll(100)
            if not events:
                continue
            flags = events[0][1]
            if flags & (select.POLLERR | select.POLLHUP | select.POLLNVAL):
                raise OSError(errno.ENODEV, os.strerror(errno.ENODEV))
            try:
                data = ioctl(self.fd, 17, buffer())
            except BlockingIOError:
                continue
            now = monotonic()
            index, _, size, flags = struct.unpack_from("=4I", data)
            sequence, = struct.unpack_from("=I", data, 56)
            if index >= len(self.maps):
                raise AeroVisionError("Драйвер вернул неизвестный индекс буфера V4L2.")
            try:
                storage = self.maps[index]
                blob = storage[:size] if not flags & ERROR_FLAG and 0 < size <= len(storage) else b""
            finally:
                ioctl(self.fd, 15, buffer(index))
            image = None
            if blob:
                try:
                    image = decode_payload(blob, self.settings["width"], self.settings["height"], self.stride,
                                           self.settings["format"])
                except cv2.error:
                    pass
            return Packet(image, now, sequence)
        if stop.is_set():
            return None
        raise AeroVisionError("Нет кадров V4L2 более двух секунд. Проверяю соединение.")


class DeviceSource:
    def __init__(self, path: str, camera: CameraOptions):
        candidates = v4l2_inventory(modes=False)
        device = next((row for row in candidates if row["path"] == path), None)
        if device is None:
            raise AeroVisionError("Приёмник отсутствует. Подключите USB-устройство и обновите список.")
        if device["error"]:
            raise AeroVisionError(device["error"])
        if not device["streamable"]:
            raise AeroVisionError("Выбранный интерфейс не поддерживает потоковый видеозахват в мониторе.")
        if camera.fourcc not in FORMATS:
            raise AeroVisionError("Формат недоступен для предпросмотра в мониторе.")
        self.path, self.identity, self.camera = path, device["identity"], camera
        self.bus = device.get("bus")
        self.attempted = False

    def open(self):
        if self.attempted and self.identity is None:
            raise AeroVisionError("Устройство нельзя однозначно определить. Обновите список и запустите сеанс заново.")
        self.attempted = True
        candidates = v4l2_inventory(modes=False)
        path = self.path
        if self.identity:
            matching = [row["path"] for row in candidates if row["identity"] == self.identity and row.get("streamable")]
            if path not in matching:
                if len(matching) != 1:
                    original = next((row for row in candidates if row["path"] == path), None)
                    raise AeroVisionError(original["error"] if original and original["error"]
                                          else "Выбранный приёмник отсутствует. Ожидаю переподключения.")
                path = matching[0]
                self.path = path
        return KernelSource(Path(path), self.camera, self.identity, self.bus)
