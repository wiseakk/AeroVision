"""Перечисление V4L2 и захват через OpenCV в Linux."""

from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import re
import struct

import cv2


CAPABILITY = struct.Struct("=16s32s32s6I")
VIDIOC_QUERYCAP = (2 << 30) | (CAPABILITY.size << 16) | (ord("V") << 8)
DEVICE_CAPS = 0x80000000
VIDEO_CAPTURE = 0x00000001
VIDEO_CAPTURE_MPLANE = 0x00001000
MEMORY_TO_MEMORY = 0x0000C000
READWRITE = 0x01000000
STREAMING = 0x04000000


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


def camera_capture(path: Path):
    return cv2.VideoCapture(str(path), cv2.CAP_V4L2)
