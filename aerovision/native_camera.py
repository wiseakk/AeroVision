"""FFmpeg camera-only input for DirectShow and Intel AVFoundation."""

from collections import Counter
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import shutil
import subprocess
from threading import Condition, Event, Thread
from time import monotonic

import numpy as np

from .capture import Packet, reserve_camera
from .config import CameraOptions
from .domain import AeroVisionError


FORMATS = {"AUTO", "YUY2", "YUYV", "UYVY", "MJPG"}
LABELS = {"dshow": "DirectShow", "avfoundation": "AVFoundation"}
PIXELS = {"YUY2": "yuyv422", "YUYV": "yuyv422", "UYVY": "uyvy422"}
ROOT = Path(__file__).resolve().parents[1]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
TARGET = "534d:0021"


def _ffmpeg(backend: str) -> Path | None:
    name = "ffmpeg.exe" if backend == "dshow" else "ffmpeg"
    if (ROOT / "SHA256SUMS.txt").is_file() and ROOT.name == "app":
        binary = ROOT.parent / "runtime" / name
        return binary if binary.is_file() else None
    local = shutil.which(name)
    return Path(local).resolve() if local else None


def _probe(binary: Path, args: list[str], timeout: float) -> str:
    result = subprocess.run([str(binary), "-hide_banner", "-nostdin", *args],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=timeout, creationflags=NO_WINDOW)
    return result.stdout.decode("utf-8", errors="replace")


@lru_cache(maxsize=8)
def _supports(binary: Path, mtime_ns: int, backend: str) -> bool:
    output = _probe(binary, ["-devices"], 2)
    return re.search(rf"(?m)^\s*D[ E]*\s+{re.escape(backend)}\s+", output) is not None


def backend_available(backend: str) -> bool:
    if backend not in LABELS:
        return False
    try:
        binary = _ffmpeg(backend)
        return bool(binary and _supports(binary, binary.stat().st_mtime_ns, backend))
    except (OSError, subprocess.SubprocessError):
        return False


def _failure(backend: str, diagnostic: str) -> str:
    error = diagnostic.lower()
    if any(s in error for s in ("not authorized", "not authorised", "denied", "not permitted", "permission")):
        return ("Камера не запустилась. Проверьте разрешение на доступ к камере для приложения запуска в настройках ОС."
                if backend == "avfoundation" else
                "Камера не запустилась. Проверьте доступ настольных приложений к камере в настройках Windows.")
    if any(s in error for s in ("unsupported", "not supported", "could not set video", "pixel format")):
        return "Не удалось настроить режим камеры. Выберите доступное разрешение, частоту и формат."
    return "Камера не выдала кадр. Проверьте подключение, разрешения, режим захвата и другие приложения."


def _list(backend: str) -> str:
    binary = _ffmpeg(backend)
    if not binary or not backend_available(backend):
        raise AeroVisionError("Модуль локального видеозахвата FFmpeg недоступен.")
    try:
        output = _probe(binary, ["-f", backend, "-list_devices", "true", "-i", "dummy"], 2)
    except (OSError, subprocess.SubprocessError) as error:
        raise AeroVisionError("Не удалось получить список локальных камер.") from error
    if not any(s in output for s in ("AVFoundation video devices:", "Alternative name",
                                     "DirectShow video devices", "Could not enumerate video devices")):
        raise AeroVisionError(_failure(backend, output))
    return output


@dataclass(frozen=True)
class _Device:
    label: str
    selector: str
    usb_id: str | None = None

    def token(self, backend: str) -> str:
        identity = sha256(self.selector.encode()).hexdigest()[:16]
        return f"{backend}-{identity}"


def _devices(backend: str) -> list[_Device]:
    lines = _list(backend).splitlines()
    rows: list[_Device] = []
    if backend == "dshow":
        label = None
        for line in lines:
            if re.match(r'^\[dshow @ [^\]]+\] "', line):
                match = re.search(r'"(.+)" \(([^()]*)\)\s*$', line)
                label = match[1] if match and "video" in match[2].split(", ") else None
            elif label:
                match = re.match(r'^\[dshow @ [^\]]+\]\s+Alternative name "(@device_[^":\x00-\x1f]+)"\s*$', line)
                if match:
                    selector = match[1]
                    usb = re.search(r"vid_([a-f0-9]{4})&pid_([a-f0-9]{4})", selector, re.IGNORECASE)
                    rows.append(_Device(label, "video=" + selector,
                                        (usb[1] + ":" + usb[2]).lower() if usb else None))
                label = None
    else:
        video = False
        candidates = []
        for line in lines:
            if "AVFoundation video devices:" in line:
                video = True
                continue
            if "AVFoundation audio devices:" in line:
                video = False
            if video:
                match = re.match(r"^\[(?:AVFoundation indev|avfoundation) @ [^\]]+\]\s+\[\d+\]\s+(.+)$", line)
                if match:
                    label, _, identification = match[1].partition(" [uid:")
                    uid = identification.split("]", 1)[0]
                    if not uid and " (ID: " in label:
                        label, _, uid = label.partition(" (ID: ")
                        uid = uid.split(", ", 1)[0].removesuffix(")")
                    if not re.match(r"^Capture screen\b", label, re.IGNORECASE):
                        candidates.append((label, uid))
        for label, uid in candidates:
            # Never use a numeric device index: after hotplug it could designate a screen.
            # Older versions select by name prefix; exclude ambiguous/keyword selectors.
            if uid and re.fullmatch(r"[a-zA-Z0-9_.-]+", uid):
                rows.append(_Device(label, "uid:" + uid))
            elif not uid and re.fullmatch(r'[^:"\x00-\x1f]+', label) and not re.match(
                r'(?:[+-]?[0-9]|default|none|-)', label.strip(), re.IGNORECASE
            ) and sum(other.startswith(label) for other, _ in candidates) == 1:
                rows.append(_Device(label, label + ":none"))

    counts = Counter(row.selector for row in rows)
    return sorted((row for row in rows if counts[row.selector] == 1), key=lambda row: row.usb_id != TARGET)


def inventory(backend: str, *, modes: bool = True) -> list[dict]:
    return [dict(path=row.token(backend), label=row.label, usb_id=row.usb_id, backend=LABELS[backend],
                 driver=None, bus=None, kind="capture", formats=[], streamable=True, error=None)
            for row in _devices(backend)]


def validate_token(path: str, backend: str) -> None:
    if backend not in LABELS or re.fullmatch(rf"{backend}-[a-f0-9]{{16}}", path) is None:
        raise AeroVisionError("Выберите локальную камеру из списка устройств.")


class NativeDeviceSource:
    def __init__(self, path: str, camera: CameraOptions, backend: str):
        validate_token(path, backend)
        if camera.fourcc not in FORMATS:
            raise AeroVisionError("Формат камеры не поддерживается.")
        self.path, self.camera, self.backend = path, camera, backend

    def _command(self, binary: Path, selector: str, fallback: tuple[int, int, float] | None = None) -> list[str]:
        camera = self.camera
        size = f"{camera.width}x{camera.height}"
        mode = [] if camera.fourcc == "AUTO" else ["-framerate", str(camera.fps), "-video_size", size]
        if self.backend == "dshow" and camera.fourcc != "AUTO":
            mode += (["-vcodec", "mjpeg"] if camera.fourcc == "MJPG"
                     else ["-pixel_format", PIXELS[camera.fourcc]])
        elif camera.fourcc in PIXELS:
            mode += ["-pixel_format", PIXELS[camera.fourcc]]
        if fallback:
            width, height, rate = fallback
            mode += ["-framerate", str(rate), "-video_size", f"{width}x{height}"]
        if self.backend == "avfoundation" and selector.startswith("uid:"):
            mode += ["-video_device_id", selector]
            selector = "none:none"
        vf = (f"scale={camera.width}:{camera.height}:force_original_aspect_ratio=decrease,"
              f"pad={camera.width}:{camera.height}:(ow-iw)/2:(oh-ih)/2")
        return [str(binary), "-hide_banner", "-nostdin", "-loglevel", "error", "-f", self.backend,
                *mode, "-i", selector, "-map", "0:v:0", "-an", "-sn", "-dn",
                "-vf", vf, "-fps_mode", "passthrough",
                "-c:v", "rawvideo", "-threads", "1", "-pix_fmt", "bgr24",
                "-f", "rawvideo", "pipe:1"]

    @contextmanager
    def open(self):
        with reserve_camera(Path(self.path), self.path):
            matches = [row for row in _devices(self.backend) if row.token(self.backend) == self.path]
            if len(matches) != 1:
                raise AeroVisionError("Камера не найдена или определена неоднозначно. Обновите список устройств.")
            binary = _ffmpeg(self.backend)
            if not binary:
                raise AeroVisionError("Модуль локального видеозахвата FFmpeg недоступен.")
            self.settings = dict(path=LABELS[self.backend], format=None, width=None, height=None, fps=None,
                                 output_width=self.camera.width, output_height=self.camera.height)
            self.condition = Condition()
            self.binary, self.selector = binary, matches[0].selector
            self.retried = False
            self._start()
            try:
                yield self
            finally:
                self._close()

    def _start(self, fallback=None):
        self.latest = None
        self.ended = False
        self.diagnostic = b""
        self.process = None
        try:
            self.process = subprocess.Popen(self._command(self.binary, self.selector, fallback),
                                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                            stderr=subprocess.PIPE, creationflags=NO_WINDOW)
        except OSError as error:
            raise AeroVisionError("Не удалось запустить модуль локального видеозахвата.") from error
        self.threads = []
        try:
            for target, stream in ((self._read_frames, self.process.stdout),
                                   (self._drain_errors, self.process.stderr)):
                thread = Thread(target=target, args=(stream,), daemon=True)
                thread.start()
                self.threads.append(thread)
        except Exception:
            self._close()
            raise

    def _close(self):
        process, self.process = self.process, None
        if process is None:
            return
        if process.poll() is None:
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    process.kill()
                process.wait(timeout=0.5)
        for thread in self.threads:
            thread.join(timeout=0.5)
        process.stdout.close()
        process.stderr.close()

    def _read_frames(self, stream):
        width, height = self.camera.width, self.camera.height
        size = width * height * 3
        try:
            while len(raw := stream.read(size)) == size:
                image = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
                with self.condition:
                    # Frame bytes back this view and their lifetime follows the packet.
                    self.latest = Packet(image, monotonic(), None)
                    self.condition.notify_all()
        except (OSError, ValueError):
            pass
        finally:
            with self.condition:
                self.ended = True
                self.condition.notify_all()

    def _drain_errors(self, stream):
        try:
            while raw := stream.read1(1024):
                self.diagnostic = (self.diagnostic + raw)[-4096:]
        except (OSError, ValueError):
            pass

    def _fallback(self, diagnostic: str) -> tuple[int, int, float] | None:
        if self.retried or self.backend != "avfoundation" or self.camera.fourcc != "AUTO":
            return None
        modes = []
        for width, height, rate in re.findall(r" (\d+)x(\d+)@\[[\d.]+ ([\d.]+)\]fps", diagnostic):
            w, h, fps = int(width), int(height), float(rate)
            if 16 <= w <= 4096 and 8 <= h <= 4096 and 1 <= fps <= 240:
                modes.append((w, h, fps))
        # Prefer modes near 30 fps and the requested output size to avoid costly oversized input.
        return min(modes, default=None, key=lambda mode: (
            abs(mode[2] - 30), abs(mode[0] * mode[1] - self.camera.width * self.camera.height)
        ))

    def read(self, stop: Event) -> Packet | None:
        deadline = monotonic() + 5.0
        while not stop.is_set():
            with self.condition:
                if self.latest is not None:
                    packet, self.latest = self.latest, None
                    return packet
                remaining = deadline - monotonic()
                if not self.ended and remaining > 0:
                    self.condition.wait(min(remaining, 0.1))
                    continue
                ended = self.ended
            if ended:
                # The frame pipe can close first; give bounded stderr draining a chance.
                self.threads[-1].join(timeout=0.1)
            diagnostic = self.diagnostic.decode("utf-8", "replace")
            fallback = self._fallback(diagnostic) if ended and remaining > 0 else None
            if not fallback:
                raise AeroVisionError(_failure(self.backend, diagnostic))
            self.retried = True
            self._close()
            if not stop.is_set():
                self._start(fallback)
        return None
