"""Монитор видеосигнала с единственным слотом превью и сменными источниками."""

import base64
from collections import deque
from contextlib import contextmanager
import math
import logging
import sys
from pathlib import Path
from statistics import mean, pstdev
from threading import Condition, Event, Lock, Thread
from time import monotonic
from typing import ContextManager, Protocol
from uuid import uuid4

import cv2
import numpy as np

from .capture import Packet, file_capture
from .config import Cadence
from .domain import AeroVisionError

if sys.platform == "linux":
    from .v4l2 import DeviceSource, FORMATS, kernel_error, v4l2_inventory as inventory


LOG = logging.getLogger(__name__)


def camera_inventory(backend, *, modes=True):
    if backend == "v4l2" and sys.platform == "linux":
        return inventory(modes=modes)
    if backend in ("dshow", "avfoundation"):
        from .native_camera import inventory as native_inventory
        return native_inventory(backend, modes=modes)
    return []


def camera_formats(backend):
    if backend == "v4l2" and sys.platform == "linux":
        return FORMATS
    if backend in ("dshow", "avfoundation"):
        from .native_camera import FORMATS as native_formats
        return native_formats
    return ()


def camera_source(backend, path, camera):
    if backend == "v4l2" and sys.platform == "linux" and path.startswith("/dev/video"):
        return DeviceSource(path, camera)
    if ((backend == "dshow" and path.startswith("dshow-")) or
            (backend == "avfoundation" and path.startswith("avfoundation-"))):
        from .native_camera import NativeDeviceSource
        return NativeDeviceSource(path, camera, backend)
    raise AeroVisionError("Выбранный источник не относится к доступной камере.")


SCENARIOS = ("normal", "jitter", "drops", "freeze", "corrupt", "disconnect", "blackout", "mixed")


class Source(Protocol):
    settings: dict
    def read(self, stop: Event) -> Packet | None: ...


class Replay:
    """Читает настоящий видеофайл; сценарий явно задаёт события поверх декодирования."""

    def __init__(self, path: Path, scenario: str, loop: bool):
        self.path, self.scenario, self.loop = path, scenario, loop
        self.sequence = 0
        self.disconnected = False

    @contextmanager
    def open(self):
        capture = file_capture(self.path)
        try:
            if not capture.isOpened():
                raise AeroVisionError("Видеофайл повреждён или его формат не поддерживается.")
            self.capture = capture
            self.index = 0
            self.last = None
            self.deadline = monotonic()
            fps = capture.get(cv2.CAP_PROP_FPS)
            self.fps = fps if math.isfinite(fps) and 1 <= fps <= 240 else None
            self.expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            code = int(capture.get(cv2.CAP_PROP_FOURCC))
            self.settings = {"format": code.to_bytes(4, "little").decode("ascii", "replace").rstrip("\0") or None,
                             "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                             "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), "fps": self.fps,
                             "scenario": self.scenario, "loop": self.loop}
            if not (0 < self.settings["width"] <= 4096 and 0 < self.settings["height"] <= 4096):
                raise AeroVisionError("Недопустимый размер кадра видеофайла.")
            yield self
        finally:
            capture.release()

    def active(self, scenario: str):
        return self.scenario in (scenario, "mixed")

    def read(self, stop: Event) -> Packet | None:
        while not stop.is_set():
            if self.active("disconnect") and not self.disconnected and self.sequence == 40:
                self.disconnected = True
                raise InterruptedError("Имитация разрыва источника.")
            delay = 1 / (self.fps or 25)
            if self.active("jitter"):
                delay *= (0.50, 1.65, 0.78, 1.25, 0.82)[self.sequence % 5]
            self.deadline = max(monotonic(), self.deadline + delay)
            if stop.wait(max(0, self.deadline - monotonic())):
                return None
            ok, image = self.capture.read()
            if not ok or image is None:
                if not self.index or self.index < self.expected:
                    raise AeroVisionError("Декодирование видео прервалось до ожидаемого конца файла.")
                if not self.loop:
                    return None
                if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    raise AeroVisionError("Не удалось повторно открыть начало учебного ролика.")
                self.index = 0
                continue
            self.sequence += 1
            self.index += 1
            phase = self.sequence % 150
            if self.active("drops") and phase in (16, 17, 18):
                continue
            if self.active("corrupt") and phase == 28:
                return Packet(None, monotonic(), self.sequence)
            if self.active("freeze") and 51 <= phase <= 85 and self.last is not None:
                image = self.last
            elif self.active("blackout") and 100 <= phase <= 137:
                image = np.zeros_like(image)
            else:
                self.last = image
            return Packet(image, monotonic(), self.sequence)
        return None


class Measurements:
    def __init__(self):
        self.intervals = deque(maxlen=64)
        self.received = 0
        self.invalid = 0
        self.gaps = 0
        self.gap_known = False
        self.freeze_events = 0
        self.black_events = 0
        self.reset_connection()

    def reset_connection(self):
        self.previous_time = self.previous_sequence = self.previous_gray = None
        self.black_since = self.still_since = None
        self.intervals.clear()

    def observe(self, packet: Packet) -> dict | None:
        now = packet.received
        previous_time = self.previous_time
        if previous_time is not None and now > previous_time:
            self.intervals.append(now - previous_time)
        self.received += 1
        self.previous_time = now
        if packet.sequence is not None:
            self.gap_known = True
            if self.previous_sequence is not None:
                delta = (packet.sequence - self.previous_sequence) % (2**32)
                if 1 < delta < 2**31:
                    self.gaps += delta - 1
            self.previous_sequence = packet.sequence
        if packet.image is None:
            self.invalid += 1
            self.previous_gray = self.black_since = self.still_since = None
            return None

        image = packet.image
        scale = min(1., 240 / image.shape[1])
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        dark = float((gray <= 15).mean()) >= .98
        black_before = self.black_since is not None and previous_time - self.black_since >= 1
        if dark:
            if self.black_since is None:
                self.black_since = now
        else:
            self.black_since = None
        black_ms = (now - self.black_since) * 1000 if self.black_since is not None else 0
        if black_ms >= 1000 and not black_before:
            self.black_events += 1

        still_before = self.still_since is not None and previous_time - self.still_since >= 1
        still = (not dark and self.previous_gray is not None and self.previous_gray.shape == gray.shape
                 and float(cv2.absdiff(gray, self.previous_gray).mean()) < .35)
        if still:
            if self.still_since is None:
                self.still_since = now
        else:
            self.still_since = None
        still_ms = (now - self.still_since) * 1000 if self.still_since is not None else 0
        if still_ms >= 1000 and not still_before:
            self.freeze_events += 1
        self.previous_gray = gray
        rows = gray.mean(axis=1)
        return {"brightness": float(gray.mean()), "contrast": float(gray.std()),
                "sharpness": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
                "horizontal_score": float(np.percentile(np.abs(np.diff(rows, n=2)), 90)) if len(rows) > 2 else 0.,
                "freeze_ms": still_ms, "black_ms": black_ms}

    def snapshot(self):
        periods = self.intervals
        return {"received": self.received, "invalid": self.invalid, "sequence_gaps": self.gaps if self.gap_known else None,
                "fps": 1 / mean(periods) if periods else None,
                "interval_mean_ms": mean(periods) * 1000 if periods else None,
                "interval_std_ms": pstdev(periods) * 1000 if len(periods) > 1 else None,
                "freeze_events": self.freeze_events, "black_events": self.black_events}


def jpeg(image):
    if max(image.shape[:2]) > 900:
        scale = 900 / max(image.shape[:2])
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok:
        raise AeroVisionError("Не удалось закодировать превью.")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def recognition_delay(cadence: Cadence, elapsed: float) -> float:
    """Пауза после анализа в секундах. На долгих кадрах не ждём дольше одного периода."""
    if cadence == "max":
        return 0.
    # Целевая частота стартов и доля времени, отведённая потоку OCR.
    fps, duty = (5, .5) if cadence == "eco" else (15, .8)
    period = 1 / fps
    return min(period, max(period, elapsed / duty) - elapsed)


class Monitor:
    def __init__(self, factory, kind: str, *, cleanup=None, lease_seconds: float = 10,
                 processor=None, cadence: Cadence = "balanced"):
        self.id = uuid4().hex
        self.kind = kind
        self.factory = factory
        self.cleanup = cleanup
        self.stop_event = Event()
        self.condition = Condition()
        self.measurements = Measurements()
        self.last_contact = monotonic()
        self.lease = lease_seconds
        self.latest = None
        self.processor = processor
        self.cadence = cadence
        self.generation = 0
        self.pending = self.recognition = self.recognition_error = None
        self.worker = Thread(target=self.recognize, name="live-recognition", daemon=True) if processor else None
        self.settings = None
        self.metrics = self.measurements.snapshot()
        self.state, self.message = "opening", "Открываю источник."
        self.version = self.preview_count = self.reconnects = 0
        self.thread = Thread(target=self.run, name="fpv-monitor", daemon=True)

    def publish(self, state, message, *, settings=None, clear=False):
        with self.condition:
            self.state, self.message = state, message
            if settings is not None:
                self.settings = settings
            if clear:
                self.latest = self.settings = self.pending = self.recognition = None
                self.generation += 1
            self.version += 1
            self.condition.notify_all()

    def alive(self):
        with self.condition:
            expired = monotonic() - self.last_contact > self.lease
        return not expired and not self.stop_event.is_set()

    def recognize(self):
        generation = -1
        process = None
        try:
            while not self.stop_event.is_set():
                with self.condition:
                    # OCR keeps only the newest frame and does not backpressure capture.
                    self.condition.wait_for(lambda: self.pending is not None or self.stop_event.is_set())
                    if self.stop_event.is_set():
                        return
                    epoch, index, image = self.pending
                    self.pending = None
                if epoch != generation:
                    process = self.processor()
                    generation = epoch
                started = monotonic()
                result = process(image, index)
                del image
                with self.condition:
                    if epoch != self.generation or self.stop_event.is_set():
                        continue
                    self.recognition = result
                    self.version += 1
                    self.condition.notify_all()
                # Во время паузы захват продолжает заменять единственный ожидающий кадр.
                delay = recognition_delay(self.cadence, monotonic() - started)
                if delay:
                    self.stop_event.wait(delay)
        except Exception as error:
            if not isinstance(error, AeroVisionError):
                LOG.exception("Ошибка живого распознавания")
            with self.condition:
                self.pending = self.recognition = None
                self.recognition_error = str(error) if isinstance(error, AeroVisionError) else (
                    "Не удалось запустить распознавание. Предпросмотр камеры продолжает работать.")
                self.version += 1
                self.condition.notify_all()

    def consume(self, source: Source):
        self.measurements.reset_connection()
        self.publish("streaming", "Принимаю кадры.", settings=dict(source.settings))
        while self.alive():
            packet = source.read(self.stop_event)
            if packet is None:
                return
            quality = self.measurements.observe(packet)
            metrics = self.measurements.snapshot()
            image = jpeg(packet.image) if quality is not None else None
            with self.condition:
                if self.stop_event.is_set():
                    return
                self.metrics = metrics
                if image is not None:
                    self.preview_count += 1
                    self.settings = dict(source.settings)
                    if self.worker and not self.recognition_error:
                        self.pending = (self.generation, self.preview_count, packet.image)
                    self.latest = {"index": self.preview_count, "image": image, "quality": quality,
                                   "pipeline_ms": (monotonic() - packet.received) * 1000}
                self.version += 1
                self.condition.notify_all()

    def run(self):
        if self.worker:
            self.worker.start()
        try:
            while self.alive():
                try:
                    context: ContextManager[Source] = self.factory()
                    with context as source:
                        self.consume(source)
                    self.publish("ended", "Источник завершён." if self.alive() else "Захват остановлен.", clear=self.kind != "replay")
                    return
                except InterruptedError as error:
                    message = str(error)
                except (AeroVisionError, OSError, cv2.error, ValueError) as error:
                    message = (kernel_error(error) if self.kind == "v4l2" and sys.platform == "linux"
                               and isinstance(error, OSError) else str(error))
                    if self.kind == "replay":
                        self.publish("error", message, clear=True)
                        return
                self.publish("waiting", message, clear=True)
                if self.stop_event.wait(.8):
                    break
                with self.condition:
                    self.reconnects += 1
            self.publish("ended", "Захват остановлен.", clear=True)
        except Exception:
            LOG.exception("Ошибка захвата кадров")
            self.publish("error", "Не удалось получить кадры. Подробности записаны в журнал сервера.", clear=True)
        finally:
            self.stop_event.set()
            with self.condition:
                self.pending = self.recognition = None
                self.condition.notify_all()
            if self.worker:
                self.worker.join()
            if self.cleanup:
                self.cleanup()

    def view(self, after: int, frame_after: int, wait: float = 1, recognition_after: int = 0):
        with self.condition:
            self.last_contact = monotonic()
            self.condition.wait_for(lambda: self.version > after or self.stop_event.is_set(), timeout=wait)
            frame = self.latest if self.latest is not None and self.latest["index"] > frame_after else None
            if self.stop_event.is_set() and self.kind != "replay":
                frame = None
            recognition = self.recognition
            if (recognition is not None and recognition["index"] <= recognition_after) or self.stop_event.is_set():
                recognition = None
            return {"version": self.version, "kind": self.kind, "state": self.state, "message": self.message,
                    "settings": self.settings, "metrics": self.metrics, "frame": frame, "reconnects": self.reconnects,
                    "generation": self.generation,
                    "preview_slots": int(self.latest is not None), "recognition": recognition,
                    "recognition_error": self.recognition_error}

    def close(self):
        self.stop_event.set()
        with self.condition:
            self.latest = self.pending = self.recognition = None
            self.generation += 1
            self.condition.notify_all()
        self.thread.join(timeout=3)


class MonitorSlot:
    def __init__(self):
        self.lock = Lock()
        self.active = None

    def _check_available(self):
        if self.active and self.active.thread.is_alive():
            raise AeroVisionError("Активен другой сеанс FPV-монитора. Остановите его перед новым захватом.")

    def ensure_available(self):
        with self.lock:
            self._check_available()

    def start(self, factory, kind, *, cleanup=None, processor=None, cadence: Cadence = "balanced"):
        with self.lock:
            self._check_available()
            self.active = Monitor(factory, kind, cleanup=cleanup, processor=processor, cadence=cadence)
            self.active.thread.start()
            return self.active.id

    def get(self, identity):
        with self.lock:
            return self.active if self.active and self.active.id == identity else None

    def close(self, identity=None):
        with self.lock:
            active = self.active
            if active is None or (identity is not None and active.id != identity):
                return
        active.close()
        with self.lock:
            if self.active is active and not active.thread.is_alive():
                self.active = None
