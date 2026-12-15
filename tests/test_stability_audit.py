"""Регрессии конкурирующего захвата, отмены HTTP и временных файлов Studio."""

from contextlib import contextmanager
import errno
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
import sys
import unittest
from unittest.mock import Mock, patch

import anyio
import cv2
import numpy as np
from fastapi.testclient import TestClient

from aerovision.capture import open_video, reserve_camera
from aerovision.config import CameraOptions, Settings
from aerovision.domain import AeroVisionError
from aerovision.fpv import MonitorSlot
from aerovision.studio import VideoStream, create_app
from aerovision.capture import Packet

if sys.platform == "linux":
    from aerovision.linux_camera import VideoDevice
    from aerovision.v4l2 import KernelSource
from research.ocr_validation.physical import create_app as physical_app


class CaptureOwnershipTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "V4L2")
    def test_same_bus_cannot_open_in_both_backends_and_release_unlocks(self):
        old = Path("/dev/video0")
        new = Path("/dev/video3")
        bus = "usb-audit"
        info = VideoDevice(str(old), "учебный узел", "uvcvideo", bus, None)
        capture = Mock()
        capture.isOpened.return_value = True
        with (patch("aerovision.capture.inspect_device", return_value=info),
              patch("aerovision.capture.cv2.VideoCapture", return_value=capture) as opencv,
              patch("aerovision.v4l2.opened") as opened):
            with open_video(old, CameraOptions()):
                with self.assertRaisesRegex(AeroVisionError, "занято другим сеансом"):
                    with KernelSource(new, CameraOptions(), None, bus):
                        self.fail("Драйвер не должен открываться.")
                opened.assert_not_called()
            capture.release.assert_called_once()
            with reserve_camera(new, bus):
                with self.assertRaisesRegex(AeroVisionError, "занято другим сеансом"):
                    with open_video(old, CameraOptions()):
                        self.fail("OpenCV не должен открываться.")
                opencv.assert_called_once()
            with open_video(old, CameraOptions()):
                pass
            self.assertEqual(capture.release.call_count, 2)

    @unittest.skipUnless(sys.platform == "linux", "V4L2")
    def test_failed_open_releases_studio_reservation(self):
        path = Path("/dev/video0")
        bus = "usb-audit"
        source = KernelSource(path, CameraOptions(), None, bus)
        with patch("aerovision.v4l2.opened", side_effect=OSError(errno.EBUSY, "busy")):
            with self.assertRaises(OSError):
                with source:
                    self.fail("Драйвер должен отказать в открытии.")
        with reserve_camera(path, bus):
            pass

    @unittest.skipUnless(sys.platform == "linux", "V4L2")
    def test_busy_http_error_precedes_model_loading(self):
        camera = Path("/dev/video101")
        bus = "usb-busy-test"
        info = VideoDevice(str(camera), "тест", "uvcvideo", bus, None)
        with (TemporaryDirectory() as directory,
              patch("aerovision.capture.inspect_device", return_value=info),
              TestClient(create_app(Settings(data_dir=Path(directory), model_dir=Path(directory) / "missing"))) as client):
            with reserve_camera(camera, bus):
                report = client.post("/api/camera/101", json={"camera": {}, "processing": {}}).json()
            self.assertEqual(report["type"], "error")
            self.assertIn("занято другим сеансом Studio", report["message"])

    @unittest.skipUnless(sys.platform == "linux", "V4L2")
    def test_native_read_distinguishes_timeout_stop_and_unplug(self):
        source = KernelSource(Path("/dev/video0"), CameraOptions(), None)
        source.poller = Mock()
        source.poller.poll.return_value = []
        with patch("aerovision.v4l2.monotonic", side_effect=[100, 100.1, 101.9, 102]):
            with self.assertRaisesRegex(AeroVisionError, "Нет кадров"):
                source.read(Event())
        self.assertEqual(source.poller.poll.call_count, 2)
        stop = Event()
        stop.set()
        self.assertIsNone(source.read(stop))
        with patch("aerovision.v4l2.select.POLLHUP", 16):
            source.poller.poll.return_value = [(7, 16)]
            with self.assertRaises(OSError) as caught:
                source.read(Event())
        self.assertEqual(caught.exception.errno, errno.ENODEV)

    def test_stop_does_not_hold_monitor_slot_lock_while_waiting_for_driver(self):
        slot = MonitorSlot()
        started, release, queried = Event(), Event(), Event()

        @contextmanager
        def factory():
            class Driver:
                settings = {}
                def read(self, stop):
                    started.set()
                    release.wait(2)
                    return None

            yield Driver()

        identity = slot.start(factory, "v4l2")
        self.assertTrue(started.wait(1))
        monitor = slot.get(identity)
        stopping = Thread(target=slot.close, args=(identity,), daemon=True)
        stopping.start()
        self.assertTrue(monitor.stop_event.wait(1))

        def get_slot():
            slot.get(identity)
            queried.set()

        query = Thread(target=get_slot, daemon=True)
        query.start()
        try:
            self.assertTrue(queried.wait(.4))
            with self.assertRaisesRegex(AeroVisionError, "Активен другой сеанс"):
                slot.start(factory, "v4l2")
        finally:
            release.set()
            query.join(timeout=2)
            stopping.join(timeout=2)
        self.assertIsNone(slot.get(identity))

    def test_multiple_disconnects_in_one_session_release_and_reopen(self):
        opened, closed = [], []
        image = np.full((24, 32, 3), 180, np.uint8)
        slot = MonitorSlot()

        @contextmanager
        def factory():
            connection = len(opened)
            opened.append(connection)

            class Driver:
                settings = {}
                delivered = False

                def read(self, stop):
                    if not self.delivered:
                        self.delivered = True
                        return Packet(image, monotonic(), 0)
                    if connection < 3:
                        raise InterruptedError("учебный разрыв")
                    stop.wait(.1)
                    return None if stop.is_set() else Packet(image, monotonic(), 1)

            try:
                yield Driver()
            finally:
                closed.append(connection)

        identity = slot.start(factory, "replay")
        monitor = slot.get(identity)
        deadline = monotonic() + 6
        settings = {"version": -1}
        try:
            while monotonic() < deadline:
                settings = monitor.view(settings["version"], 0, wait=.2)
                if settings["reconnects"] == 3 and settings["state"] == "streaming" and settings["frame"]:
                    break
            else:
                self.fail("Источник не восстановился после третьего разрыва.")
            self.assertEqual(opened, [0, 1, 2, 3])
            self.assertEqual(closed, [0, 1, 2])
            self.assertIsNotNone(slot.get(identity))
        finally:
            slot.close(identity)
        self.assertEqual(closed, [0, 1, 2, 3])


class StreamCleanupTests(unittest.IsolatedAsyncioTestCase):
    async def test_send_failure_closes_iterator_before_response_returns(self):
        finished = Event()

        def frames():
            try:
                yield {"type": "frame"}
            finally:
                finished.set()

        temporary = TemporaryDirectory()
        path = Path(temporary.name)
        response = VideoStream(frames(), temporary)

        async def send(message):
            if message["type"] == "http.response.body":
                raise BrokenPipeError

        async def receive():
            raise AssertionError("ASGI 2.4 сообщает об отключении через send.")

        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        self.assertTrue(finished.is_set())
        self.assertFalse(path.exists())

    async def test_disconnect_during_send_closes_iterator_and_upload(self):
        finished = Event()
        sending = anyio.Event()

        def frames():
            try:
                yield {"type": "frame"}
            finally:
                finished.set()

        temporary = TemporaryDirectory()
        path = Path(temporary.name)

        async def send(message):
            if message["type"] == "http.response.body":
                sending.set()
                await anyio.sleep_forever()

        async def receive():
            await sending.wait()
            return {"type": "http.disconnect"}

        with anyio.fail_after(2):
            await VideoStream(frames(), temporary)({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
        self.assertTrue(finished.is_set())
        self.assertFalse(path.exists())

    async def test_upload_client_disconnect_removes_incomplete_temp_file(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scratch = root / "uploads"
            scratch.mkdir()
            app = create_app(Settings(data_dir=root / "studio"))
            events = iter([{"type": "http.request", "body": b"partial", "more_body": True},
                           {"type": "http.disconnect"}])
            statuses = []

            async def receive():
                return next(events)

            async def send(message):
                if message["type"] == "http.response.start":
                    statuses.append(message["status"])

            with patch("aerovision.studio_additions.TemporaryDirectory",
                       side_effect=lambda **kw: TemporaryDirectory(dir=scratch, **kw)):
                scope = {"type": "http", "path": "/api/fpv/replay", "method": "POST", "scheme": "http",
                         "query_string": b"", "headers": [(b"host", b"127.0.0.1")]}
                await app(scope, receive, send)
            self.assertEqual(statuses, [400])
            self.assertEqual(list(scratch.iterdir()), [])


class PhysicalPendingTests(unittest.TestCase):
    def test_cancelled_photo_is_discarded_and_staging_is_bounded(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pending = root / "temp"
            app = physical_app(root / "session", pending)
            image = cv2.imencode(".png", np.full((30, 70, 3), 220, np.uint8))[1].tobytes()
            header = {"Content-Type": "application/octet-stream"}
            with TestClient(app, base_url="http://127.0.0.1") as client, patch("research.ocr_validation.physical.MAX_PENDING", 1):
                token = client.post("/api/photo", headers=header, content=image).json()["token"]
                self.assertEqual(client.post("/api/photo", headers=header, content=image).status_code, 429)
                self.assertEqual(client.delete("/api/photo/" + token).status_code, 204)
                self.assertEqual(client.get("/api/photo/" + token).status_code, 404)
                self.assertEqual(list(pending.iterdir()), [])
                self.assertEqual(client.post("/api/photo", headers=header, content=image).status_code, 200)
                with patch("research.ocr_validation.physical.time", return_value=1e12):
                    self.assertEqual(client.post("/api/photo", headers=header, content=image).status_code, 200)
                self.assertEqual(len(list(pending.iterdir())), 1)
