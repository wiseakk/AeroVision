from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np

from aerovision.capture import Packet
from aerovision.capabilities import studio_capabilities
from aerovision.config import ROOT, Settings, SimulationOptions
from aerovision.fpv import MonitorSlot
from aerovision.studio import create_app
from aerovision.simulator import sequence


class SyntheticSource:
    settings = {"width": 64, "height": 32, "fps": 40}
    def __init__(self):
        self.opened = self.frames = 0
        self.closed = Event()
        self.frame = np.full((32, 64, 3), 120, np.uint8)

    @contextmanager
    def open(self):
        self.opened += 1
        try:
            yield self
        finally:
            self.closed.set()

    def read(self, stop):
        if stop.wait(.025):
            return None
        self.frames += 1
        return Packet(self.frame, monotonic(), self.frames)


class LiveCaptureTests(unittest.TestCase):
    def test_slow_recognizer_does_not_stop_preview_and_uses_same_source(self):
        source, slot = SyntheticSource(), MonitorSlot()
        ocr_started, release = Event(), Event()
        processed = []
        def processor():
            def frame(image, index):
                processed.append(index)
                ocr_started.set()
                if not release.wait(2):
                    raise AssertionError("test timed out")
                return {"type": "frame", "index": index}
            return frame
        try:
            identity = slot.start(source.open, "v4l2", processor=processor)
            self.assertTrue(ocr_started.wait(1))
            monitor = slot.get(identity)
            deadline = monotonic() + 1
            view = monitor.view(-1, 0)
            while view["metrics"]["received"] < 6 and monotonic() < deadline:
                view = monitor.view(view["version"], 0, .1)
            self.assertGreaterEqual(view["metrics"]["received"], 6)
            self.assertEqual(len(processed), 1)
            self.assertEqual(source.opened, 1)
            self.assertEqual(view["preview_slots"], 1)
            release.set()
            deadline = monotonic() + 1
            while view.get("recognition") is None and monotonic() < deadline:
                view = monitor.view(view["version"], 0, .1)
            self.assertEqual(view["recognition"]["type"], "frame")
        finally:
            release.set()
            slot.close()
        self.assertTrue(source.closed.wait(1))

    def test_api_rejects_non_local_source_before_open_and_disallows_two_sessions(self):
        source = SyntheticSource()
        with (TemporaryDirectory() as temp,
              patch("aerovision.studio.studio_capabilities", return_value=studio_capabilities("linux")),
              patch("aerovision.studio_additions.camera_source", return_value=source) as factory,
              TestClient(create_app(Settings(data_dir=Path(temp)))) as client):
            self.assertEqual(client.post("/api/fpv/device", json={"path": "rtsp://example.com"}).status_code, 422)
            factory.assert_not_called()
            identity = client.post("/api/fpv/device", json={"path": "/dev/video0"}).json()["id"]
            self.assertEqual(client.post("/api/fpv/device", json={"path": "/dev/video0"}).status_code, 422)
            self.assertEqual(client.get(f"/api/fpv/session/{identity}").headers["cache-control"], "no-store")
            self.assertTrue(client.delete(f"/api/fpv/session/{identity}").json()["stopped"])
            self.assertEqual(source.opened, 1)

    def test_recognizer_failure_keeps_preview_alive(self):
        slot, source = MonitorSlot(), SyntheticSource()
        def processor():
            raise ValueError("model error")
        try:
            with self.assertLogs("aerovision.fpv", level="ERROR"):
                identity = slot.start(source.open, "v4l2", processor=processor)
                monitor = slot.get(identity)
                deadline = monotonic() + 1
                view = monitor.view(-1, 0)
                while (not view.get("recognition_error") or not view["frame"]) and monotonic() < deadline:
                    view = monitor.view(view["version"], 0, .1)
            self.assertEqual(view["state"], "streaming")
            self.assertTrue(view["recognition_error"])
            self.assertIsNotNone(view["frame"])
        finally:
            slot.close()

    def test_camera_session_exercises_real_ocr_with_synthetic_frames(self):
        source = SyntheticSource()
        item = next(sequence(SimulationOptions(level=0)))
        source.frame = item.frame
        with (TemporaryDirectory() as temp,
              patch("aerovision.studio.studio_capabilities", return_value=studio_capabilities("linux")),
              patch("aerovision.studio_additions.camera_source", return_value=source),
              TestClient(create_app(Settings(data_dir=Path(temp), model_dir=ROOT / "models"))) as client):
            response = client.post("/api/fpv/device", json={
                "path": "/dev/video0", "processing": {"device": "cpu"},
            })
            self.assertEqual(response.status_code, 200, response.text)
            identity = response.json()["id"]
            url, version, result = f"/api/fpv/session/{identity}", -1, None
            try:
                end = monotonic() + 5
                while monotonic() < end:
                    data = client.get(url, params={"after": version}).json()
                    self.assertFalse(data["recognition_error"], data)
                    version = data["version"]
                    if result := data["recognition"]:
                        break
                self.assertIsNotNone(result)
                self.assertIn(item.text, [x["text"] for x in result["observations"]])
            finally:
                self.assertTrue(client.delete(url).json()["stopped"])
        self.assertTrue(source.closed.wait(1))

    def test_reconnect_discards_in_flight_result_from_old_source(self):
        first, second = SyntheticSource(), SyntheticSource()
        ocr_started, proceed, disconnect = Event(), Event(), Event()
        slot, epochs = MonitorSlot(), []
        class Failing:
            settings = first.settings

            def read(self, stop):
                if disconnect.is_set():
                    raise InterruptedError("synthetic disconnect")
                return first.read(stop)

        @contextmanager
        def factory():
            if not disconnect.is_set():
                yield Failing()
            else:
                with second.open() as source:
                    yield source

        def processor():
            epoch = len(epochs)
            epochs.append(epoch)
            def process(image, index):
                if epoch == 0:
                    ocr_started.set()
                    if not proceed.wait(2):
                        raise AssertionError("test timed out")
                return {"index": index, "epoch": epoch}
            return process

        monitor = slot.get(slot.start(factory, "v4l2", processor=processor))
        try:
            self.assertTrue(ocr_started.wait(1))
            disconnect.set()
            end = monotonic() + 2
            view = monitor.view(-1, 0)
            while view["reconnects"] == 0 and monotonic() < end:
                view = monitor.view(view["version"], 0, .1)
            self.assertEqual(view["reconnects"], 1)
            proceed.set()
            end = monotonic() + 2
            while view["recognition"] is None and monotonic() < end:
                view = monitor.view(view["version"], 0, .1)
            self.assertEqual(view["recognition"]["epoch"], 1)
            self.assertEqual(epochs, [0, 1])
        finally:
            proceed.set()
            slot.close()

    def test_stop_never_returns_late_native_frame(self):
        entered = Event()
        source = SyntheticSource()
        slot = MonitorSlot()

        def late_read(stop):
            entered.set()
            stop.wait(1)
            return Packet(source.frame, monotonic(), 1)

        source.read = late_read
        monitor = slot.get(slot.start(source.open, "v4l2"))
        self.assertTrue(entered.wait(1))
        slot.close()
        view = monitor.view(-1, 0)
        self.assertIsNone(view["frame"])
        self.assertEqual(view["preview_slots"], 0)

    def test_unexpected_source_failure_is_terminal(self):
        slot = MonitorSlot()

        @contextmanager
        def factory():
            raise RuntimeError("child process bug")
            yield

        with self.assertLogs("aerovision.fpv", level="ERROR"):
            monitor = slot.get(slot.start(factory, "v4l2"))
            try:
                view = monitor.view(-1, 0)
                view = monitor.view(view["version"], 0, .5)
                self.assertEqual(view["state"], "error")
                self.assertIsNone(view["frame"])
            finally:
                slot.close()
