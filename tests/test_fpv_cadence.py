from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from pydantic import ValidationError

from aerovision.capabilities import studio_capabilities
from aerovision.capture import Packet
from aerovision.config import ProcessingOptions, Settings
from aerovision.fpv import Monitor, MonitorSlot, recognition_delay
from aerovision.studio import create_app


class CadenceTests(unittest.TestCase):
    def test_existing_settings_default_to_balanced(self):
        self.assertEqual(ProcessingOptions().cadence, "balanced")
        with self.assertRaises(ValidationError):
            ProcessingOptions(cadence="unsupported")

    def test_delay_accounts_for_cost_and_bounds_slow_frames(self):
        for mode, fps, duty in (("eco", 5, .5), ("balanced", 15, .8)):
            with self.subTest(mode=mode):
                self.assertAlmostEqual(.02 + recognition_delay(mode, .02), 1 / fps)
                self.assertAlmostEqual(.12 + recognition_delay(mode, .12), .12 / duty)
                self.assertAlmostEqual(recognition_delay(mode, 2.), 1 / fps)
        self.assertEqual(recognition_delay("max", .001), 0)
        self.assertEqual(recognition_delay("max", 2.), 0)

    def test_worker_subtracts_analysis_time_from_eco_period(self):
        monitor = Monitor(None, "replay", cadence="eco", processor=lambda: lambda image, index: {"index": index})
        monitor.pending = (0, 1, object())
        with (patch("aerovision.fpv.monotonic", side_effect=[10., 10.02]),
              patch.object(monitor.stop_event, "wait", side_effect=lambda delay: monitor.stop_event.set()) as pause):
            monitor.worker.start()
            monitor.worker.join(1)
            with monitor.condition:
                monitor.stop_event.set()
                monitor.condition.notify_all()
            monitor.worker.join(1)
        pause.assert_called_once()
        self.assertAlmostEqual(pause.call_args.args[0], .18)

    def test_busy_worker_skips_to_latest_and_slot_can_restart(self):
        slot = MonitorSlot()
        for cadence in ("eco", "balanced", "max"):
            with self.subTest(cadence=cadence):
                source = Burst()
                monitor = slot.get(slot.start(lambda: nullcontext(source), "replay",
                                              processor=lambda: source.analyze, cadence=cadence))
                try:
                    self.assertEqual(monitor.cadence, cadence)
                    self.assertTrue(source.sent.wait(2))
                    self.assertEqual(source.analyzed, [1])
                    self.assertEqual(monitor.preview_count, 20)
                    source.release.set()
                    self.assertTrue(source.done.wait(2))
                    self.assertEqual(source.analyzed, [1, 20])
                finally:
                    source.release.set()
                    slot.close()
                self.assertIsNone(slot.get(monitor.id))
                self.assertFalse(monitor.thread.is_alive())
                self.assertFalse(monitor.worker.is_alive())
                self.assertIsNone(monitor.latest)
                self.assertIsNone(monitor.pending)
                self.assertIsNone(monitor.recognition)

    def test_both_camera_routes_forward_cadence(self):
        with (TemporaryDirectory() as temp,
              patch("aerovision.studio.studio_capabilities", return_value=studio_capabilities("linux")),
              patch("aerovision.studio_additions.camera_source"),
              patch("aerovision.studio.camera_source"),
              patch("aerovision.studio.MonitorSlot") as factory,
              TestClient(create_app(Settings(data_dir=Path(temp)))) as client):
            slot = factory.return_value
            slot.start.return_value = "mock"
            slot.get.return_value.view.return_value = {"state": "ended", "version": 1, "recognition_error": None}
            response = client.post("/api/fpv/device", json={"path": "/dev/video0", "processing": {"cadence": "eco"}})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(slot.start.call_args.kwargs["cadence"], "eco")
            response = client.post("/api/camera/0", json={"camera": {}, "processing": {"cadence": "max"}})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(slot.start.call_args.kwargs["cadence"], "max")


class Burst:
    """Отправляет 19 новых кадров, пока первый обрабатывается."""

    settings = {}

    def __init__(self):
        self.index = 0
        self.analyzed = []
        self.started, self.sent, self.release, self.done = Event(), Event(), Event(), Event()

    def read(self, stop):
        if self.index == 1 and not self.started.wait(2):
            raise AssertionError("Анализ не начался")
        if self.index == 20:
            self.sent.set()
            stop.wait(3)
            return None
        self.index += 1
        return Packet(np.full((16, 16, 3), self.index, np.uint8), monotonic(), self.index)

    def analyze(self, image, index):
        self.analyzed.append(index)
        if index == 1:
            self.started.set()
            if not self.release.wait(3):
                raise AssertionError("Не завершилась отправка кадров")
        else:
            self.done.set()
        return {"index": index}
