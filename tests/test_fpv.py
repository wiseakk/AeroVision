"""Регрессии FPV, архивирования и лабораторных маршрутов Studio."""

from contextlib import contextmanager
import errno
from pathlib import Path
import select
import struct
import tempfile
from threading import Event
from time import monotonic
import sys
import unittest
from unittest.mock import patch
from hashlib import sha256
import json
from zipfile import ZipFile

import cv2
import numpy as np
from fastapi.testclient import TestClient

from aerovision.config import CameraOptions, Settings
from aerovision.domain import AeroVisionError
from aerovision.fpv import Measurements, MonitorSlot, Replay
from aerovision.studio import create_app
from aerovision.capture import Packet

if sys.platform == "linux":
    from aerovision.v4l2 import DeviceSource, KernelSource, META_CAPTURE, STREAMING, VIDEO_CAPTURE, VIDEO_CAPTURE_MPLANE
    from aerovision.v4l2 import classification, decode_payload, v4l2_inventory
from scripts.archive_research import create, restore, verify
from scripts.fpv_stability import fixture


class TestSignal(unittest.TestCase):
    def test_quality_events_count_crossing_once_and_reset_on_missing_image(self):
        monitor = Measurements()
        bright, dark = np.full((24, 35, 3), 130, np.uint8), np.zeros((24, 35, 3), np.uint8)
        for index in range(35):
            state = monitor.observe(Packet(bright, index / 25, index))
        self.assertGreater(state["freeze_ms"], 1000)
        self.assertEqual(monitor.freeze_events, 1)
        for index in range(35, 70):
            state = monitor.observe(Packet(dark, index / 25, index))
        self.assertGreater(state["black_ms"], 1000)
        self.assertEqual(monitor.black_events, 1)
        self.assertEqual(state["freeze_ms"], 0)
        self.assertIsNone(monitor.observe(Packet(None, 2.8, 70)))
        self.assertEqual(monitor.invalid, 1)
        self.assertEqual(monitor.observe(Packet(dark, 2.84, 71))["black_ms"], 0)

    def test_timestamp_statistics_and_wrapped_sequence_without_invented_gap(self):
        monitor = Measurements()
        self.assertIsNone(monitor.snapshot()["sequence_gaps"])
        for moment, serial in ((1.0, 0xFFFFFFFE), (1.01, 1), (1.03, 1)):
            monitor.observe(Packet(None, moment, serial))
        self.assertEqual(monitor.snapshot()["sequence_gaps"], 2)
        self.assertAlmostEqual(monitor.snapshot()["interval_std_ms"], 5)
        monitor.reset_connection()
        monitor.observe(Packet(None, 8, 100))
        self.assertEqual(monitor.snapshot()["sequence_gaps"], 2)
        self.assertIsNone(monitor.snapshot()["fps"])

    @unittest.skipUnless(sys.platform == "linux", "V4L2")
    def test_capture_metadata_and_permission(self):
        self.assertEqual(classification(META_CAPTURE), "metadata")
        self.assertEqual(classification(VIDEO_CAPTURE), "capture")
        self.assertEqual(classification(VIDEO_CAPTURE_MPLANE), "multiplanar")
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "video0").touch()
            with patch("aerovision.v4l2.os.open", side_effect=PermissionError(errno.EACCES, "")):
                entry, = v4l2_inventory(root=Path(directory))
            self.assertEqual(entry["kind"], "inaccessible")
            self.assertIn("разрешения", entry["error"])

    @unittest.skipUnless(sys.platform == "linux", "V4L2")
    def test_device_reconnect_reidentifies_node_without_switching_camera(self):
        first = {"path": "/dev/video0", "identity": "usb-a", "error": None, "streamable": True}
        second = first | {"path": "/dev/video2"}
        other = first | {"identity": "usb-b"}
        with patch("aerovision.v4l2.v4l2_inventory", side_effect=[[first], [other], [other, second]]):
            adapter = DeviceSource("/dev/video0", CameraOptions())
            with self.assertRaisesRegex(AeroVisionError, "переподключения"):
                adapter.open()
            self.assertEqual(adapter.open().path, Path("/dev/video2"))

    @unittest.skipUnless(sys.platform == "linux", "V4L2")
    def test_yuyv_stride_and_truncated_buffer(self):
        row = bytes([16, 128, 235, 128, 99, 99])
        image = decode_payload(row * 2, 2, 2, 6, "YUYV")
        self.assertEqual(image.shape, (2, 2, 3))
        self.assertLess(float(image[:, 0].mean()), 10)
        self.assertGreater(float(image[:, 1].mean()), 240)
        self.assertIsNone(decode_payload(row, 2, 2, 6, "YUYV"))
        self.assertIsNone(decode_payload(b"corrupt", 20, 20, 0, "MJPG"))

    @unittest.skipUnless(sys.platform == "linux", "V4L2")
    def test_kernel_source_reports_negotiated_values_and_closes_mmaps(self):
        requests, released = [], []
        raw = bytes([16, 128, 235, 128]) * 32

        @contextmanager
        def fake_open(*args, **kwargs):
            yield 12
            released.append("fd")

        @contextmanager
        def fake_map(*args, **kwargs):
            yield raw
            released.append("mmap")

        def driver(fd, request, data, **kwargs):
            requests.append(request)
            if request == 5:
                struct.pack_into("=5I", data, 8, 8, 8, int.from_bytes(b"YUYV", "little"), 1, 16)
            elif request == 22:
                self.assertEqual(struct.unpack_from("=2I", data, 12), (100, 2997))
            elif request == 21:
                struct.pack_into("=2I", data, 12, 1, 24)
            elif request == 8:
                struct.pack_into("=I", data, 0, 1)
            elif request == 9:
                struct.pack_into("=I", data, 72, len(raw))
            elif request == 17:
                struct.pack_into("=I", data, 8, len(raw))
                struct.pack_into("=I", data, 56, 73)
            return data

        with (patch("aerovision.v4l2.opened", fake_open), patch("aerovision.v4l2.mmap.mmap", fake_map),
              patch("aerovision.v4l2.capability", return_value=("uvcvideo", "receiver", "usb", VIDEO_CAPTURE | STREAMING)),
              patch("aerovision.v4l2.ioctl", driver), patch("aerovision.v4l2.select.poll") as poll):
            poll.return_value.poll.return_value = [(12, select.POLLIN)]
            with KernelSource(Path("/dev/video0"), CameraOptions(fps=29.97), None) as source:
                packet = source.read(Event())
                self.assertEqual(source.settings["fps"], 24)
                self.assertEqual(packet.image.shape, (8, 8, 3))
                self.assertEqual(packet.sequence, 73)
        self.assertEqual(requests[-3:], [17, 15, 19])
        self.assertEqual(released, ["mmap", "fd"])


class TestFPVRoutes(unittest.TestCase):
    def test_model_free_replay_bad_files_and_session_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "input.avi"
            fixture(video)
            app = create_app(Settings(data_dir=root / "data", model_dir=root / "missing", experimental_ocr=root / "missing.onnx"))
            with TestClient(app) as client:
                self.assertEqual(client.get("/api/settings").json()["version"], "1.0.0rc1")
                self.assertIn("devices", client.get("/api/fpv/devices").json())
                hardware_available = client.get("/api/settings").json()["capabilities"]["live_preview"]
                self.assertEqual(client.post("/api/fpv/device", json={"path": "/dev/video999999"}).status_code,
                                 422 if hardware_available else 501)
                self.assertEqual(client.get("/physical-tool/api/session").json()["count"], 0)
                self.assertEqual(client.get("/physical-tool/assets/physical.js").status_code, 200)
                identity = client.post("/api/fpv/replay?scenario=drops&loop=true", content=video.read_bytes()).json()["id"]

                def wait(target, state, after=-1, frame_after=0):
                    deadline = monotonic() + 4
                    while monotonic() < deadline:
                        report = client.get(f"/api/fpv/session/{target}", params={"after": after, "frame_after": frame_after}).json()
                        after = report["version"]
                        if (report["state"] == state and
                                (state != "streaming" or (report["frame"] and report["metrics"]["sequence_gaps"]))):
                            return report
                    self.fail(f"Не дождались состояния {state}.")

                snapshot = wait(identity, "streaming")
                self.assertEqual(snapshot["settings"]["width"], 480)
                self.assertGreaterEqual(snapshot["metrics"]["sequence_gaps"], 3)
                self.assertTrue(snapshot["frame"]["image"].startswith("data:image/jpeg;base64,"))
                self.assertEqual(client.post("/api/fpv/replay", content=b"another").status_code, 422)
                self.assertTrue(client.delete(f"/api/fpv/session/{identity}").json()["stopped"])
                self.assertEqual(client.get(f"/api/fpv/session/{identity}").status_code, 404)
                invalid = client.post("/api/fpv/replay", content=b"damaged video").json()["id"]
                self.assertIn("повреждён", wait(invalid, "error")["message"])

    def test_test_adapter_uses_same_read_contract_across_scripted_faults(self):
        class Immediate(Event):
            def wait(self, timeout=None):
                return self.is_set()

        with tempfile.TemporaryDirectory() as temp:
            clip = Path(temp) / "fixture.avi"
            fixture(clip)
            source = Replay(clip, "mixed", loop=True)
            observed = {}
            interruption = False
            while len(observed) < 109:
                try:
                    with source.open() as stream:
                        for _ in range(113):
                            packet = stream.read(Immediate())
                            observed[packet.sequence] = packet.image
                            if len(observed) >= 109:
                                break
                except InterruptedError:
                    interruption = True
            self.assertTrue(interruption)
            self.assertNotIn(16, observed)
            self.assertIsNone(observed[28])
            self.assertTrue(np.array_equal(observed[51], observed[54]))
            self.assertFalse(observed[109].any())

    def test_lease_closes_source_when_client_disappears(self):
        opened, closed = Event(), Event()

        @contextmanager
        def factory():
            class TestSource:
                settings = {}
                def read(self, stop):
                    stop.wait(.01)
                    return Packet(None, monotonic(), None)

            opened.set()
            try:
                yield TestSource()
            finally:
                closed.set()

        from aerovision.fpv import Monitor
        monitor = Monitor(factory, "replay", lease_seconds=.12)
        monitor.thread.start()
        self.assertTrue(opened.wait(1))
        self.assertTrue(closed.wait(2))
        monitor.close()
        self.assertFalse(monitor.thread.is_alive())

    def test_laboratory_infers_with_available_frozen_models(self):
        settings = Settings()
        if not (settings.model_dir / "eslav.onnx").is_file() or not settings.experimental_ocr.is_file():
            self.skipTest("Требуются веса Studio и экспериментальный ONNX 0.4.")
        from research.ocr_training.data import read_image, load_manifest
        cards = Path("data/ocr-training")
        if not (cards / "test" / "manifest.json").is_file():
            self.skipTest("Требуется воспроизводимая карточка OCR 0.4.")
        item = next(item for item in load_manifest(cards, "test")["samples"] if item["text"])
        image = read_image(cards / "test", item)
        ok, png = cv2.imencode(".png", image)
        self.assertTrue(ok)
        with tempfile.TemporaryDirectory() as temp, TestClient(create_app(Settings(data_dir=Path(temp)))) as client:
            response = client.post("/api/model-lab", content=png.tobytes(), params={"device": "cpu", "reference": item["text"]})
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(result["reference"], item["text"])
            self.assertEqual(result["physical_fpv"], "NOT RUN")
            self.assertIsNotNone(result["agreement"])
            for model in result["models"]:
                self.assertNotIn("error", model)
                self.assertEqual(model["device"], "cpu")
                self.assertGreater(model["latency_ms"], 0)
                if model["accepted"]:
                    self.assertIsNotNone(model["score_calibrated"])


class TestArchive(unittest.TestCase):
    def test_rejects_untrusted_paths_and_changed_archive_members(self):
        blob = b"fixture"
        data = {"sha256": sha256(blob).hexdigest(), "bytes": len(blob)}
        with tempfile.TemporaryDirectory() as directory, patch("scripts.archive_research.REQUIRED", {"some/file"}):
            root = Path(directory)
            path = root / "archive.zip"
            for other, expected in (("../outside", "Недопустимый путь"), (None, "Контрольная сумма")):
                files = {"some/file": data}
                if other is not None:
                    files[other] = data
                with ZipFile(path, "w") as archive:
                    archive.writestr("archive-manifest.json", json.dumps({"schema": 1, "files": files}))
                    archive.writestr("some/file", blob if other else b"altered")
                    if other:
                        archive.writestr(other, blob)
                with self.assertRaisesRegex(ValueError, expected):
                    restore(path, root / "restore")
                self.assertFalse((root / "outside").exists())
                self.assertFalse((root / "restore/some/file").exists())

    def test_roundtrip_rejects_modifying_existing_file(self):
        with tempfile.TemporaryDirectory() as directory, patch("scripts.archive_research.REQUIRED", {"some/file"}):
            root = Path(directory)
            item = root / "source/some/file"
            item.parent.mkdir(parents=True)
            item.write_bytes(b"manifest sample")
            package = root / "archive.zip"
            self.assertEqual(create(root / "source", package)["files"], 1)
            self.assertEqual(verify(package)["files"], 1)
            target = root / "restored"
            self.assertEqual(restore(package, target)["restored"], 1)
            self.assertEqual(restore(package, target)["restored"], 0)
            (target / "some/file").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "отличается"):
                restore(package, target)
            self.assertEqual((target / "some/file").read_bytes(), b"changed")
