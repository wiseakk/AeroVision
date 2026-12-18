import asyncio
import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

import cv2
import httpx
import numpy as np

from aerovision.config import ProcessingOptions, Settings, SimulationOptions
from aerovision.simulator import sequence
from aerovision.studio import create_app
from aerovision.video_files import synthetic_avi_writer


class VideoPlayerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        processing = ProcessingOptions(device="cpu", detector="yolox", enhance={"enabled": False})
        app = create_app(Settings(data_dir=self.root, max_upload_mib=1, processing=processing))
        self.enterContext(patch("aerovision.player.SWEEP_SECONDS", .02))
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            base_url="http://testserver", transport=httpx.ASGITransport(app=app)))

    async def test_close_while_uploading_prevents_decoder_start(self):
        identity = uuid4().hex

        async def chunks():
            yield b"first"
            response = await self.client.delete("/api/player/" + identity)
            self.assertEqual(response.status_code, 204)
            yield b"last"

        with patch("aerovision.player.open_video") as open_video:
            response = await self.client.post("/api/player?session_id=" + identity, content=chunks())
        self.assertEqual(response.status_code, 409)
        open_video.assert_not_called()

    async def test_native_mjpeg_times_start_at_zero_and_follow_seeks(self):
        path = self.root / "native.avi"
        writer = cv2.VideoWriter(str(path), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"),
                                 5, (160, 120))
        if not writer.isOpened():
            self.skipTest("Нет встроенного кодировщика MJPEG")
        try:
            for value in (20, 85, 145, 210):
                writer.write(np.full((120, 160, 3), value, np.uint8))
        finally:
            writer.release()

        with patch("aerovision.capture.file_capture",
                   lambda file: cv2.VideoCapture(str(file), cv2.CAP_OPENCV_MJPEG)):
            opened = await self.client.post("/api/player?suffix=.avi", content=path.read_bytes())
        data = opened.json()
        self.assertEqual(data["frame"]["pts_ms"], 0)
        for index in (1, 3, 0):
            frame = (await self.client.post(f"/api/player/{data['id']}/frame/{index}?seek=true")).json()
            self.assertEqual(frame["pts_ms"], 200 * index)
            self.assertFalse(frame["variable_rate"])

    async def test_preview_fusion_seek_and_close(self):
        path = self.root / "sample.avi"
        samples = list(sequence(SimulationOptions(level=0, frames=4)))
        height, width = samples[0].frame.shape[:2]
        writer = synthetic_avi_writer(path, 25, (width, height))
        try:
            for sample in samples:
                writer.write(sample.frame)
        finally:
            writer.release()

        with patch("aerovision.player.TemporaryDirectory",
                   side_effect=lambda **kw: TemporaryDirectory(dir=self.root, **kw)):
            response = await self.client.post("/api/player?suffix=.AVI", content=path.read_bytes())
        self.assertEqual(response.status_code, 200, response.text[:200])
        data = response.json()
        self.assertEqual((data["count"], data["fps"], data["frame"]["index"]), (4, 25, 0))
        url = "/api/player/" + data["id"]
        self.assertEqual((await self.client.post(url + "/keepalive")).status_code, 204)
        second = (await self.client.post(url + "/frame/1")).json()
        self.assertEqual(second["observations"][0]["fusion"]["text"], samples[0].text)
        last = await self.client.post(url + "/frame/3")
        self.assertEqual(last.headers["cache-control"], "no-store")
        self.assertEqual(last.json()["pts_ms"], 120)
        self.assertEqual(last.json()["observations"][0]["fusion"]["observations"], 1)
        first = (await self.client.post(url + "/frame/0?seek=true")).json()
        self.assertEqual(first["original"], data["frame"]["original"])
        self.assertEqual(first["observations"][0]["fusion"]["observations"], 1)
        for index in ("-1", "4"):
            self.assertEqual((await self.client.post(url + "/frame/" + index)).status_code, 422)
        self.assertEqual(len(list(self.root.glob("aerovision-player-*"))), 1)
        self.assertEqual((await self.client.delete(url)).status_code, 204)
        self.assertEqual((await self.client.post(url + "/frame/0")).status_code, 410)
        self.assertFalse(list(self.root.glob("aerovision-player-*")))

    async def test_mp4_seeks_return_matching_frames_and_replace_previous_session(self):
        path = self.root / "sample.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
        if not writer.isOpened():
            self.skipTest("Сборка OpenCV без кодировщика MPEG-4")
        try:
            for value in (20, 85, 145, 210):
                writer.write(np.full((120, 160, 3), value, np.uint8))
        finally:
            writer.release()

        async def open_file():
            response = await self.client.post("/api/player?suffix=.mp4", content=path.read_bytes())
            self.assertEqual(response.status_code, 200, response.text[:200])
            return "/api/player/" + response.json()["id"]

        old, current = await open_file(), await open_file()
        self.assertEqual((await self.client.post(old + "/frame/1")).status_code, 410)
        await self.client.delete(old)
        for index, value in ((3, 210), (1, 85), (2, 145), (0, 20)):
            frame = (await self.client.post(current + f"/frame/{index}")).json()
            self.assertEqual((frame["index"], frame["pts_ms"]), (index, index * 100))
            image = base64.b64decode(frame["original"].split(",")[1])
            actual = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
            self.assertAlmostEqual(actual.mean(), value, delta=8)
        with patch("aerovision.player.IDLE_SECONDS", 0):
            async with asyncio.timeout(2):
                while (await self.client.post(current + "/keepalive")).status_code == 204:
                    await asyncio.sleep(.02)
        self.assertEqual((await self.client.post(current + "/frame/0")).status_code, 410)

    async def test_variable_timing_and_overstated_frame_count(self):
        capture = MagicMock()
        capture.get.side_effect = lambda prop: {cv2.CAP_PROP_BACKEND: cv2.CAP_FFMPEG,
                                                cv2.CAP_PROP_FPS: 25, cv2.CAP_PROP_FRAME_COUNT: 20,
                                                cv2.CAP_PROP_POS_MSEC: capture.timestamp}[prop]
        capture.timestamp = 0
        capture.read.return_value = (True, np.zeros((120, 160, 3), np.uint8))
        with patch("aerovision.player.open_video") as open_video:
            open_video.return_value.__enter__.return_value = capture
            opened = await self.client.post("/api/player?suffix=.avi", content=b"fixture")
        url = "/api/player/" + opened.json()["id"]
        capture.timestamp = 200
        frame = (await self.client.post(url + "/frame/1")).json()
        self.assertTrue(frame["variable_rate"])
        self.assertEqual(frame["pts_ms"], 200)
        capture.read.return_value = (False, None)
        end = await self.client.post(url + "/frame/2")
        self.assertEqual(end.json(), {"type": "end", "count": 2})
        capture.read.return_value = (True, np.zeros((120, 160, 3), np.uint8))
        self.assertEqual((await self.client.post(url + "/frame/1?seek=true")).status_code, 422)
        capture.timestamp = 0
        self.assertEqual((await self.client.post(url + "/frame/0?seek=true")).json()["index"], 0)

    async def test_reject_invalid_files_limits_and_foreign_origin(self):
        for body, query, code in ((b"", "", 422), (b"bad", "?options=bad", 422),
                                  (b"#EXTM3U\n", "?suffix=.avi", 422),
                                  (b"x" * (1024**2 + 1), "?suffix=.mp4", 413)):
            response = await self.client.post("/api/player" + query, content=body)
            self.assertEqual(response.status_code, code)
        foreign = {"Origin": "http://example.org"}
        for path in ("", "/id/frame/0", "/id/keepalive"):
            response = await self.client.post("/api/player" + path, headers=foreign)
            self.assertEqual(response.status_code, 403)
        self.assertEqual((await self.client.delete("/api/player/id", headers=foreign)).status_code, 403)
