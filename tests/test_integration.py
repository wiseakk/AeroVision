import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
import zipfile

import cv2
import httpx

from aerovision.config import ProcessingOptions, Settings, SimulationOptions
from aerovision.domain import intersection_over_union
from aerovision.pipeline import DETECTOR_FILE, OCR_DICTIONARY, OCR_FILE, Pipeline
from aerovision.simulator import sequence, write_fixture
from aerovision.studio import create_app


class StudioIntegration(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.model_dir = Settings.load().model_dir
        missing = [file for file in (DETECTOR_FILE, OCR_FILE, OCR_DICTIONARY)
                   if not (cls.model_dir / file).is_file()]
        if missing:
            raise RuntimeError(f"Выполните scripts/fetch_models.sh. Не найдены файлы: {missing}")
        cls.processing = ProcessingOptions(device="cpu", detector="yolox", enhance={"enabled": False})
        settings = Settings(model_dir=cls.model_dir, data_dir=cls.root, processing=cls.processing, max_upload_mib=1)
        cls.app = create_app(settings)

    async def asyncSetUp(self):
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            base_url="http://testserver", transport=httpx.ASGITransport(app=self.app),
        ))

    def test_01_models_read_russian_layouts(self):
        pipeline = Pipeline(self.model_dir, self.processing)
        options = SimulationOptions(level=0, frames=1)
        samples = []
        for clip in range(12):
            sample = next(sequence(options, clip=clip))
            if not any(len(item.text) == len(sample.text) for item in samples):
                samples.append(sample)
        self.assertEqual({len(item.text) for item in samples}, {8, 9})
        for sample in samples:
            with self.subTest(reference=sample.text):
                result = pipeline.process(sample.frame)
                self.assertTrue(any(
                    observation.reading.text == sample.text
                    and intersection_over_union(observation.detection.box, sample.box) >= .5
                    for observation in result.observations
                ), result.observations)

    async def test_02_image_processing_and_bad_uploads(self):
        sample = next(sequence(SimulationOptions(level=0)))
        _, image = cv2.imencode(".png", sample.frame)
        response = await self.client.post("/api/process/image?suffix=.png", content=image.tobytes())
        self.assertEqual(response.status_code, 200, response.text[:300])
        output = response.json()
        self.assertEqual(output["device"], "cpu")
        self.assertEqual(output["observations"][0]["text"], sample.text)
        self.assertTrue(output["original"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(output["original"], output["enhanced"])
        self.assertEqual((await self.client.post("/api/process/image", content=b"invalid")).status_code, 422)
        self.assertEqual((await self.client.post("/api/process/image", content=b"x" * (1024**2 + 1))).status_code, 413)
        self.assertEqual((await self.client.post("/api/process/image?options=invalid", content=b"1")).status_code, 422)

    async def test_image_diagnostics_return_exact_crops_and_token_scores(self):
        sample = next(sequence(SimulationOptions(level=0)))
        _, image = cv2.imencode(".png", sample.frame)
        normal = await self.client.post("/api/process/image?suffix=.png", content=image.tobytes())
        response = await self.client.post("/api/process/image?suffix=.png&diagnostics=true", content=image.tobytes())
        self.assertTrue(response.json()["diagnostic_mode"])
        observation = response.json()["observations"][0]
        self.assertNotIn("diagnostics", normal.json()["observations"][0])
        self.assertTrue(observation["confirmed_detection"])
        self.assertEqual(observation["text"], sample.text)
        diagnostic = observation["diagnostics"]
        for key in ("crop_original", "crop_processed"):
            self.assertTrue(diagnostic[key].startswith("data:image/png;base64,"))
        fields = diagnostic["original"]["trials"][0]["fields"]
        self.assertEqual([field["name"] for field in fields], ["main", "region"])
        self.assertTrue(all(field["characters"] for field in fields))
        self.assertEqual("".join(glyph["symbol"] for glyph in fields[0]["characters"]), fields[0]["raw"])

    async def test_03_video_decodes_and_fuses_real_frames(self):
        fixture = self.root / "video-fixture.zip"
        write_fixture(fixture, SimulationOptions(level=0, frames=4), video=True)
        with zipfile.ZipFile(fixture) as archive:
            media = archive.read("signal.avi")
            reference = json.loads(archive.read("truth.json"))["reference"]
        response = await self.client.post("/api/process/video?suffix=.avi", content=media)
        payload = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual(response.status_code, 200)
        self.assertEqual([frame["type"] for frame in payload], ["frame"] * 4 + ["end"])
        self.assertEqual([frame["index"] for frame in payload[:-1]], [0, 1, 2, 3])
        self.assertEqual(payload[0]["source_fps"], 25)
        self.assertIsNone(payload[0]["observations"][0]["fusion"]["text"])
        self.assertEqual(payload[-2]["observations"][0]["fusion"]["text"], reference)
        self.assertGreater(payload[-2]["latency_ms"], 0)

    async def test_04_studio_lab_and_unavailable_camera(self):
        self.assertIn("AeroVision Studio", (await self.client.get("/")).text)
        self.assertEqual((await self.client.get("/api/settings")).status_code, 200)
        self.assertIsInstance((await self.client.get("/api/devices")).json(), list)
        response = await self.client.post("/api/lab/preview", json={
            "simulation": {"level": 0}, "processing": self.processing.model_dump(),
        })
        data = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["baseline"]["observations"][0]["display_text"], data["truth"])
        self.assertTrue(data["enhance"]["crop_enhanced"].startswith("data:image/jpeg;base64,"))
        missing_camera = await self.client.post("/api/camera/9999", json={
            "camera": {"width": 480, "height": 320, "fps": 25}, "processing": self.processing.model_dump(),
        })
        self.assertEqual(json.loads(missing_camera.text)["type"], "error")

    async def test_05_benchmark_persists_actual_metrics_and_exports(self):
        processing = self.processing.model_dump()
        processing["enhance"]["enabled"] = True
        response = await self.client.post("/api/benchmark", json={
            "seed": 42, "clips": 1, "frames": 2, "levels": [0], "processing": processing,
        })
        self.assertEqual(response.status_code, 202)
        end = monotonic() + 15
        while monotonic() < end:
            job = (await self.client.get("/api/benchmark/status")).json()
            if job["state"] != "running":
                break
            await asyncio.sleep(.05)
        self.assertEqual(job["state"], "finished", job)
        run_id = job["run_id"]
        report = (await self.client.get(f"/api/benchmark/{run_id}/export/json")).json()
        self.assertEqual(report["rows"][0]["processed"], 4)
        self.assertEqual(report["rows"][0]["negative"], 2)
        self.assertEqual(report["rows"][0]["exact_match"], 1)
        self.assertEqual(report["rows"][0]["fusion_exact"], 1)
        self.assertGreater(report["peak_ram_mib"], 0)
        self.assertEqual(len(report["model_sha256"]), 3)
        csv = await self.client.get(f"/api/benchmark/{run_id}/export/csv")
        self.assertEqual(len(csv.text.splitlines()), 3)
        self.assertEqual((await self.client.get("/api/benchmark/history")).json()[0]["id"], run_id)

    async def test_06_missing_model_has_operator_message(self):
        app = create_app(Settings(model_dir=self.root / "absent", data_dir=self.root))
        async with httpx.AsyncClient(base_url="http://testserver", transport=httpx.ASGITransport(app=app)) as client:
            response = await client.post("/api/sample", json=self.processing.model_dump())
            self.assertEqual(response.status_code, 422)
            self.assertIn("fetch_models.sh", response.json()["detail"])
            self.assertEqual((await client.get("/")).status_code, 200)


if __name__ == "__main__":
    unittest.main()
