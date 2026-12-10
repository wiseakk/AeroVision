"""Регрессии калибровки и локального импорта учебных макетов."""

from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from research.ocr.models import Prediction
from research.ocr_validation.calibrate import accepted_values, fit_logistic, reliability, risk_coverage, sigmoid
from research.ocr_validation.physical import create_app, decode_photo, physical_evaluation, verify


class CalibrationTests(unittest.TestCase):
    def test_exact_string_event_includes_false_reads_and_excludes_refusals(self):
        rows = [{"accepted": "A307BX00", "reference": "A307BX00", "score": .9},
                {"accepted": "A307BX00", "reference": None, "score": .8},
                {"accepted": None, "reference": "A307BX00", "score": .99}]
        score, actual = accepted_values(rows)
        np.testing.assert_array_equal(actual, [1, 0])
        metrics, bins = reliability(score, actual, 10)
        self.assertAlmostEqual(metrics["brier"], .325)
        self.assertAlmostEqual(metrics["ece"], .45)
        self.assertEqual(sum(row["count"] for row in bins), 2)
        _, interval = reliability(np.array([1.]), np.array([0.]), 10)
        self.assertEqual(interval[0]["bin_high"], 1)

    def test_curve_retains_ties_as_one_selection_with_refusals_in_denominator(self):
        curve = risk_coverage(np.array([.85, .85, .7]), np.array([0, 1, 0]), 5)
        self.assertEqual([row["accepted"] for row in curve], [2, 3])
        self.assertEqual(curve[0]["coverage"], .4)
        self.assertEqual(curve[0]["risk"], .5)

    def test_logistic_is_monotone_with_noninformative_scores_as_constant(self):
        score = np.array([.55, .65, .9, .95])
        truth = np.array([0., 0., 1., 1.])
        weights = fit_logistic(score, truth, .0001)
        mapped = sigmoid(weights["intercept"] + weights["slope"] * (score - .5))
        self.assertTrue(np.all(np.diff(mapped) > 0))
        self.assertLess(float(np.mean((mapped - truth)**2)), float(np.mean((score - truth)**2)))
        self.assertEqual(fit_logistic(score, 1-truth, .0001)["slope"], 0)


class PhysicalSessionTests(unittest.TestCase):
    def test_empty_session_is_not_run_without_models(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "missing"
            report = physical_evaluation(root / "session", root / "results", missing, missing, "cpu")
            self.assertEqual(report, {"status": "NOT RUN", "reason": "no_physical_photographs", "samples": 0})
            self.assertFalse((root / "results/predictions.csv").exists())

    @unittest.skipUnless(find_spec("PIL"), "Требуются опциональные зависимости requirements/research.txt")
    def test_jpeg_exif_is_applied_before_cropping(self):
        from PIL import Image

        image = Image.new("RGB", (72, 30))
        tags = image.getexif()
        tags[274] = 6
        blob = BytesIO()
        image.save(blob, format="JPEG", exif=tags)
        self.assertEqual(decode_photo(blob.getvalue()).shape, (72, 30, 3))

    @unittest.skipUnless(find_spec("PIL"), "Требуются опциональные зависимости requirements/research.txt")
    def test_upload_box_export_and_detect_tampering(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pending = root / "pending"
            pending.mkdir()
            dataset = root / "session"
            app = create_app(dataset, pending)
            # Изображение служит только тестовой нагрузкой для импорта и проверки целостности.
            frame = np.full((30, 50, 3), 130, np.uint8)
            _, png = cv2.imencode(".png", frame)
            with TestClient(app, base_url="http://127.0.0.1") as client:
                self.assertIn("Разметка учебных макетов", client.get("/").text)
                headers = {"Content-Type": "application/octet-stream"}
                self.assertEqual(client.post("/api/photo", content=b"bad", headers=headers).status_code, 422)
                token = client.post("/api/photo", content=png.tobytes(), headers=headers).json()["token"]
                self.assertEqual(client.get(f"/api/photo/{token}").status_code, 200)
                attrs = {"token": token, "sample_id": "P01", "preset_id": "C1", "box": [2, 2, 36, 24],
                         "conditions": {"distance_cm": 50, "angle_deg": 0, "lighting": "diffuse", "movement": "still"}}
                self.assertEqual(client.post("/api/annotation", json=attrs | {"box": [50, 50, 60, 60]}).status_code, 422)
                self.assertEqual(client.post("/api/annotation", json=attrs).json()["count"], 1)
                duplicate = client.post("/api/photo", content=png.tobytes(), headers=headers).json()["token"]
                self.assertEqual(client.post("/api/annotation", json=attrs | {"token": duplicate}).status_code, 422)
                manifest = client.get("/manifest.json")
                self.assertEqual(sha256(manifest.content).hexdigest(), client.get("/manifest.sha256").text.strip())
                self.assertEqual(manifest.json()["samples"][0]["reference"], "A307BX00")
            item = verify(dataset)["samples"][0]
            seen = []

            class OCRProbe:
                device = "cpu"

                def read(self, pixels):
                    seen.append(pixels.copy())
                    return Prediction("A307BX00", "A307BX00", .85)

            engines = {"ppocr": OCRProbe(), "custom": OCRProbe()}
            with patch("research.ocr_validation.physical.frozen_engines", return_value=(engines, {})):
                comparison = physical_evaluation(dataset, root / "comparison", root, root, "cpu")
            self.assertEqual(comparison["samples"], 1)
            self.assertEqual([row["exact"] for row in comparison["summary"]], [1, 1, 1, 1])
            self.assertEqual(len(seen), 2)
            np.testing.assert_array_equal(seen[0], seen[1])
            crop = dataset / item["crop"]
            crop.write_bytes(crop.read_bytes() + b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256 crop"):
                verify(dataset)
