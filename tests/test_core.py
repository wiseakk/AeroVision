import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np

from aerovision.benchmark import Scores, edit_distance
if sys.platform == "linux":
    from aerovision.linux_camera import (DEVICE_CAPS, MEMORY_TO_MEMORY, STREAMING, VIDEO_CAPTURE,
                                VIDEO_CAPTURE_MPLANE, is_capture)
from aerovision.config import EnhanceOptions, SimulationOptions
from aerovision.domain import Detection, Observation, PLATE_PATTERN, Reading, intersection_over_union
from aerovision.enhance import enhance_image, rectify, suppress_stripes
from aerovision.fusion import Fusion, vote
from aerovision.runtime import Inference
from aerovision.simulator import Sample, sequence, write_fixture
from aerovision.storage import Storage


class Algorithms(unittest.TestCase):
    def test_seed_controls_frames_and_labels(self):
        settings = SimulationOptions(seed=123, level=0.56, frames=5)
        first = list(sequence(settings))
        repeated = list(sequence(settings))
        different = list(sequence(settings.model_copy(update={"seed": 124})))
        for left, right in zip(first, repeated, strict=True):
            np.testing.assert_array_equal(left.frame, right.frame)
            self.assertEqual((left.box, left.text), (right.box, right.text))
            self.assertRegex(left.text, PLATE_PATTERN)
        self.assertFalse(np.array_equal(first[0].frame, different[0].frame))
        self.assertNotEqual(first[0].reference, different[0].reference)

    def test_outages_preserve_reference_and_timing(self):
        samples = list(sequence(SimulationOptions(seed=24, level=1, drop=1, blackout=1, frames=80)))
        self.assertEqual({sample.state for sample in samples}, {"dropped", "blackout", "visible"})
        for index, sample in enumerate(samples):
            self.assertEqual(sample.index, index)
            self.assertEqual(sample.reference, samples[0].reference)
            if sample.state != "visible":
                self.assertIsNone(sample.box)
                self.assertIsNone(sample.text)
                self.assertEqual(sample.frame is None, sample.state == "dropped")
                if sample.frame is not None:
                    self.assertTrue(np.all(sample.frame == 8))

    def test_image_and_video_archives(self):
        with TemporaryDirectory() as directory:
            image_zip = Path(directory) / "image.zip"
            write_fixture(image_zip, SimulationOptions(seed=42, level=0), video=False)
            with zipfile.ZipFile(image_zip) as archive:
                self.assertEqual(set(archive.namelist()), {"original.png", "signal.png", "truth.json"})
                data = json.loads(archive.read("truth.json"))
                self.assertEqual(data["frames"][0]["text"], data["reference"])
                image = cv2.imdecode(np.frombuffer(archive.read("signal.png"), np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(image.shape, (320, 480, 3))

            video_zip = Path(directory) / "sequence.zip"
            write_fixture(video_zip, SimulationOptions(seed=123, level=1, drop=.5, frames=12), video=True)
            self.assertFalse(video_zip.with_suffix(".avi").exists())
            with zipfile.ZipFile(video_zip) as archive:
                data = json.loads(archive.read("truth.json"))
                included = [item["video_index"] for item in data["frames"] if item["state"] != "dropped"]
                self.assertEqual(included, list(range(len(included))))
                self.assertEqual(data["frames"][-1]["pts_ms"], 440)

    def test_enhance_identity_and_rectification(self):
        frame = np.full((30, 120, 3), 110, np.uint8)
        frame[12:14] = 170
        self.assertIs(enhance_image(frame, EnhanceOptions(enabled=False)), frame)
        suppressed = suppress_stripes(frame[:, :, 0])
        self.assertLess(float(suppressed[12].mean()), float(frame[12].mean()))
        corners = np.float32([[8, 3], [110, 6], [112, 23], [5, 25]])
        crop = rectify(frame, corners)
        self.assertEqual(crop.shape, (22, 107, 3))

    def test_fusion_refuses_conflict_and_expires_tracks(self):
        first = Reading("X123AB77", "X123AB77", .96, .65)
        alternative = Reading("X128AB77", "X128AB77", .96, .65)
        rejected = Reading("X12AB77", None, .8, .45)
        for readings in ([first], [first, alternative], [first, first, alternative, rejected]):
            self.assertIsNone(vote(readings).text)
        conflict = vote([first, first, alternative])
        self.assertEqual(conflict.tentative, "X12?AB77")
        self.assertEqual(vote([first, first, rejected]).text, first.text)
        fusion = Fusion()
        region = Detection((40, 40, 120, 60), .88, "test")
        observation = Observation(region, first)
        self.assertIsNone(fusion.update(0, [observation])[0][1].text)
        self.assertEqual(fusion.update(1, [observation])[0][1].text, first.text)
        track, agreement = fusion.update(5, [observation])[0]
        self.assertIsNone(agreement.text)
        self.assertEqual(track, 2)

    def test_metrics_distinguish_miss_false_read_and_error(self):
        scores = Scores()
        box = (5, 4, 33, 12)
        frame = np.zeros((20, 40, 3), np.uint8)
        sample = Sample(0, frame, frame, "X123AB77", box, "visible", "X123AB77")
        wrong = Reading("X128AB77", "X128AB77", .8, .6)
        good_box = Detection(box, .95, "test")
        bad_box = Detection((2, 1, 4, 2), .75, "test")
        scores.record(sample, [Observation(good_box, wrong), Observation(bad_box, wrong)], 25)
        scores.record(sample, [], 25)
        row = scores.summary()
        self.assertEqual(intersection_over_union(box, box), 1)
        self.assertEqual(edit_distance("ABC", "XBCI"), 2)
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (1, 1, 1))
        self.assertEqual((row["wrong"], row["rejected"], row["false_reads"]), (1, 1, 1))
        self.assertEqual((row["precision"], row["recall"], row["cer"], row["fps"]), (.5, .5, 9/16, 40))

    @unittest.skipUnless(sys.platform == "linux", "V4L2")
    def test_querycap_uses_device_caps(self):
        aggregate = DEVICE_CAPS | VIDEO_CAPTURE | STREAMING
        self.assertFalse(is_capture(aggregate, 0x00800000 | STREAMING))
        self.assertTrue(is_capture(aggregate, VIDEO_CAPTURE | STREAMING))
        self.assertTrue(is_capture(aggregate, VIDEO_CAPTURE_MPLANE | STREAMING))
        self.assertFalse(is_capture(aggregate, VIDEO_CAPTURE | STREAMING | MEMORY_TO_MEMORY))
        self.assertTrue(is_capture(VIDEO_CAPTURE | STREAMING, 0))

    def test_storage_round_trip(self):
        with TemporaryDirectory() as directory:
            store = Storage(Path(directory) / "db.sqlite3")
            run = store.save({"rows": [{"exact_match": .6}]})
            self.assertEqual(store.history()[0]["id"], run)
            self.assertEqual(store.get(run)["rows"], [{"exact_match": .6}])
            self.assertIsNone(store.get(run + 1))

    def test_cuda_initialization_fallback(self):
        class CPU:
            def get_providers(self):
                return ["CPUExecutionProvider"]

        with TemporaryDirectory() as directory:
            model = Path(directory) / "fixture.onnx"
            model.touch()
            with patch("aerovision.runtime.ort.get_available_providers", return_value=[
                "CUDAExecutionProvider", "CPUExecutionProvider",
            ]), patch.object(Inference, "_open", side_effect=[RuntimeError("test"), CPU()]) as load:
                inference = Inference(model, "cuda")
                self.assertEqual(inference.device, "cpu")
                self.assertEqual(load.call_count, 2)
                self.assertIn("CPU", inference.note)


if __name__ == "__main__":
    unittest.main()
