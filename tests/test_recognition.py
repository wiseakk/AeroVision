from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from aerovision.config import ProcessingOptions
from aerovision.detection import HybridDetector
from aerovision.domain import AeroVisionError, CharacterScore, Detection, OCRField, Reading
from aerovision.enhance import order_corners, rectify
from aerovision.pipeline import Pipeline
from aerovision.recognition import PaddleRecognizer, adaptive_layout, check_fields, decode_ctc, ocr_tensor


def field(name, raw, score=.995):
    scores = tuple(CharacterScore(character, score) for character in raw)
    return OCRField(name, (0, 0, 28, 12), raw, scores)


class Recognition(unittest.TestCase):
    def test_dictionary_revision_invalidates_checked_cache(self):
        body = """PreProcess:
  transform_ops:
  - RecResizeImg: {image_shape: [3, 48, 320]}
  - DecodeImage: {img_mode: BGR, channel_first: false}
PostProcess:
  name: CTCLabelDecode
  character_dict: [A, B]
"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dict.yml"
            path.write_text(body)
            original = PaddleRecognizer(None, path)
            self.assertIs(original.characters, PaddleRecognizer(None, path).characters)
            path.write_text(body.replace("[A, B]", "[A, C]"))
            self.assertNotEqual(original.characters, PaddleRecognizer(None, path).characters)
            path.write_text(body.replace("[A, B]", "[A, A]"))
            with self.assertRaises(AeroVisionError):
                PaddleRecognizer(None, path)
    def test_ctc_preserves_separated_repetition_and_space(self):
        alphabet = ("", "А", "7", " ")
        tokens = [0, 1, 1, 0, 1, 3, 0, 2]
        scores = np.full((len(tokens), len(alphabet)), .02, np.float32)
        scores[np.arange(len(tokens)), tokens] = .94
        scores[2] = [.01, .97, .01, .01]
        decoded = decode_ctc(scores, alphabet)
        self.assertEqual("".join(item.symbol for item in decoded), "АА 7")
        self.assertAlmostEqual(decoded[0].score, .94)

    def test_ppocr_resize_bgr_padding_and_dynamic_width(self):
        bgr = np.full((10, 20, 3), (0, 127, 255), np.uint8)
        wide = np.full((10, 100, 3), 255, np.uint8)
        tensor = ocr_tensor([bgr, wide], (3, 48, 320))
        self.assertEqual(tensor.shape, (2, 3, 48, 480))
        np.testing.assert_allclose(tensor[0, :, 0, 0], (-1, 127/127.5-1, 1), atol=1e-7)
        self.assertTrue(np.all(tensor[0, :, :, 96:] == 0))
        self.assertTrue(np.all(tensor[1] == 1))

    def test_format_rejects_high_score_zeros_in_letter_slots(self):
        main = field("main", "c79700")
        region = field("region", "77")
        trial = check_fields("projection", (main, region), .55)
        self.assertEqual(trial.reason, "format")
        self.assertIn("5 («0»), 6 («0»)", trial.detail)
        self.assertIsNone(trial.text)
        self.assertGreater(trial.score, .99)
        valid = check_fields("projection", (field("main", "с797оо"), region), .55)
        self.assertEqual(valid.text, "C797OO77")
        self.assertEqual(valid.fields[0].raw, "с797оо")

    def test_no_text_and_low_symbol_score_are_distinct(self):
        empty = check_fields("projection", (field("main", ""), field("region", "")), .55)
        self.assertEqual(empty.reason, "no_text")
        self.assertEqual(empty.score, 0)
        valid = field("main", "A126BX")
        one_weak = OCRField(valid.name, valid.box, valid.raw, (*valid.characters[:-1], CharacterScore("X", .2)))
        refused = check_fields("projection", (one_weak, field("region", "00")), .55)
        self.assertEqual(refused.reason, "low_confidence")
        self.assertIn("минимальная", refused.detail)
        self.assertGreater(refused.score, .55)

    def test_adaptive_geometry_follows_visible_divider(self):
        image = np.full((44, 206, 3), 236, np.uint8)
        cv2.line(image, (138, 1), (138, 42), (10, 10, 10), 2)
        cv2.putText(image, "77", (154, 23), cv2.FONT_HERSHEY_SIMPLEX, .68, (0, 0, 0), 2)
        main, region = adaptive_layout(image)
        self.assertLess(main[2], 140)
        self.assertLess(region[0], 154)
        self.assertGreater(region[2], 175)

    def test_rectify_uses_long_edges_on_tilted_plate(self):
        points = np.float32([[4, 3], [163, 40], [160, 61], [2, 24]])
        ordered = order_corners(points[[2, 0, 3, 1]])
        np.testing.assert_array_equal(ordered, points)
        frame = np.zeros((70, 170, 3), np.uint8)
        self.assertEqual(rectify(frame, ordered).shape, (21, 163, 3))

    def test_enhance_uses_unmodified_read_and_rejects_conflict(self):
        class Recognizer:
            def __init__(self, answer):
                self.answer = answer

            def read(self, crop, quality, threshold):
                return valid if crop is original else self.answer

        pipeline = Pipeline.__new__(Pipeline)
        pipeline.options = ProcessingOptions()
        original = np.full((14, 72, 3), 220, np.uint8)
        processed = np.full_like(original, 110)
        valid = Reading("A126BX 00", "A126BX00", .98, .5)
        broken = Reading("A1268X 00", None, .999, .5, "format")
        pipeline.recognizer = Recognizer(broken)
        self.assertEqual(pipeline.compare_crops(original, processed)[0], valid)
        alternate = Reading("A128BX 00", "A128BX00", .99, .5)
        pipeline.recognizer = Recognizer(alternate)
        chosen, _, _ = pipeline.compare_crops(original, processed)
        self.assertIsNone(chosen.text)
        self.assertEqual(chosen.reason, "conflict")

    def test_diagnostics_preserve_axis_crop_when_ocr_uses_rectified_crop(self):
        class Detector:
            def detect(self, frame, threshold):
                return [Detection((16, 8, 159, 58), .9, "YOLOX + геометрия", corners)]

        class Recognizer:
            def read(self, crop, quality, threshold):
                text = "A126BX00" if crop.shape[0] < 35 else "A128BX00"
                return Reading(text, text, .97, quality)

        corners = np.float32([[31, 16], [144, 11], [149, 37], [35, 44]])
        frame = np.full((80, 175, 3), 200, np.uint8)
        pipeline = Pipeline.__new__(Pipeline)
        pipeline.options = ProcessingOptions()
        pipeline.detector = Detector()
        pipeline.recognizer = Recognizer()
        diagnostic = pipeline.process(frame, diagnostics=True).observations[0]
        self.assertEqual(diagnostic.reading.text, "A126BX00")
        self.assertEqual(diagnostic.analysis.perspective, "rectified")
        self.assertEqual(diagnostic.analysis.original_reading.text, "A128BX00")
        self.assertEqual(diagnostic.analysis.rectified_reading.text, "A126BX00")

    def test_hybrid_preserves_neural_box_and_marks_bumper_candidate(self):
        class Detector:
            def __init__(self, *detections):
                self.detections = list(detections)

            def detect(self, frame, threshold):
                return self.detections

        neural_box = (30, 10, 114, 28)
        yolox = Detector(Detection(neural_box, .76, "YOLOX"))
        overlap = Detection((32, 12, 110, 26), .89, "Геометрия", confirmed=False)
        bumper = Detection((4, 33, 75, 43), .94, "Геометрия", confirmed=False)
        detector = HybridDetector(yolox, Detector(overlap, bumper))
        frame = np.full((50, 140, 3), 160, np.uint8)
        accepted, candidate = detector.detect(frame, .3)
        self.assertEqual(accepted.box, neural_box)
        self.assertTrue(accepted.confirmed)
        self.assertFalse(candidate.confirmed)

        class Recognizer:
            def read(self, crop, quality, threshold):
                return Reading("A126BX 00", "A126BX00", .99, quality)

        pipeline = Pipeline.__new__(Pipeline)
        pipeline.options = ProcessingOptions(enhance={"enabled": False})
        pipeline.detector = detector
        pipeline.recognizer = Recognizer()
        self.assertEqual(len(pipeline.process(frame).observations), 1)
        diagnostic = pipeline.process(frame, diagnostics=True).observations[1]
        self.assertEqual(diagnostic.reading.reason, "unconfirmed_detection")
        self.assertIsNone(diagnostic.reading.text)
        self.assertEqual(diagnostic.analysis.original_reading.text, "A126BX00")

    def test_small_crop_reports_geometry_without_inference(self):
        from aerovision.recognition import PaddleRecognizer

        recognizer = PaddleRecognizer.__new__(PaddleRecognizer)
        value = recognizer.read(np.zeros((6, 40, 3), np.uint8), 0, .55)
        self.assertEqual(value.reason, "geometry")
        self.assertIn("40×6", value.detail)


if __name__ == "__main__":
    unittest.main()
