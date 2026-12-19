"""Offline-only checks using fictional classroom placards."""
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from aerovision.detection import GeometryDetector
from aerovision.domain import CharacterScore
from aerovision.enhance import rectify
from aerovision.recognition import PaddleRecognizer, type1a_fields


def mock_plate(top="A101", bottom="BC777"):
    image = np.full((210, 330, 3), 248, np.uint8)
    cv2.rectangle(image, (3, 3), (326, 206), (23, 23, 23), 3)
    for value, baseline in ((top, 87), (bottom, 179)):
        (width, _), _ = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, 2.45, 5)
        cv2.putText(image, value, ((330-width)//2, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                    2.45, (21, 21, 21), 5, cv2.LINE_AA)
    return image


def fake_recognizer(top, bottom, *, low_index=-1):
    rec = PaddleRecognizer.__new__(PaddleRecognizer)
    rec._infer = lambda _images: [
        tuple(CharacterScore(value, .1 if i == low_index else .97)
              for i, value in enumerate(row)) for row in (top, bottom)
    ]
    return rec


class Type1ATests(unittest.TestCase):
    def test_detects_two_bands_and_never_uses_one_band(self):
        image = mock_plate()
        top, bottom = type1a_fields(image)
        self.assertLessEqual(top[3], bottom[1])
        self.assertIsNone(type1a_fields(mock_plate(bottom="")))
        self.assertIsNone(type1a_fields(np.full_like(image, 245)))

    def test_normalizes_both_region_lengths_and_preserves_strict_rules(self):
        for text, expected in (("ВС77", "A101BC77"), ("BC777", "A101BC777")):
            with self.subTest(text=text):
                self.assertEqual(fake_recognizer("А101", text).read_type1a(mock_plate(), .9, .8).text, expected)
        for top, bottom in (("A1O1", "BC77"), ("BC77", "A101"), ("A101", "BC7"), ("A101", "BD77")):
            with self.subTest(top=top, bottom=bottom):
                rejected = fake_recognizer(top, bottom).read_type1a(mock_plate(), .9, .8)
                self.assertIsNone(rejected.text)
                self.assertEqual(rejected.reason, "format")

    def test_weak_symbol_is_not_guessed(self):
        reading = fake_recognizer("A101", "BC777", low_index=1).read_type1a(mock_plate(), .9, .8)
        self.assertIsNone(reading.text)
        self.assertEqual(reading.reason, "low_confidence")

    def test_compact_geometry_and_rectification_are_opt_in(self):
        plate = mock_plate()
        canvas = np.full((440, 640, 3), 27, np.uint8)
        canvas[85:295, 148:478] = plate
        detector = GeometryDetector()
        self.assertFalse(detector.detect(canvas, .3))
        candidates = detector.detect_type1a(canvas, .3)
        self.assertEqual(len(candidates), 1)
        self.assertFalse(candidates[0].confirmed)
        corners = candidates[0].corners
        self.assertIsNone(rectify(canvas, corners))
        self.assertIsNotNone(type1a_fields(rectify(canvas, corners, compact=True)))


class IsolatedLetterRecoveryTests(unittest.TestCase):
    def setUp(self):
        from research.ocr_validation.layout_fixtures import draw_type_1a
        self.image = draw_type_1a("K268YX197", cv2.FONT_HERSHEY_DUPLEX)

    def recognize(self, isolated, *, letters="X", top="K268", score=.97):
        calls = []
        rec = PaddleRecognizer.__new__(PaddleRecognizer)

        def infer(images):
            calls.append(len(images))
            values = (top, letters, "197") if len(calls) == 1 else isolated
            value_score = .97 if len(calls) == 1 else score
            return [tuple(CharacterScore(c, value_score) for c in value) for value in values]

        rec._infer = infer
        return rec.read_type1a(self.image, .9, .55), calls

    def test_recovers_a_dropped_letter_with_two_independently_read_glyphs(self):
        result, calls = self.recognize(("Y", "X"))
        self.assertEqual(calls, [3, 2])
        self.assertEqual(result.text, "K268YX197")
        self.assertEqual(result.trials[0].fields[1].raw, "X")

    def test_rejects_conflict_weak_glyph_and_unrelated_invalid_slot(self):
        for isolated, options in [
            (("Y", "T"), {}),
            (("Y", "X"), {"score": .60}),
            (("Y", "X"), {"top": "0268"}),
            (("Y", "X"), {"letters": "0"}),
        ]:
            with self.subTest(isolated=isolated, options=options):
                result, _ = self.recognize(isolated, **options)
                self.assertIsNone(result.text)

    def test_does_not_retry_a_valid_original(self):
        result, calls = self.recognize(("Y", "T"), letters="YX")
        self.assertEqual(calls, [3])
        self.assertEqual(result.text, "K268YX197")
