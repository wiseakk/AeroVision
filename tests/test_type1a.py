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
