"""Synthetic crops only. Model-free guards for the Alpha 3 recovery paths."""
import unittest

import cv2
import numpy as np

from aerovision.detection import GeometryDetector
from scripts.alpha3_ocr import dark_compact_samples, single_labels, single_samples
from scripts.type1a_benchmark import labels


class Alpha3OCR(unittest.TestCase):
    def test_synthetic_splits_disjoint_and_repeatable(self):
        tuning, heldout = (set(single_labels(split)) for split in ("tuning", "heldout"))
        self.assertEqual((len(tuning), len(heldout)), (120, 480))
        self.assertFalse(tuning & heldout)
        dark = set(single_labels("dark"))
        self.assertEqual(len(dark), 120)
        self.assertFalse(dark & (tuning | heldout | set(labels("tuning")) | set(labels("heldout"))))
        self.assertEqual(next(dark_compact_samples()).text, next(single_samples("dark")).text)
        a, b = next(single_samples("tuning")), next(single_samples("tuning"))
        self.assertEqual(a.text, b.text)
        np.testing.assert_array_equal(a.oracle, b.oracle)

    def test_dark_mask_still_requires_contrast_and_two_rows(self):
        frame = np.full((400, 640, 3), 24, np.uint8)
        frame[90:240, 200:425] = 92
        detector = GeometryDetector()
        self.assertFalse(detector.detect_type1a(frame, .45))
        for text, baseline in (("A123", 143), ("BC77", 206)):
            cv2.putText(frame, text, (238, baseline), cv2.FONT_HERSHEY_DUPLEX, 1.65, (8, 8, 8), 4)
        boxes = detector.detect_type1a(frame, .45)
        self.assertEqual(len(boxes), 1)
        self.assertFalse(boxes[0].confirmed)
        self.assertFalse(detector.detect_type1a(frame // 3, .45))
        self.assertFalse(detector.detect_type1a(frame, .95))

    def test_dark_mask_does_not_change_single_line_or_join_rows(self):
        frame = np.full((400, 640, 3), 24, np.uint8)
        frame[90:240, 200:425] = 92
        cv2.putText(frame, "A123", (238, 143), cv2.FONT_HERSHEY_DUPLEX, 1.65, (8, 8, 8), 4)
        detector = GeometryDetector()
        self.assertFalse(detector.detect_type1a(frame, .45))
        frame[90:240, 200:425] = 24
        frame[90:135, 200:425] = 92
        cv2.putText(frame, "A123BC77", (206, 126), cv2.FONT_HERSHEY_DUPLEX, 1.2, (8, 8, 8), 3)
        self.assertFalse(detector.detect(frame, .30))
        self.assertTrue(detector.detect(frame * 2, .30))
