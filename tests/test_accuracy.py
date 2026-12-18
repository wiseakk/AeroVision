import unittest
from unittest.mock import Mock

from aerovision.detection import HybridDetector
from aerovision.domain import Detection
from tests.test_type1a import mock_plate


class CompactProposalTests(unittest.TestCase):
    def test_weak_neural_box_needs_two_rows_and_default_threshold(self):
        neural, geometry = Mock(), Mock()
        box = Detection((0, 0, 330, 210), .12, "YOLOX")
        neural.detect.side_effect = lambda frame, t: [box] if box.score >= t else []
        geometry.detect.return_value = []
        detector = HybridDetector(neural, geometry)
        self.assertEqual(detector.detect(mock_plate(), .30), [])
        self.assertEqual(detector.detect(mock_plate(), .60, compact=[]), [])
        self.assertEqual(detector.detect(mock_plate(bottom=""), .30, compact=[]), [])
        hit, = detector.detect(mock_plate(), .30, compact=[])
        self.assertEqual((hit.box, hit.score), (box.box, box.score))
        neural.detect.side_effect = lambda frame, t: []
        self.assertEqual(detector.detect(mock_plate(), .30, compact=[box]), [])
