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

class ReadingTests(unittest.TestCase):
    def test_no_positional_replacement_without_independent_decoding(self):
        from unittest.mock import patch
        from aerovision.compact import resolve
        from aerovision.domain import Reading
        crop = mock_plate()
        rejected = Reading("A1O1 BC77", None, .99, .9, "format")
        for value, expected in (("A1O1BC77", None), ("A101BC77", "A101BC77"), ("A1?1BC77", None)):
            with patch("aerovision.compact.predict", return_value=(value,.68,.94)):
                result = resolve(None,crop,crop,rejected,rejected,rejected,.55)
            self.assertEqual(result.text, expected)

    def test_two_confident_different_readings_are_not_accepted(self):
        from unittest.mock import patch
        from aerovision.compact import resolve
        from aerovision.domain import Reading
        crop = mock_plate()
        old = Reading("A101 BC77", "A101BC77", .99, .9)
        with patch("aerovision.compact.predict", return_value=("A102BC77",.96,.98)):
            result = resolve(None,crop,crop,old,old,old,.55)
        self.assertIsNone(result.text)
        self.assertEqual(result.reason,"conflict")

    def test_local_retry_requires_consensus_and_preserves_accepted_text(self):
        from unittest.mock import patch
        import numpy as np
        from aerovision.compact import retry
        from aerovision.domain import Reading
        frame = np.zeros((300, 450, 3), np.uint8)
        frame[45:255, 60:390] = mock_plate()
        box = (60, 45, 390, 255)
        crop = frame[45:255, 60:390]
        refused = Reading("A101", None, .9, .9, "format")
        ok = ("A101BC777", .97, .99)
        with patch("aerovision.compact.predict", return_value=ok) as net:
            answer = retry(None, frame, box, crop, refused, .55)
            self.assertEqual(answer.text, ok[0])
            net.reset_mock()
            self.assertIs(retry(None, frame, box, crop, answer, .55), answer)
            net.assert_not_called()
        with patch("aerovision.compact.predict", side_effect=[ok, ("A102BC777", .98, .99), ok]):
            self.assertIs(retry(None, frame, box, crop, refused, .55), refused)

    def test_motion_retry_needs_original_and_two_scales(self):
        from unittest.mock import patch
        import numpy as np
        from aerovision.compact import motion_retry
        from aerovision.domain import Reading
        crop = np.zeros((32, 160, 3), np.uint8)
        refused = Reading("A1", None, .8, .9, "format")
        good = ("A101BC777", .92, .99)
        other = ("A102BC777", .96, .99)
        with patch("aerovision.compact.predict", return_value=good):
            result = motion_retry(None, crop, crop, refused, .55)
            self.assertEqual(result.text, good[0])
        for answers in ([good, other], [good,good,other,other], [good,("",0.,0.)]):
            with patch("aerovision.compact.predict", side_effect=answers):
                self.assertIs(motion_retry(None,crop,crop,refused,.55),refused)
