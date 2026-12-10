import unittest

import numpy as np

from aerovision.benchmark import edit_distance
from research.ocr.dataset import combination
from research.ocr.evaluate import filter_settings
from research.ocr.metrics import edits, paired, summarize
from research.ocr.models import whole_plate


class OCRResearch(unittest.TestCase):
    def test_edit_trace_matches_existing_cer_distance(self):
        for reference, answer in (("A123BC00", "A123BCOO"), ("A12CB00", "C12BC000"),
                                  ("X012OC00", ""), ("45", "123453")):
            self.assertEqual(len(edits(reference, answer)), edit_distance(reference, answer))
        self.assertEqual(edits("00", "OO"), [("0", "O"), ("0", "O")])

    def test_refusal_and_false_read_have_separate_denominators(self):
        rows = [
            {"reference": "A123BX00", "raw": "А123ВХ00", "accepted": "A123BX00"},
            {"reference": "A123BX00", "raw": "A1238X00", "accepted": None},
            {"reference": "A123BX00", "raw": "A123BK00", "accepted": "A123BK00"},
            {"reference": None, "raw": "A123BX00", "accepted": "A123BX00"},
            {"reference": None, "raw": "MESH", "accepted": None},
        ]
        scores, confusion = summarize(rows)
        self.assertEqual((scores["exact"], scores["refused"], scores["wrong"]), (1, 1, 1))
        self.assertEqual((scores["positive"], scores["negative"], scores["false_read"]), (3, 2, 1))
        self.assertEqual((scores["raw_cer"], scores["accepted_cer"]), (2/24, 9/24))
        self.assertEqual(confusion["B", "8"], 1)

    def test_paired_effect_uses_card_ids(self):
        before = [{"id": "p1", "reference": "one", "accepted": None},
                  {"id": "p2", "reference": "two", "accepted": "two"}]
        after = [{"id": "p2", "reference": "two", "accepted": "two"},
                 {"id": "p1", "reference": "one", "accepted": "one"}]
        data = paired(before, after, seed=3, resamples=100)
        self.assertEqual((data["gained"], data["lost"], data["delta_exact"]), (1, 0, .5))

    def test_alternative_gate_preserves_invalid_characters(self):
        reading = whole_plate("C7970077", [.99]*8, .55)
        self.assertIsNone(reading.accepted)
        self.assertEqual(reading.raw, "C7970077")
        self.assertEqual(reading.reason, "format")

    def test_filter_activation_is_isolated(self):
        enabled = filter_settings(["contrast"])
        self.assertTrue(enabled.enabled and enabled.contrast)
        self.assertFalse(enabled.denoise or enabled.sharpen or enabled.stripes or enabled.perspective)
        self.assertFalse(filter_settings([]).enabled)

    def test_combination_adds_unique_ids_to_shared_pool(self):
        used = set()
        dev = np.random.default_rng(42)
        first = combination(dev, 2, used)
        repeated = np.random.default_rng(42)
        second = combination(repeated, 2, used)
        self.assertEqual(used, {first, second})
        self.assertNotEqual(first, second)
        self.assertEqual(len(first), 8)


if __name__ == "__main__":
    unittest.main()
