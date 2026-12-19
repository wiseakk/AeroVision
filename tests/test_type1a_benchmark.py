"""Contract tests for the predeclared synthetic 1A benchmark."""
import unittest
from types import SimpleNamespace

from scripts.type1a_benchmark import count, labels, samples, split_spec


class BenchmarkTests(unittest.TestCase):
    def test_splits_are_disjoint_at_the_plate_identity_level(self):
        tuning, heldout = (set(labels(split)) for split in ("tuning", "heldout"))
        self.assertEqual(len(tuning), 120)
        self.assertEqual(len(heldout), 480)
        self.assertFalse(tuning & heldout)
        for split in ("tuning", "heldout"):
            spec = split_spec(split)
            sample = next(samples(split))
            self.assertIn(sample.text, labels(split))
            self.assertEqual(sample.frame.tobytes(), next(samples(split)).frame.tobytes())
            self.assertIsNotNone(sample.oracle)
            self.assertIn(sample.bucket, spec.buckets)

    def test_mixed_correct_and_wrong_accepts_count_both(self):
        case = SimpleNamespace(text="A101BC77", box=(0, 0, 20, 20))
        wrong = SimpleNamespace(detection=SimpleNamespace(box=(30, 30, 50, 50)),
                                reading=SimpleNamespace(text=case.text))
        right = SimpleNamespace(detection=SimpleNamespace(box=case.box),
                                reading=SimpleNamespace(text=case.text))
        row = count(case, [right, wrong], True, case.text)
        self.assertEqual(row["e2e_exact"], 1)
        self.assertEqual(row["wrong_accept_positive_frames"], 1)
        self.assertEqual(row["oracle_exact"], 1)
        self.assertEqual(row["geometry_matched"], 1)
        self.assertEqual(row["accepted_observations"], 2)

    def test_negative_counts_separately_and_never_oracle(self):
        negative = SimpleNamespace(text=None, box=None)
        accepted = SimpleNamespace(reading=SimpleNamespace(text="A101BC77"))
        row = count(negative, [accepted], False, None)
        self.assertEqual(row["negative"], 1)
        self.assertEqual(row["false_accept_negative_frames"], 1)
        self.assertNotIn("oracle_evaluated", row)
