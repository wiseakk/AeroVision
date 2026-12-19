import unittest

import numpy as np

from research.ocr_validation.layout_fixtures import fixtures


class LayoutFixtureTests(unittest.TestCase):
    def test_splits_are_disjoint_and_layouts_matched(self):
        splits = {}
        for split in ("development", "evaluation"):
            examples = list(fixtures(split))
            positives = [x for x in examples if x.text]
            for layout in ("1", "1A"):
                subset = [x for x in positives if x.layout == layout]
                self.assertEqual({2, 3}, {len(x.text[6:]) for x in subset})
            one = {x.text for x in positives if x.layout == "1"}
            two = {x.text for x in positives if x.layout == "1A"}
            self.assertEqual(one, two)
            self.assertEqual(2, sum(x.text is None for x in examples))
            splits[split] = one
        self.assertFalse(splits["development"] & splits["evaluation"])

    def test_generated_crops_and_scenes_are_reproducible(self):
        a, b = list(fixtures("evaluation")), list(fixtures("evaluation"))
        for left, right in zip(a, b, strict=True):
            self.assertEqual(len(left.scene.shape), 3)
            np.testing.assert_array_equal(left.scene, right.scene)
            if left.text:
                np.testing.assert_array_equal(left.crop, right.crop)
                width_ratio = left.crop.shape[1] / left.crop.shape[0]
                self.assertEqual(left.layout, "1" if width_ratio > 3 else "1A")
                x1, y1, x2, y2 = left.box
                self.assertTrue(0 <= x1 < x2 <= left.scene.shape[1])
                self.assertTrue(0 <= y1 < y2 <= left.scene.shape[0])
            else:
                self.assertIsNone(left.box)
                self.assertIsNone(left.crop)
