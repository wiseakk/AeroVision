import importlib.util
import unittest

import numpy as np

from research.ocr_training.data import check_leakage, jobs_for, protocol
from research.ocr_training.encoding import ALPHABET, ENCODE, HEIGHT, WIDTH, decode_logits
from research.ocr_training.adapter import tensor
from research.ocr_training.evaluate import interval


class OCRTrainingData(unittest.TestCase):
    def test_partitions_reject_duplicate_labels_or_images(self):
        def split(name, text, image):
            return {"samples": [{"id": name, "text": text, "sha256": image}]}

        learn = split("a", "A123BX00", "hash-a")
        other = split("b", "B123BX000", "hash-b")
        check_leakage({"train": learn, "test": other}, {"A124BX00"})
        with self.assertRaisesRegex(ValueError, "повтор эталонной"):
            check_leakage({"train": learn, "test": split("b", "A123BX00", "hash-b")}, set())
        with self.assertRaisesRegex(ValueError, "повтор изображения"):
            check_leakage({"train": learn, "test": split("b", None, "hash-a")}, set())

    def test_render_plan_keeps_heldout_fonts_separate(self):
        settings = protocol()
        self.assertFalse(set(settings["fonts"]) & set(settings["unseen_fonts"]))
        plan = {"seed": 17, "positives": 36, "negatives": 12}
        used = {"A123BX00"}
        train = list(jobs_for(plan, tuple(settings["fonts"]), used))
        test = list(jobs_for(plan, tuple(settings["unseen_fonts"]), used))
        self.assertFalse({row[-1] for row in train[:36]} & {row[-1] for row in test[:36]})
        self.assertEqual(len(train), 48)
        self.assertTrue(all(row[-2] is not None for row in train[36:]))

    def test_ctc_keeps_repeated_symbols_and_does_not_fix_ambiguity(self):
        raw = "C7970077"
        timeline = [0]
        for symbol in raw:
            timeline.extend([ENCODE[symbol], ENCODE[symbol], 0])
        logits = np.full((len(timeline), len(ALPHABET)), -4.0, np.float32)
        logits[np.arange(len(timeline)), timeline] = 9.0
        decoded = decode_logits(logits, 0.55)
        self.assertEqual(decoded.raw, raw)
        self.assertIsNone(decoded.accepted)
        self.assertEqual(decoded.reason, "format")

    def test_input_and_interval(self):
        frame = np.ones((24, 125, 3), np.uint8) * 255
        data = tensor(frame)
        self.assertEqual(data.shape, (1, HEIGHT, WIDTH))
        self.assertEqual(data.dtype, np.float32)
        self.assertTrue(np.all(data == 1.0))
        left, right = interval(0, 96)
        self.assertEqual(left, 0)
        self.assertGreater(right, .03)


@unittest.skipUnless(importlib.util.find_spec("torch"), "требуется .venv-train")
class OCRTrainingTorch(unittest.TestCase):
    def test_both_networks_ctc_gradients_with_an_empty_target(self):
        import torch
        from research.ocr_training.network import ARCHITECTURES, CompactOCR
        from research.ocr_training.train import normalized_ctc

        torch.set_num_threads(2)
        for architecture in ARCHITECTURES:
            with self.subTest(architecture=architecture):
                model = CompactOCR(architecture)
                logits = model(torch.rand(2, 1, HEIGHT, WIDTH))
                self.assertEqual(logits.shape, (2, 48, len(ALPHABET)))
                targets = torch.tensor([[2, 3, 3, 2, 4], [0, 0, 0, 0, 0]])
                loss = normalized_ctc(logits, targets, torch.tensor([5, 0]))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(model.classifier.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
