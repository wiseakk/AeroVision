"""ONNX-адаптер исследования. Импорт PyTorch для вывода не требуется."""

from pathlib import Path

import numpy as np

from aerovision.domain import Frame
from aerovision.runtime import Inference
from research.ocr.models import Prediction
from .encoding import decode_logits, image_to_uint8


def tensor(image: Frame) -> np.ndarray:
    return image_to_uint8(image).astype(np.float32) / np.float32(127.5) - np.float32(1)


class CompactONNX:
    def __init__(self, path: Path, device: str, threshold: float):
        self.engine = Inference(path, device)
        self.threshold = threshold

    @property
    def device(self) -> str:
        return self.engine.device

    def read(self, image: Frame) -> Prediction:
        output = self.engine.run(tensor(image)[None])
        return decode_logits(output[0], self.threshold)
