from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import yaml

from .domain import AeroVisionError, Frame, PLATE_PATTERN, Reading, TO_LATIN
from .runtime import Inference


class Recognizer(Protocol):
    def read(self, crop: Frame, quality: float, threshold: float) -> Reading: ...


def plate_fields(image: Frame) -> tuple[Frame, Frame]:
    height, width = image.shape[:2]
    separator = round(width * 0.75)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    middle = gray[round(height * 0.10):round(height * 0.89)]
    if middle.size:
        coverage = np.mean(middle < np.percentile(middle, 25), axis=0)
        start, stop = round(width * 0.68), round(width * 0.82)
        if start < stop:
            candidate = start + int(np.argmax(coverage[start:stop]))
            if coverage[candidate] >= 0.62:
                separator = candidate
    gap = max(1, round(width * 0.014))
    main = image[round(height * 0.08):round(height * 0.94), round(width * 0.026):separator-gap]
    region = image[round(height * 0.06):max(2, round(height * 0.63)),
                   separator+gap:round(width * 0.985)]
    return main, region


class PaddleRecognizer:
    def __init__(self, inference: Inference, dictionary: Path):
        self.inference = inference
        try:
            config = yaml.safe_load(dictionary.read_text(encoding="utf-8"))
            self.characters = ["", *config["PostProcess"]["character_dict"], " "]
        except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
            raise AeroVisionError("Словарь PaddleOCR недоступен или повреждён. Запустите scripts/fetch_models.sh.") from error

    def _infer(self, fields: tuple[Frame, Frame]) -> list[tuple[str, list[float]]]:
        batch = np.zeros((2, 3, 48, 320), np.float32)
        for index, field in enumerate(fields):
            if field.size == 0:
                return [("", []), ("", [])]
            padded = cv2.copyMakeBorder(field, 1, 1, 2, 2, cv2.BORDER_REPLICATE)
            height, width = padded.shape[:2]
            length = min(batch.shape[-1], int(np.ceil(48 * width / height)))
            resized = cv2.resize(padded, (length, 48), interpolation=cv2.INTER_LINEAR)
            batch[index, :, :, :length] = resized.transpose(2, 0, 1) / 127.5 - 1
        output = self.inference.run(batch)
        if output.ndim != 3 or output.shape[0] != 2 or output.shape[-1] != len(self.characters):
            raise AeroVisionError(f"Модель OCR и словарь несовместимы: {output.shape}.")
        fields_read = []
        for field in output:
            tokens = np.argmax(field, axis=1)
            characters, probabilities = [], []
            previous = -1
            for index, token in enumerate(tokens):
                if token and token != previous:
                    characters.append(self.characters[token])
                    probabilities.append(float(field[index, token]))
                previous = token
            fields_read.append(("".join(characters), probabilities))
        return fields_read

    def read(self, crop: Frame, quality: float, threshold: float) -> Reading:
        (main, main_p), (region, region_p) = self._infer(plate_fields(crop))
        raw = "".join((main + region).upper().translate(TO_LATIN).split())
        values = main_p + region_p
        confidence = float(np.mean(values)) if values else 0.0
        text = raw if (
            len("".join(main.split())) == 6 and len("".join(region.split())) in (2, 3)
            and PLATE_PATTERN.fullmatch(raw) and confidence >= threshold
            and min(values, default=0) >= max(0.25, threshold - 0.25)
        ) else None
        return Reading(raw, text, confidence, quality)
