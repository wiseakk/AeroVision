from dataclasses import dataclass
import re
from typing import Literal

import numpy as np


LETTERS = "ABEKMHOPCTYX"
CYRILLIC = "АВЕКМНОРСТУХ"
TO_LATIN = str.maketrans(CYRILLIC, LETTERS)
TO_CYRILLIC = str.maketrans(LETTERS, CYRILLIC)
PLATE_PATTERN = re.compile(rf"[{LETTERS}][0-9]{{3}}[{LETTERS}]{{2}}[0-9]{{2,3}}")
TYPE1A_TOP_PATTERN = re.compile(rf"[{LETTERS}][0-9]{{3}}")
TYPE1A_BOTTOM_PATTERN = re.compile(rf"[{LETTERS}]{{2}}[0-9]{{2,3}}")
TYPE1A_ASPECT = (1.14, 2.12)

Frame = np.ndarray
Box = tuple[int, int, int, int]
Rejection = Literal["geometry", "no_text", "format", "low_confidence", "conflict", "unconfirmed_detection"]


class AeroVisionError(Exception):
    """Ошибка источника, модели или обработки с сообщением для оператора."""


def intersection_over_union(first: Box, second: Box) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    overlap = max(0, right - left) * max(0, bottom - top)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - overlap
    return overlap / union if union else 0.0


@dataclass(frozen=True)
class Detection:
    box: Box
    score: float
    source: str
    corners: Frame | None = None
    confirmed: bool = True


@dataclass(frozen=True)
class CharacterScore:
    symbol: str
    score: float


@dataclass(frozen=True)
class OCRField:
    name: str
    box: Box
    raw: str
    characters: tuple[CharacterScore, ...]


@dataclass(frozen=True)
class OCRTrial:
    layout: str
    fields: tuple[OCRField, ...]
    text: str | None
    score: float
    reason: Rejection | None = None
    detail: str = ""


@dataclass(frozen=True)
class Reading:
    raw: str
    text: str | None
    confidence: float
    quality: float
    reason: Rejection | None = None
    detail: str = ""
    trials: tuple[OCRTrial, ...] = ()


@dataclass(frozen=True)
class CropAnalysis:
    original: Frame
    processed: Frame
    perspective: str
    original_reading: Reading
    processed_reading: Reading
    rectified: Frame | None = None
    rectified_reading: Reading | None = None


@dataclass(frozen=True)
class Observation:
    detection: Detection
    reading: Reading
    analysis: CropAnalysis | None = None
