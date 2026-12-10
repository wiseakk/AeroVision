"""Подготовка входа и декодирование CTC, общие для PyTorch и ONNX."""

import cv2
import numpy as np

from aerovision.domain import Frame, LETTERS
from aerovision.recognition import decode_ctc
from research.ocr.models import Prediction, whole_plate


ALPHABET = ("", *LETTERS, *"0123456789")
ENCODE = {character: index for index, character in enumerate(ALPHABET) if character}
HEIGHT, WIDTH = 40, 192


def image_to_uint8(image: Frame) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    interpolation = cv2.INTER_AREA if image.shape[1] > WIDTH else cv2.INTER_LINEAR
    return cv2.resize(gray, (WIDTH, HEIGHT), interpolation=interpolation)[None]


def decode_probabilities(probabilities: np.ndarray, threshold: float) -> Prediction:
    symbols = decode_ctc(probabilities, ALPHABET)
    return whole_plate("".join(item.symbol for item in symbols), [item.score for item in symbols], threshold)


def decode_logits(logits: np.ndarray, threshold: float) -> Prediction:
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    return decode_probabilities(scores / scores.sum(axis=1, keepdims=True), threshold)
