"""Локальные адаптеры только для исследования OCR."""

import ctypes as c
from ctypes.util import find_library
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Protocol

import cv2
import numpy as np
import yaml

from aerovision.domain import CharacterScore, Frame, OCRField, PLATE_PATTERN
from aerovision.recognition import PaddleRecognizer, check_fields, normalized, plate_fields
from aerovision.runtime import Inference
from .assets import validate_assets


@dataclass(frozen=True)
class Prediction:
    raw: str
    accepted: str | None
    score: float
    reason: str | None = None


class OCR(Protocol):
    def read(self, image: Frame) -> Prediction: ...


def whole_plate(raw: str, scores: list[float], threshold: float) -> Prediction:
    text = normalized(raw)
    average = mean(scores) if scores else 0.0
    if not text:
        return Prediction(raw, None, average, "no_text")
    if not PLATE_PATTERN.fullmatch(text):
        return Prediction(raw, None, average, "format")
    if average < threshold or min(scores, default=0.0) < max(.25, threshold-.25):
        return Prediction(raw, None, average, "low_confidence")
    return Prediction(raw, text, average)


class Paddle:
    def __init__(self, path: Path, dictionary: Path, threshold: float):
        self.engine = PaddleRecognizer(Inference(path, "cpu"), dictionary)
        self.threshold = threshold

    def read(self, image: Frame) -> Prediction:
        reading = self.engine.read(image, 0.0, self.threshold)
        return Prediction(reading.raw, reading.text, reading.confidence, reading.reason)


class CCT:
    def __init__(self, path: Path, config: Path, threshold: float):
        self.engine = Inference(path, "cpu")
        self.threshold = threshold
        settings = yaml.safe_load(config.read_bytes())
        self.size = settings["img_width"], settings["img_height"]
        self.alphabet = tuple(settings["alphabet"])
        self.slots = settings["max_plate_slots"]
        self.pad = settings["pad_char"]
        input_node, = self.engine.session.get_inputs()
        output = next(node for node in self.engine.session.get_outputs() if node.name == "plate")
        if (settings["image_color_mode"] != "rgb" or settings["keep_aspect_ratio"] is not False
                or settings["interpolation"] != "linear" or self.pad not in self.alphabet
                or input_node.type != "tensor(uint8)" or input_node.shape[1:] != [self.size[1], self.size[0], 3]
                or output.shape[1:] != [self.slots, len(self.alphabet)]):
            raise ValueError("Конфигурация входа или алфавита CCT не соответствует закреплённому ONNX.")
        self.input_name = input_node.name

    def read(self, image: Frame) -> Prediction:
        resized = cv2.resize(image, self.size, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        scores = self.engine.session.run(["plate"], {self.input_name: rgb[None]})[0][0]
        indices = scores.argmax(axis=1)
        raw = "".join(self.alphabet[index] for index in indices).rstrip(self.pad)
        values = [float(scores[row, index]) for row, index in enumerate(indices[:len(raw)])]
        return whole_plate(raw, values, self.threshold)


class Tesseract:
    """Распознавание одной строки через C API с сохранением оценок символов."""

    SYMBOL = 4
    SINGLE_LINE = 7
    LSTM_ONLY = 1

    def __init__(self, data: Path, threshold: float, version: str):
        path = find_library("tesseract")
        if path is None:
            raise OSError("Установите системный пакет tesseract с библиотекой libtesseract.")
        self.lib = c.CDLL(path)
        self.threshold = threshold
        self._configure()
        self.version = self.lib.TessVersion().decode()
        if self.version != version:
            raise ValueError(f"Протокол требует Tesseract {version}, установлена версия {self.version}.")
        self.handle = self.lib.TessBaseAPICreate()
        if not self.handle:
            raise RuntimeError("Не удалось выделить контекст Tesseract.")
        if self.lib.TessBaseAPIInit2(self.handle, bytes(data.parent), b"eng", self.LSTM_ONLY) != 0:
            self.close()
            raise ValueError("Не удалось открыть веса Tesseract eng.")
        self.lib.TessBaseAPISetPageSegMode(self.handle, self.SINGLE_LINE)

    def _configure(self) -> None:
        p, i, s = c.c_void_p, c.c_int, c.c_char_p
        signatures = {
            "TessVersion": (s,),
            "TessBaseAPICreate": (p,),
            "TessBaseAPIDelete": (None, p),
            "TessBaseAPIInit2": (i, p, s, s, i),
            "TessBaseAPISetPageSegMode": (None, p, i),
            "TessBaseAPISetImage": (None, p, p, i, i, i, i),
            "TessBaseAPISetSourceResolution": (None, p, i),
            "TessBaseAPIGetUTF8Text": (p, p),
            "TessBaseAPIGetIterator": (p, p),
            "TessBaseAPIClear": (None, p),
            "TessResultIteratorGetUTF8Text": (p, p, i),
            "TessResultIteratorConfidence": (c.c_float, p, i),
            "TessResultIteratorNext": (i, p, i),
            "TessResultIteratorDelete": (None, p),
            "TessDeleteText": (None, p),
        }
        for name, (returns, *arguments) in signatures.items():
            function = getattr(self.lib, name)
            function.restype = returns
            function.argtypes = arguments

    def close(self) -> None:
        if self.handle:
            self.lib.TessBaseAPIDelete(self.handle)
            self.handle = None

    def _take_text(self, pointer: int | None) -> str:
        if not pointer:
            return ""
        try:
            return c.string_at(pointer).decode("utf-8").strip()
        finally:
            self.lib.TessDeleteText(pointer)

    def _field(self, frame: Frame, name: str, box: tuple) -> OCRField:
        left, top, right, bottom = box
        image = frame[top:bottom, left:right]
        if image.size == 0:
            return OCRField(name, box, "", ())
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = grayscale.shape
        scaled = cv2.resize(grayscale, (max(1, round(width*48/height)), 48), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(scaled, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
        height, width = padded.shape
        self.lib.TessBaseAPISetImage(self.handle, padded.ctypes.data, width, height, 1, padded.strides[0])
        self.lib.TessBaseAPISetSourceResolution(self.handle, 300)
        characters = []
        try:
            raw = self._take_text(self.lib.TessBaseAPIGetUTF8Text(self.handle))
            iterator = self.lib.TessBaseAPIGetIterator(self.handle) if raw else None
            if iterator:
                try:
                    while True:
                        text = self._take_text(self.lib.TessResultIteratorGetUTF8Text(iterator, self.SYMBOL))
                        if text:
                            score = self.lib.TessResultIteratorConfidence(iterator, self.SYMBOL) / 100
                            characters.extend(CharacterScore(char, score) for char in text)
                        if not self.lib.TessResultIteratorNext(iterator, self.SYMBOL):
                            break
                finally:
                    self.lib.TessResultIteratorDelete(iterator)
            return OCRField(name, box, raw, tuple(characters))
        finally:
            self.lib.TessBaseAPIClear(self.handle)

    def read(self, image: Frame) -> Prediction:
        boxes = plate_fields(image)
        fields = tuple(self._field(image, name, box) for name, box in zip(("main", "region"), boxes, strict=True))
        trial = check_fields("projection", fields, self.threshold)
        return Prediction(" ".join(field.raw for field in fields).strip(), trial.text, trial.score, trial.reason)


def load_model(name: str, models: Path, settings: dict) -> OCR:
    paths = validate_assets(models, name)
    threshold = settings["recognition_threshold"]
    if name == "ppocr":
        return Paddle(*paths, threshold)
    if name == "cct":
        return CCT(*paths, threshold)
    return Tesseract(*paths, threshold, settings["tesseract_version"])
