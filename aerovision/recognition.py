from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import re
from typing import Protocol

import cv2
import numpy as np
import yaml

from .domain import (
    AeroVisionError, Box, CharacterScore, Frame, LETTERS, OCRField, OCRTrial, PLATE_PATTERN, Reading, TO_LATIN,
    TYPE1A_ASPECT, TYPE1A_BOTTOM_PATTERN, TYPE1A_TOP_PATTERN,
)
from .runtime import Inference


class Recognizer(Protocol):
    def read(self, crop: Frame, quality: float, threshold: float) -> Reading: ...


def plate_fields(image: Frame) -> tuple[Box, Box]:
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
    return (
        (round(width * 0.026), round(height * 0.08), separator-gap, round(height * 0.94)),
        (separator+gap, round(height * 0.06), round(width * 0.985), max(2, round(height * 0.63))),
    )


def fixed_layout(width: int, height: int) -> tuple[Box, Box]:
    split = round(width * .75)
    gap = max(1, round(width * .012))
    return (
        (round(width * .02), round(height * .04), split-gap, round(height * .96)),
        (split+gap, max(0, round(height * .02)), round(width * .99), round(height * .67)),
    )


def adaptive_layout(image: Frame) -> tuple[Box, Box] | None:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    top, bottom = round(height * .10), round(height * .90)
    left, right = round(width * .64), round(width * .86)
    coverage = ink[top:bottom, left:right].mean(axis=0)
    if not coverage.size or coverage.max() < .58:
        return None
    peak = int(coverage.argmax())
    start, stop = peak, peak + 1
    while start > 0 and coverage[start-1] >= .58:
        start -= 1
    while stop < len(coverage) and coverage[stop] >= .58:
        stop += 1
    if start == 0 or stop == len(coverage) or stop-start > max(2, round(width * .045)):
        return None

    gap = max(1, round(width * .008))
    region_left, region_right = left + stop + gap, round(width * .975)
    if region_right - region_left < 6:
        return None
    area = ink[top:bottom, region_left:region_right]
    _, _, stats, _ = cv2.connectedComponentsWithStats(area)
    glyphs = [(int(x), int(y)+top, int(x+w), int(y+h)+top) for x, y, w, h, count in stats[1:]
              if .22*height <= h <= .69*height and 1 <= w <= .46*area.shape[1]
              and y+h/2+top <= height*.61 and count >= 3]
    region_top, region_bottom = round(height * .025), round(height * .67)
    if len(glyphs) in (2, 3):
        starts, tops, ends, bottoms = zip(*glyphs, strict=True)
        if max(tops)-min(tops) <= .16*height and max(bottoms)-min(bottoms) <= .16*height:
            margin = max(1, round(height * .08))
            region_right = min(region_right, region_left + max(ends) + margin)
            region_left += max(0, min(starts)-margin)
            region_top = max(0, min(tops)-margin)
            region_bottom = min(height, max(bottoms)+margin)

    return (
        (round(width * .02), round(height * .04), left+start-gap, round(height * .96)),
        (region_left, region_top, region_right, region_bottom),
    )


def type1a_fields(image: Frame) -> tuple[Box, ...] | None:
    """Find two clearly separated text bands in a rectified compact sign."""
    height, width = image.shape[:2]
    if height < 32 or width < 48 or not TYPE1A_ASPECT[0] <= width / height <= TYPE1A_ASPECT[1]:
        return None
    left, right = round(width * .065), round(width * .935)
    top, bottom = round(height * .07), round(height * .93)
    gray = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    if np.percentile(gray, 85) - np.percentile(gray, 5) < 30:
        return None
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if not .027 <= float(ink.mean()) <= .49:
        return None
    profile = ink.mean(axis=1)
    first, last = round(height * .38) - top, round(height * .62) - top
    gap = first + int(np.argmin(profile[first:last]))
    minimum_gap = max(2, round(height * .035))
    if (profile[gap] > .035
            or np.count_nonzero(profile[first:last] <= .035) < minimum_gap):
        return None
    boxes = []
    for start, end in ((0, gap), (gap+1, len(profile))):
        rows = np.flatnonzero(profile[start:end] >= .060) + start
        if not len(rows) or not .16 * height <= rows[-1] - rows[0] + 1 <= .46 * height:
            return None
        active = ink[rows[0]:rows[-1]+1]
        columns = np.flatnonzero(active.mean(axis=0) >= .055)
        if not len(columns) or columns[-1] - columns[0] < .28 * width:
            return None
        margin = max(2, round(height * .042))
        boxes.append((max(0, left+int(columns[0])-margin), top+max(start, int(rows[0])-margin),
                      min(width, left+int(columns[-1])+margin+1), top+min(end, int(rows[-1])+margin+1)))
    # A regional divider, unlike a glyph stroke, continues well below the lower
    # glyph band. Split only if its run is thin and distinct from other marks.
    x1, y1, x2, y2 = boxes[1]
    span = slice(max(0, y1-top), min(len(ink), y2-top))
    below = ink[min(len(ink), y2-top):]
    start, stop = max(0, round(width * .43)-left), min(ink.shape[1], round(width * .70)-left)
    if len(below) >= round(height * .07) and start < stop:
        columns = np.flatnonzero((ink[span].mean(axis=0) >= .72)
                                 & (below.mean(axis=0) >= .74))
        columns = columns[(columns >= start) & (columns < stop)]
        if len(columns) and columns[-1]-columns[0] <= round(width * .022):
            middle_left, middle_right = left + int(columns[0]), left + int(columns[-1]) + 1
            inset = max(1, round(width * .007))
            if min(middle_left-inset-x1, x2-middle_right-inset) >= round(width * .17):
                return boxes[0], (x1, y1, middle_left-inset, y2), (middle_right+inset, y1, x2, y2)
    return boxes[0], boxes[1]



def separated_letter_images(image: Frame) -> list[Frame]:
    """Return two plausible isolated glyphs, never split touching strokes."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    columns = np.flatnonzero(ink.any(axis=0))
    if not len(columns):
        return []
    # A blank vertical strip gives stronger isolation evidence than counting
    # connected components, which can fragment letters or include noise.
    runs = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    if len(runs) != 2 or runs[1][0] - runs[0][-1] < max(2, round(height * .025)):
        return []
    images = []
    for run in runs:
        left, right = int(run[0]), int(run[-1]) + 1
        rows = np.flatnonzero(ink[:, left:right].any(axis=1))
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        if not (.48 * height <= bottom-top <= .92 * height
                and .22 * height <= right-left <= 1.15 * height
                and 0 < left < right < width and 0 < top < bottom < height):
            return []
        margin = max(1, round(height * .05))
        glyph = image[max(0, top-margin):bottom+margin, max(0, left-margin):right+margin]
        padding = round(height * .20)
        background = tuple(float(x) for x in np.percentile(image, 85, axis=(0, 1)))
        images.append(cv2.copyMakeBorder(glyph, 0, 0, padding, padding,
                                         cv2.BORDER_CONSTANT, value=background))
    return images

def ocr_tensor(images: list[Frame], shape: tuple[int, int, int]) -> np.ndarray:
    channels, height, nominal_width = shape
    widths = [min(3200, max(nominal_width, int(height * (image.shape[1] / image.shape[0]))))
              for image in images]
    batch = np.zeros((len(images), channels, height, max(widths)), np.float32)
    for index, (image, width_limit) in enumerate(zip(images, widths, strict=True)):
        crop_height, crop_width = image.shape[:2]
        width = min(width_limit, int(np.ceil(height * crop_width / crop_height)))
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        normalized = (resized.transpose(2, 0, 1) / 255 - .5) / .5
        batch[index, :, :, :width] = normalized
    return batch


def decode_ctc(scores: np.ndarray, alphabet: tuple[str, ...]) -> tuple[CharacterScore, ...]:
    tokens = scores.argmax(axis=1)
    previous = -1
    output = []
    for index, token in enumerate(tokens):
        if token and token != previous:
            output.append(CharacterScore(alphabet[token], float(scores[index, token])))
        previous = token
    return tuple(output)


def normalized(text: str) -> str:
    return "".join(text.upper().translate(TO_LATIN).split())


def check_fields(layout: str, fields: tuple[OCRField, ...], threshold: float) -> OCRTrial:
    texts = [normalized(item.raw) for item in fields]
    main, region = texts[0], "".join(texts[1:])
    scores = [item.score for field in fields for item in field.characters]
    mean = sum(scores) / len(scores) if scores else 0.0
    if not main and not region:
        return OCRTrial(layout, fields, None, mean, "no_text", "Модель не вернула символы в обоих полях.")
    if layout == "type1a":
        separated_ok = (len(texts) != 3 or
                        (re.fullmatch(rf"[{LETTERS}]{{2}}", texts[1])
                         and re.fullmatch(r"[0-9]{2,3}", texts[2])))
        if not separated_ok or not TYPE1A_TOP_PATTERN.fullmatch(main) or not TYPE1A_BOTTOM_PATTERN.fullmatch(region):
            return OCRTrial(layout, fields, None, mean, "format",
                            "Строки знака 1А должны содержать букву и 3 цифры, затем 2 буквы и 2 или 3 цифры.")
        floor = max(.25, threshold-.25)
        row_means = [sum(symbol.score for symbol in row.characters) / len(row.characters)
                     if row.characters else 0.0 for row in fields]
        if min(row_means) < threshold or min(scores, default=0.0) < floor:
            return OCRTrial(layout, fields, None, mean, "low_confidence",
                            "Не удалось уверенно прочитать обе строки знака 1А.")
        return OCRTrial(layout, fields, main + region, mean)
    if len(main) != 6:
        detail = f"В основной части {len(main)} из 6 символов."
    elif len(region) not in (2, 3):
        detail = f"В коде региона {len(region)} символов. Требуются 2 или 3 цифры."
    elif not PLATE_PATTERN.fullmatch(main + region):
        expected = [LETTERS, *["0123456789"] * 3, LETTERS, LETTERS, *["0123456789"] * len(region)]
        positions = [f"{index} («{character}»)" for index, (character, allowed) in
                     enumerate(zip(main + region, expected, strict=True), 1) if character not in allowed]
        detail = "Символы не соответствуют формату в позициях " + ", ".join(positions) + "."
    else:
        minimum = min(scores, default=0.0)
        floor = max(.25, threshold-.25)
        if mean < threshold or minimum < floor:
            detail = (f"Оценка CTC: средняя {mean:.1%} при пороге {threshold:.1%}, "
                      f"минимальная {minimum:.1%} при пороге {floor:.1%}.")
            return OCRTrial(layout, fields, None, mean, "low_confidence", detail)
        return OCRTrial(layout, fields, main + region, mean)
    return OCRTrial(layout, fields, None, mean, "format", detail)


@lru_cache(maxsize=8)
def read_dictionary(content: str):
    config = yaml.safe_load(content)
    post = config["PostProcess"]
    steps = config["PreProcess"]["transform_ops"]
    resize = next(item["RecResizeImg"] for item in steps if "RecResizeImg" in item)
    decode = next(item["DecodeImage"] for item in steps if "DecodeImage" in item)
    shape = tuple(resize["image_shape"])
    characters = post["character_dict"]
    if (shape != (3, 48, 320) or post["name"] != "CTCLabelDecode"
            or decode["img_mode"] != "BGR" or decode["channel_first"] is not False
            or not isinstance(characters, list) or not characters
            or any(not isinstance(item, str) or len(item) != 1 for item in characters)
            or " " in characters or len(set(characters)) != len(characters)):
        raise ValueError("Некорректная конфигурация PP-OCRv5.")
    return shape, ("", *characters, " ")


class PaddleRecognizer:
    def __init__(self, inference: Inference, dictionary: Path):
        self.inference = inference
        try:
            # Equal-size writes may share a timestamp on Windows. The YAML is only a few KiB.
            self.shape, self.characters = read_dictionary(dictionary.read_text(encoding="utf-8"))
        except (OSError, KeyError, TypeError, ValueError, StopIteration, yaml.YAMLError) as error:
            raise AeroVisionError("Словарь PaddleOCR недоступен или повреждён. Запустите scripts/fetch_models.sh.") from error

    def _infer(self, images: list[Frame]) -> list[tuple[CharacterScore, ...]]:
        output = self.inference.run(ocr_tensor(images, self.shape))
        if (output.ndim != 3 or output.shape[0] != len(images) or output.shape[-1] != len(self.characters)
                or not np.isfinite(output).all() or output.min() < 0 or output.max() > 1.001
                or not np.allclose(output.sum(axis=-1), 1, atol=.005)):
            raise AeroVisionError(f"Модель OCR и словарь несовместимы: получен выход {output.shape}.")
        return [decode_ctc(field, self.characters) for field in output]

    def _read_layout(self, crop: Frame, name: str, boxes: tuple[Box, ...], threshold: float) -> OCRTrial:
        if any(right-left < 4 or bottom-top < 5 for left, top, right, bottom in boxes):
            return OCRTrial(name, (), None, 0.0, "geometry", "Одно из полей слишком мало для OCR.")
        images = [crop[top:bottom, left:right] for left, top, right, bottom in boxes]
        glyphs = self._infer(images)
        if name == "type1a":
            keys = ("top", "letters", "region") if len(boxes) == 3 else ("top", "bottom")
        else:
            keys = ("main", "region")
        fields = tuple(OCRField(key, box, "".join(item.symbol for item in tokens), tokens)
                       for key, box, tokens in zip(keys, boxes, glyphs, strict=True))
        return check_fields(name, fields, threshold)

    def _retry_type1a_letters(self, crop: Frame, primary: OCRTrial, threshold: float) -> OCRTrial | None:
        if primary.reason != "format" or len(primary.fields) != 3:
            return None
        top, letters, region = primary.fields
        survivor = normalized(letters.raw)
        if (len(survivor) != 1 or survivor not in LETTERS
                or not TYPE1A_TOP_PATTERN.fullmatch(normalized(top.raw))
                or not re.fullmatch(r"[0-9]{2,3}", normalized(region.raw))):
            return None
        left, y1, right, y2 = letters.box
        images = separated_letter_images(crop[y1:y2, left:right])
        if not images:
            return None
        isolated = self._infer(images)
        if any(len(tokens) != 1 for tokens in isolated):
            return None
        glyphs = tuple(tokens[0] for tokens in isolated)
        raw = "".join(glyph.symbol for glyph in glyphs)
        if (survivor not in normalized(raw)
                or min(glyph.score for glyph in glyphs) < max(.80, threshold)):
            return None
        candidate = replace(letters, raw=raw, characters=glyphs)
        return replace(check_fields("type1a", (top, candidate, region), threshold),
                       layout="type1a_isolated_letters")

    def read_type1a(self, crop: Frame, quality: float, threshold: float) -> Reading:
        boxes = type1a_fields(crop)
        if boxes is None:
            return Reading("", None, 0.0, quality, "geometry", "Две отдельные строки не найдены.")
        trial = self._read_layout(crop, "type1a", boxes, threshold)
        retry = self._retry_type1a_letters(crop, trial, threshold)
        chosen = retry if retry is not None and retry.text else trial
        raw = " ".join(field.raw for field in chosen.fields).strip()
        trials = (trial,) if retry is None else (trial, retry)
        return Reading(raw, chosen.text, chosen.score, quality, chosen.reason, chosen.detail, trials)

    def read(self, crop: Frame, quality: float, threshold: float) -> Reading:
        height, width = crop.shape[:2]
        if width < 22 or height < 7 or not 1.6 <= width / height <= 12:
            return Reading("", None, 0.0, quality, "geometry", f"Область {width}×{height} не подходит для однострочного знака.")
        boxes = plate_fields(crop)
        primary = self._read_layout(crop, "projection", boxes, threshold)
        trials = [primary]
        alternate = adaptive_layout(crop)
        if alternate is None and not primary.text:
            alternate = fixed_layout(width, height)
        if alternate is not None and alternate != boxes:
            trials.append(self._read_layout(crop, "alternative", alternate, threshold))
        selected = next((trial for trial in trials if trial.text), primary)
        raw = " ".join(field.raw for field in selected.fields).strip()
        accepted = {trial.text for trial in trials if trial.text}
        if len(accepted) > 1:
            return Reading(raw, None, selected.score, quality, "conflict",
                           "Разделения области дали разные допустимые строки.", tuple(trials))
        return Reading(raw, selected.text, selected.score, quality, selected.reason, selected.detail, tuple(trials))
