"""Independent CTC reading for hybrid Studio. No positional character repair."""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .domain import LETTERS, PLATE_PATTERN, Frame, Reading
from .recognition import decode_ctc, normalized, type1a_fields
from .runtime import Inference

MODEL = Path(__file__).with_name("compact-gru.onnx")
ALPHABET = ("", *LETTERS, *"0123456789", "?")


def tensor(crop: Frame, compact: bool) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if compact:
        h, w = gray.shape
        rows = [gray[round(h*a):round(h*b), round(.06*w):round(.94*w)] for a,b in ((.07,.49),(.49,.93))]
        gray = np.hstack([cv2.resize(part, (96,40), interpolation=cv2.INTER_AREA) for part in rows])
    else:
        gray = cv2.resize(gray,(192,40),interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(gray, (3,94))
    return np.clip((gray.astype(np.float32)-lo)*255/max(hi-lo,32),0,255).astype(np.uint8)[None]


def predict(net: Inference, crop: Frame) -> tuple[str,float,float]:
    two_rows = type1a_fields(crop) is not None
    if not two_rows and crop.shape[1] < 2 * crop.shape[0]:
        return "", 0., 0.
    logits = net.run(tensor(crop, two_rows)[None].astype(np.float32)/127.5-1)[0]
    probs = np.exp(logits-logits.max(axis=-1,keepdims=True))
    tokens = decode_ctc(probs/probs.sum(axis=-1,keepdims=True), ALPHABET)
    scores = [t.score for t in tokens] or [0.]
    return "".join(t.symbol for t in tokens), min(scores), sum(scores)/len(scores)


def consistent(left: str, right: str) -> bool:
    # Only compare two independently decoded strings. Never synthesize a replacement.
    return len(left) == len(right) and all(a == b or {a,b} == {"O","0"} for a,b in zip(left,right))


def resolve(net: Inference, original: Frame, aligned: Frame, reading: Reading,
            before: Reading, after: Reading, threshold: float) -> Reading:
    if reading.reason in ("geometry", "no_text", "low_confidence"):
        return reading
    value, minimum, mean = predict(net, aligned)
    if not value or value == reading.text:
        return reading
    valid = PLATE_PATTERN.fullmatch(value)
    if reading.text:
        if minimum >= max(.80, threshold) and mean >= max(.90, threshold):
            if aligned is original or predict(net,original)[0] != reading.text:
                return replace(reading, text=None, reason="conflict", detail="Две модели OCR дали разные ответы.")
        return reading
    if not valid or minimum < max(.40, threshold-.15) or mean < max(.85, threshold):
        return reading
    support = any(consistent(value, normalized(r.raw)) for r in (before,after))
    if not support:
        if minimum < max(.75, threshold):
            return reading
        if minimum < .98 and (aligned is original or predict(net,original)[0] != value):
            return reading
    return Reading(value, value, mean, reading.quality, detail="CompactOCR · полная строка", trials=reading.trials)
