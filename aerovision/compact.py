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


def retry(net: Inference, frame: Frame, box, aligned: Frame, reading: Reading, threshold: float) -> Reading:
    """Check rejected crops against an independently estimated local quadrilateral."""
    if reading.reason not in ("format", "conflict"):
        return reading
    from .enhance import order_corners

    x, y, r, b = box
    w, h = r-x, b-y
    dx, dy = max(3, w//8), max(4, h//3)
    patch = frame[max(0,y-dy):b+dy,max(0,x-dx):r+dx]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(cv2.GaussianBlur(gray,(3,3),0),0,255,cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return reading
    hull = cv2.convexHull(max(contours,key=cv2.contourArea))
    quad = cv2.approxPolyDP(hull, .025*cv2.arcLength(hull,True), True)
    if len(quad)!=4 or not .42*w*h <= cv2.contourArea(quad) <= 1.4*w*h:
        return reading
    src = order_corners(quad.reshape(4,2))
    sides = np.linalg.norm(src-np.roll(src,1,axis=0),axis=1)
    aspect = (sides[1]+sides[3]) / (sides[0]+sides[2])
    if not 1.14 <= aspect <= 7:
        return reading
    width, height = (330,220) if aspect < 2.12 else (416,88)
    dst = np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    votes = {}
    for margin in (0., .025, -.018):
        expanded = (src-src.mean(axis=0))*(1+margin)+src.mean(axis=0)
        warp = cv2.getPerspectiveTransform(expanded,dst)
        crop = cv2.warpPerspective(patch,warp,(width,height),flags=cv2.INTER_CUBIC)
        value, low, mean = predict(net,crop)
        if PLATE_PATTERN.fullmatch(value) and low >= max(.70,threshold) and mean >= max(.94,threshold):
            votes.setdefault(value,[]).append(mean)
    if len(votes) != 1:
        return reading
    value, scores = next(iter(votes.items()))
    if len(scores) < 2:
        return reading
    if predict(net,aligned)[0] != value and len(scores) < 3 and not consistent(value,normalized(reading.raw)):
        return reading
    return Reading(value,value,min(scores),reading.quality,detail="CompactOCR · уточнение перспективы",
                   trials=reading.trials)


def motion_retry(net: Inference, original: Frame, aligned: Frame, reading: Reading,
                 threshold: float) -> Reading:
    """Check a horizontal motion residual at two scales on rejected elongated signs."""
    if reading.reason not in ("format", "conflict") or aligned.shape[1] < 2.5*aligned.shape[0]:
        return reading
    votes = {}
    for image in (original, aligned):
        for size in (3, 5):
            smooth = cv2.blur(image, (size, 1))
            sharpened = cv2.addWeighted(image, 2., smooth, -1., 0)
            value, minimum, mean = predict(net, sharpened)
            if PLATE_PATTERN.fullmatch(value) and minimum >= max(.65, threshold) and mean >= max(.93, threshold):
                votes.setdefault(value, []).append(mean)
        if original is aligned:
            break
    if len(votes) != 1:
        return reading
    value, scores = next(iter(votes.items()))
    if len(scores) < 2:
        return reading
    if not any(predict(net, image)[0] == value for image in (aligned, original)):
        return reading
    return Reading(value, value, min(scores), reading.quality, detail="CompactOCR · горизонтальная резкость",
                   trials=reading.trials)
