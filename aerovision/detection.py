from typing import Protocol

import cv2
import numpy as np

from .domain import AeroVisionError, Detection, Frame, TYPE1A_ASPECT, intersection_over_union
from .enhance import order_corners, rectify
from .recognition import type1a_fields
from .runtime import Inference


class Detector(Protocol):
    def detect(self, frame: Frame, threshold: float) -> list[Detection]: ...


class YoloXDetector:
    def __init__(self, inference: Inference):
        self.inference = inference
        self.size = 640

    def detect(self, frame: Frame, threshold: float) -> list[Detection]:
        height, width = frame.shape[:2]
        scale = min(self.size / height, self.size / width)
        resized = cv2.resize(frame, (max(1, int(width*scale)), max(1, int(height*scale))))
        padded = np.full((self.size, self.size, 3), 114, np.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        predictions = self.inference.run(tensor)[0]
        if predictions.shape != (8400, 6):
            raise AeroVisionError(f"Несовместимый выход детектора YOLOX: {predictions.shape}.")
        scores = predictions[:, 4] * predictions[:, 5]
        selected = np.flatnonzero(scores >= threshold)
        centers = predictions[selected, :2] / scale
        sizes = predictions[selected, 2:4] / scale
        left_top = np.maximum(centers - sizes / 2, 0)
        right_bottom = np.minimum(centers + sizes / 2, [width, height])
        boxes, confidences = [], []
        for left, right, score in zip(left_top, right_bottom, scores[selected], strict=True):
            box_size = right - left
            if box_size[0] >= 22 and box_size[1] >= 7:
                boxes.append([*left.tolist(), *box_size.tolist()])
                confidences.append(float(score))
        indices = cv2.dnn.NMSBoxes(boxes, confidences, threshold, 0.45)
        detections = []
        for index in np.asarray(indices, dtype=int).ravel()[:8]:
            x, y, w, h = boxes[index]
            detections.append(Detection((round(x), round(y), round(x+w), round(y+h)),
                                        confidences[index], "YOLOX"))
        return detections


class GeometryDetector:
    def detect(self, frame: Frame, threshold: float) -> list[Detection]:
        return self._detect(frame, threshold, compact=False)

    def detect_type1a(self, frame: Frame, threshold: float) -> list[Detection]:
        return self._detect(frame, threshold, compact=True)

    def _detect(self, frame: Frame, threshold: float, *, compact: bool) -> list[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        if compact:
            background, highlight = np.percentile(blurred, (88, 99))
        else:
            background = np.percentile(blurred, 88)
        cutoff = max(120, min(200, int(background) + 12))
        if compact and highlight < 120:
            # In underexposed frames even the white card may fall below 120.
            # Leave headroom for noise on the card. Local contrast, shape and
            # OCR acceptance checks below remain independent of this mask.
            cutoff = max(55, min(int(highlight * .87), int(background) + 12))
        mask = cv2.threshold(blurred, cutoff, 255, cv2.THRESH_BINARY)[1]
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 135 <= area <= width * height * 0.28:
                continue
            hull = cv2.convexHull(contour)
            shape = cv2.approxPolyDP(hull, 0.025 * cv2.arcLength(hull, True), True)
            if len(shape) != 4:
                shape = cv2.boxPoints(cv2.minAreaRect(contour))
            corners = order_corners(shape.reshape(4, 2))
            corners = np.clip(corners, [0, 0], [width-1, height-1]).astype(np.float32)
            left, top, w, h = cv2.boundingRect(corners)
            aspect = w / h
            fill = area / max(cv2.contourArea(corners), 1)
            minimum, maximum = TYPE1A_ASPECT if compact else (2.0, 7.5)
            if w < (48 if compact else 32) or h < (32 if compact else 8) or not minimum <= aspect <= maximum or fill < 0.63:
                continue
            inside = np.zeros((h, w), np.uint8)
            offset = np.array([left, top])
            cv2.fillConvexPoly(inside, np.rint(corners - offset).astype(np.int32), 255)
            pixels = gray[top:top+h, left:left+w][inside > 0]
            if not pixels.size:
                continue
            low, high = np.percentile(pixels, [8 if compact else 12, 88])
            if high - low < 36:
                continue
            score = float(min(0.94, 0.40 + 0.23 * fill + min(high-low, 150) / 550))
            if score >= threshold:
                detections.append(Detection((left, top, left+w, top+h), score, "Геометрия", corners, confirmed=False))
        candidates = sorted(detections, key=lambda detection: detection.score, reverse=True)[:8]
        if compact:
            return [item for item in candidates
                    if (crop := rectify(frame, item.corners, compact=True)) is not None
                    and type1a_fields(crop) is not None]
        return candidates


class HybridDetector:
    def __init__(self, neural: Detector, geometry: Detector):
        self.neural = neural
        self.geometry = geometry

    def detect(self, frame: Frame, threshold: float, *,
               compact: list[Detection] | None = None) -> list[Detection]:
        # Default Studio mode can corroborate a weak neural proposal with
        # an independent contour or two separate text bands. Custom thresholds
        # and lab runs keep the original detector semantics.
        fallback = compact is not None and threshold == .30
        neural = self.neural.detect(frame, .02 if fallback else threshold)
        geometry = self.geometry.detect(frame, threshold)
        used = set()
        detections = []
        for detection in neural:
            if fallback and detection.score < threshold:
                x1, y1, x2, y2 = detection.box
                match = max(compact, key=lambda g: intersection_over_union(g.box, detection.box), default=None)
                if match and intersection_over_union(match.box, detection.box) >= (.60 if detection.score < .05 else .50):
                    if all(intersection_over_union(match.box, old.box) < .50 for old in detections):
                        detections.append(Detection(match.box, detection.score, "YOLOX + две строки"))
                    continue
                if detection.score >= .05 and type1a_fields(frame[y1:y2, x1:x2]) is not None:
                    detections.append(Detection(detection.box, detection.score, "YOLOX + две строки"))
                    continue
            matches = [(intersection_over_union(detection.box, candidate.box), index)
                       for index, candidate in enumerate(geometry) if index not in used]
            overlap, index = max(matches, default=(0.0, -1))
            if fallback and detection.score < threshold and overlap < (.76 if detection.score < .10 else .70):
                continue
            if overlap >= 0.55:
                candidate = geometry[index]
                used.add(index)
                detections.append(Detection(detection.box, detection.score, "YOLOX + геометрия", candidate.corners))
            else:
                detections.append(detection)
        detections.extend(candidate for index, candidate in enumerate(geometry) if index not in used)
        return detections[:8]
