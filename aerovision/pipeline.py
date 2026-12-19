from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from . import compact as compact_ocr
from .config import Device, ProcessingOptions
from .detection import Detector, GeometryDetector, HybridDetector, YoloXDetector
from .domain import CropAnalysis, Frame, Observation, Reading, intersection_over_union
from .enhance import enhance_image, quality, rectify
from .recognition import PaddleRecognizer, Recognizer, type1a_fields
from .runtime import Inference


DETECTOR_FILE = "plate_yolox_tiny_640.onnx"
OCR_FILE = "eslav.onnx"
OCR_DICTIONARY = "eslav.yml"


@lru_cache(maxsize=6)
def load_model(path: Path, device: Device, revision: int) -> Inference:
    return Inference(path, device)


def inference_for(path: Path, device: Device) -> Inference:
    return load_model(path, device, path.stat().st_mtime_ns if path.is_file() else 0)


@dataclass(frozen=True)
class Result:
    original: Frame
    enhanced: Frame
    observations: list[Observation]
    latency_ms: float
    crop_original: Frame | None
    crop_enhanced: Frame | None


class Pipeline:
    def __init__(self, models: Path, options: ProcessingOptions):
        self.options = options
        self.geometry = GeometryDetector()
        self.detector: Detector = self.geometry
        self.inferences = []
        if options.detector != "geometry":
            detector_model = inference_for(models / DETECTOR_FILE, options.device)
            neural = YoloXDetector(detector_model)
            self.detector = neural if options.detector == "yolox" else HybridDetector(neural, self.geometry)
            self.inferences.append(detector_model)
        recognizer_model = inference_for(models / OCR_FILE, options.device)
        self.recognizer: Recognizer = PaddleRecognizer(recognizer_model, models / OCR_DICTIONARY)
        self.inferences.append(recognizer_model)
        self.verifier = None
        if options.detector == "hybrid":
            self.verifier = inference_for(compact_ocr.MODEL, options.device)
            self.inferences.append(self.verifier)

    @property
    def device(self) -> str:
        devices = {model.device for model in self.inferences}
        return next(iter(devices)) if len(devices) == 1 else "mixed"

    @property
    def notes(self) -> list[str]:
        return list(dict.fromkeys(model.note for model in self.inferences if model.note))

    def compare_crops(
        self, original: Frame, processed: Frame, *, allow_type1a: bool = False,
    ) -> tuple[Reading, Reading, Reading]:
        threshold = self.options.recognition_threshold
        # Pick the layout from the unenhanced geometry. Never infer it from
        # a format match or let an enhancement switch it mid-comparison.
        compact_reader = getattr(self.recognizer, "read_type1a", None) if allow_type1a else None
        reader = (compact_reader if compact_reader is not None and type1a_fields(original) is not None
                  else self.recognizer.read)
        before = reader(original, quality(original), threshold)
        after = before if processed is original else reader(processed, quality(processed), threshold)
        if before.reason == "conflict" or after.reason == "conflict":
            return before if before.reason == "conflict" else after, before, after
        if before.text and after.text and before.text != after.text:
            reading = replace(before, text=None, reason="conflict", detail="Исходная область и Enhance дали разные допустимые строки.")
        elif before.text:
            reading = before
        elif after.text or (after.reason not in ("geometry", "no_text") and after.confidence > before.confidence):
            reading = after
        else:
            reading = before
        return reading, before, after

    def process(self, frame: Frame, *, preview: bool = False, diagnostics: bool = False,
                allow_type1a: bool = False) -> Result:
        started = perf_counter()
        settings = self.options
        threshold = settings.detection_threshold
        compact = []
        if allow_type1a and isinstance(self.detector, HybridDetector):
            compact = self.geometry.detect_type1a(frame, max(.45, threshold))
            detections = self.detector.detect(frame, threshold, compact=compact)
        else:
            detections = self.detector.detect(frame, threshold)
            if allow_type1a and (detections or settings.detector == "geometry"):
                compact = self.geometry.detect_type1a(frame, max(.45, threshold))
        geometry = []
        # Geometry by itself is not a trusted detection in neural/hybrid mode.
        # It can supply corners to an overlapping confirmed detection.
        if allow_type1a and settings.detector == "geometry":
            for candidate in compact:
                if all(intersection_over_union(candidate.box, item.box) < .55 for item in detections):
                    detections.append(replace(candidate, confirmed=True, source="Геометрия 1А"))
            detections = detections[:8]
        use_perspective = settings.enhance.enabled and settings.enhance.perspective
        if use_perspective and settings.detector == "yolox" and detections:
            geometry = self.geometry.detect(frame, 0.30)
        observations = []
        crop_original = crop_enhanced = None
        height, width = frame.shape[:2]
        for detection in detections:
            if not detection.confirmed and not diagnostics and settings.detector != "geometry":
                continue
            x1, y1, x2, y2 = detection.box
            original = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
            if x2 <= 0 or y2 <= 0 or original.size == 0:
                reading = Reading("", None, 0.0, 0.0, "geometry", "Область вне кадра или имеет нулевой размер.")
                observations.append(Observation(detection, reading))
                continue

            aligned = original
            corners = detection.corners
            perspective = "disabled"
            compact_match = max(compact, key=lambda item: intersection_over_union(item.box, detection.box), default=None)
            if compact_match and intersection_over_union(compact_match.box, detection.box) >= .55:
                correction = rectify(frame, compact_match.corners, compact=True)
                if correction is not None and type1a_fields(correction) is not None:
                    aligned, perspective = correction, "rectified"
            if use_perspective and aligned is original:
                perspective = "no_corners"
                if corners is None:
                    match = max(geometry, key=lambda item: intersection_over_union(item.box, detection.box), default=None)
                    if match and intersection_over_union(match.box, detection.box) >= 0.55:
                        corners = match.corners
                if corners is not None:
                    corrected = rectify(frame, corners)
                    perspective = "invalid_corners" if corrected is None else "rectified"
                    if corrected is not None:
                        aligned = corrected
            processed = enhance_image(aligned, settings.enhance)
            before = after = None
            if detection.confirmed or diagnostics:
                reading, before, after = self.compare_crops(aligned, processed, allow_type1a=allow_type1a)
            else:
                reading = Reading("", None, 0.0, quality(original))
            if allow_type1a and detection.confirmed and getattr(self, "verifier", None) is not None:
                reading = compact_ocr.resolve(self.verifier, original, aligned, reading, before, after,
                                              settings.recognition_threshold)
                reading = compact_ocr.retry(self.verifier, frame, detection.box, aligned, reading,
                                            settings.recognition_threshold)
                reading = compact_ocr.motion_retry(self.verifier, original, aligned, reading,
                                                   settings.recognition_threshold)
            if not detection.confirmed:
                reading = replace(reading, text=None, reason="unconfirmed_detection",
                                  detail="Геометрический кандидат без совпадающей области YOLOX.")
            analysis = None
            if diagnostics:
                if aligned is original:
                    analysis = CropAnalysis(original, processed, perspective, before, after)
                else:
                    raw, _, _ = self.compare_crops(original, original, allow_type1a=allow_type1a)
                    analysis = CropAnalysis(original, processed, perspective, raw, after, aligned, before)
            if preview and crop_original is None:
                crop_original, crop_enhanced = original, processed
            observations.append(Observation(detection, reading, analysis))
        enhanced = enhance_image(frame, settings.enhance) if preview else frame
        return Result(frame, enhanced, observations, (perf_counter()-started)*1000,
                      crop_original, crop_enhanced)
