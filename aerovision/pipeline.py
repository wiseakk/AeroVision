from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from .config import Device, ProcessingOptions
from .detection import Detector, GeometryDetector, HybridDetector, YoloXDetector
from .domain import Frame, Observation, intersection_over_union
from .enhance import enhance_image, quality, rectify
from .recognition import PaddleRecognizer, Recognizer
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

    @property
    def device(self) -> str:
        devices = {model.device for model in self.inferences}
        return next(iter(devices)) if len(devices) == 1 else "mixed"

    @property
    def notes(self) -> list[str]:
        return list(dict.fromkeys(model.note for model in self.inferences if model.note))

    def process(self, frame: Frame, *, preview: bool = False) -> Result:
        started = perf_counter()
        settings = self.options
        detections = self.detector.detect(frame, settings.detection_threshold)
        geometry = []
        use_perspective = settings.enhance.enabled and settings.enhance.perspective
        if use_perspective and settings.detector == "yolox" and detections:
            geometry = self.geometry.detect(frame, 0.30)
        observations = []
        crop_original = crop_enhanced = None
        for detection in detections:
            x1, y1, x2, y2 = detection.box
            crop = frame[y1:y2, x1:x2]
            original_crop = crop
            corners = detection.corners
            if use_perspective and corners is None:
                match = max(geometry, key=lambda item: intersection_over_union(item.box, detection.box), default=None)
                if match and intersection_over_union(match.box, detection.box) >= 0.55:
                    corners = match.corners
            if use_perspective and corners is not None:
                corrected = rectify(frame, corners)
                if corrected is not None:
                    crop = corrected
            estimate = quality(crop)
            processed = enhance_image(crop, settings.enhance)
            reading = self.recognizer.read(processed, estimate, settings.recognition_threshold)
            if preview and crop_original is None:
                crop_original, crop_enhanced = original_crop, processed
            observations.append(Observation(detection, reading))
        enhanced = enhance_image(frame, settings.enhance) if preview else frame
        return Result(frame, enhanced, observations, (perf_counter()-started)*1000,
                      crop_original, crop_enhanced)
