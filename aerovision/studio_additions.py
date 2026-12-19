"""Маршруты FPV-монитора и исследовательской лаборатории Studio."""

from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Annotated, Literal

import anyio
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import Field
from starlette.requests import ClientDisconnect

from research.ocr.assets import validate_assets
from research.ocr_training.adapter import CompactONNX
from research.ocr_training.data import digest, protocol as training_protocol
from research.ocr_training.evaluate import PaddleControl
from research.ocr_validation.calibrate import sigmoid

from . import __version__
from .capabilities import StudioCapabilities
from .capture import decode_image
from .config import CameraOptions, ProcessingOptions, Device, Options, ROOT, Settings
from .domain import AeroVisionError, PLATE_PATTERN
from .fpv import camera_formats, camera_inventory, camera_source, MonitorSlot, Replay, SCENARIOS
from .recognition import normalized


CALIBRATION = ROOT / "docs/validation/calibration-results.json"
ARTIFACTS = {
    "research-data": ("Сводка исследовательских измерений JSON", "docs/validation/research-center.json"),
    "training": ("Кривые обучения и CER", "docs/figures/ocr-training.png"),
    "training-metrics": ("Измерения по эпохам CSV", "docs/figures/ocr-training-epochs.csv"),
    "control-metrics": ("Модели 0.3 CSV", "docs/figures/ocr-research-summary.csv"),
    "comparison-metrics": ("Модели 0.4 CSV", "docs/figures/ocr-training-summary.csv"),
    "stability-metrics": ("Стабильность 0.6.1 JSON", "docs/validation/stability-audit-061.json"),
    "nightly-metrics": ("Часовой FPV-тест JSON", "docs/validation/nightly-stability.json"),
    "stability-plot": ("FPV · ресурсы, FPS и задержка", "docs/figures/nightly-stability.png"),
    "models": ("Кривые качества OCR", "docs/figures/ocr-training-comparison.png"),
    "calibration": ("Графики калибровки и риска", "docs/validation/ocr-confidence.png"),
    "calibration-pdf": ("Графики калибровки PDF", "docs/validation/ocr-confidence.pdf"),
    "calibration-metrics": ("Метрики калибровки CSV", "docs/validation/calibration-summary.csv"),
    "physical-kit": ("Печатный лист A4", "docs/validation/physical-cards.pdf"),
    "physical-catalog": ("Эталоны и план съёмки", "research/ocr_validation/physical-catalog.json"),
    "validation-notes": ("Отчёт о калибровке 0.5", "docs/OCR_VALIDATION.md"),
    "fpv-guide": ("Инструкция первого запуска FPV", "docs/FPV_FIRST_RUN.md"),
}


class FPVRequest(Options):
    path: str = Field(pattern=r"^(?:/dev/video[0-9]{1,6}|(?:dshow|avfoundation)-[0-9a-f]{16})$")
    camera: CameraOptions = Field(default_factory=CameraOptions)
    processing: ProcessingOptions | None = None


async def store_upload(request: Request, path: Path, limit: int):
    size = 0
    file = await anyio.open_file(path, "wb")
    try:
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, "Файл превышает настроенный лимит.")
            if chunk:
                await file.write(chunk)
    except ClientDisconnect as error:
        raise HTTPException(400, "Загрузка файла прервана.") from error
    finally:
        with anyio.CancelScope(shield=True):
            await file.aclose()
    if not size:
        raise HTTPException(422, "Файл пуст.")


@lru_cache(maxsize=6)
def laboratory_engine(name: str, path: Path, device: str, mtimes: tuple[int, ...]):
    threshold = training_protocol()["recognition_threshold"]
    if name == "ppocr":
        weights, dictionary = validate_assets(path, name)
        assets = {"ppocr_onnx_sha256": digest(weights), "ppocr_dictionary_sha256": digest(dictionary)}
        return PaddleControl(path, device, threshold), assets
    meta = json.loads(path.with_suffix(".json").read_bytes())
    checksum = digest(path)
    if checksum != meta["onnx_sha256"] or meta["architecture"] != "gru":
        raise AeroVisionError("Экспериментальный ONNX не соответствует своим метаданным.")
    return CompactONNX(path, device, threshold), {"custom_onnx_sha256": checksum}


def model_paths(settings: Settings, name: str):
    if name == "ppocr":
        return settings.model_dir / "eslav.onnx", settings.model_dir / "eslav.yml"
    path = settings.experimental_ocr
    return path, path.with_suffix(".json")


def laboratory_status(settings: Settings):
    return [{"id": name, "name": label, "experimental": name == "custom",
             "present": all(path.is_file() for path in model_paths(settings, name))}
            for name, label in (("ppocr", "PP-OCRv5 eslav"), ("custom", "CNN + BiGRU"))]


def compare(settings: Settings, path: Path, expected: str | None, device: Device, preview):
    image = decode_image(path)
    try:
        calibration = json.loads(CALIBRATION.read_bytes())
    except (OSError, ValueError):
        calibration = {}
    observations = []
    for model in laboratory_status(settings):
        name = model["id"]
        result = {**model, "device": None, "latency_ms": None, "score_calibrated": None,
                  "raw": None, "accepted": None, "reason": None, "exact": None, "raw_exact": None}
        try:
            if not model["present"]:
                raise AeroVisionError("Файлы модели отсутствуют. Проверьте конфигурацию и архив артефактов.")
            files = model_paths(settings, name)
            source = settings.model_dir if name == "ppocr" else files[0]
            engine, assets = laboratory_engine(name, source, device, tuple(item.stat().st_mtime_ns for item in files))
            start = perf_counter()
            reading = engine.read(image)
            result.update(asdict(reading), device=engine.device, latency_ms=(perf_counter() - start) * 1000)
            if expected is not None:
                result.update(exact=reading.accepted == expected, raw_exact=normalized(reading.raw) == expected)
            if reading.accepted is not None and all(calibration.get("assets", {}).get(key) == value
                                                      for key, value in assets.items()):
                fit = calibration["parameters"][name]
                result["score_calibrated"] = float(sigmoid(fit["intercept"] + fit["slope"] * (reading.score - .5)))
        except (AeroVisionError, OSError, ValueError, KeyError) as error:
            result["error"] = str(error)
        observations.append(result)
    valid = [item for item in observations if "error" not in item]
    agreement = None if len(valid) != 2 else ((valid[0]["raw"], valid[0]["accepted"], valid[0]["reason"])
                                              == (valid[1]["raw"], valid[1]["accepted"], valid[1]["reason"]))
    return {"version": __version__, "reference": expected, "models": observations, "agreement": agreement,
            "calibration_context": "Калибровка 0.5 на синтетических карточках, только для принятых строк.",
            "physical_fpv": "NOT RUN", "image": preview(image)}


def router(settings: Settings, slot: MonitorSlot, preview, capabilities: StudioCapabilities, live_processor) -> APIRouter:
    api = APIRouter()

    @api.get("/api/fpv/devices")
    def inventory(details: bool = True):
        available = capabilities.live_preview
        return {
            "backend": capabilities.capture_backend, "capabilities": asdict(capabilities),
            "devices": camera_inventory(capabilities.capture_backend, modes=details) if available else [],
            "decoders": sorted(camera_formats(capabilities.capture_backend)) if available else [], "scenarios": SCENARIOS,
        }

    if capabilities.live_preview:
        @api.post("/api/fpv/device")
        def live(options: FPVRequest):
            slot.ensure_available()
            processor = None
            if options.processing is not None:
                if not capabilities.live_recognition:
                    raise HTTPException(501, "Живое распознавание недоступно на этой платформе.")
                processor = live_processor(options.processing)
            source = camera_source(capabilities.capture_backend, options.path, options.camera)
            return {"id": slot.start(source.open, capabilities.capture_backend, processor=processor,
                                     cadence=options.processing.cadence if options.processing else "balanced")}
    else:
        @api.post("/api/fpv/device")
        def unsupported_live():
            raise HTTPException(501, "Предпросмотр камеры недоступен. Выберите локальное видео.")

    @api.post("/api/fpv/replay")
    async def playback(request: Request, suffix: str = ".avi",
                       scenario: Literal["normal", "jitter", "drops", "freeze", "corrupt", "disconnect", "blackout", "mixed"] = "normal",
                       loop: bool = False):
        slot.ensure_available()
        safe_suffix = suffix.lower() if re.fullmatch(r"\.[a-zA-Z0-9]{1,6}", suffix) else ".bin"
        temporary = TemporaryDirectory(prefix="aerovision-fpv-")
        path = Path(temporary.name) / ("replay" + safe_suffix)
        try:
            await store_upload(request, path, settings.max_upload_mib * 1024**2)
            source = Replay(path, scenario, loop)
            return {"id": slot.start(source.open, "replay", cleanup=temporary.cleanup)}
        except BaseException:
            temporary.cleanup()
            raise

    @api.get("/api/fpv/session/{identity}")
    def session(identity: str, response: Response, after: int = -1, frame_after: int = 0,
                recognition_after: int = 0):
        monitor = slot.get(identity)
        if monitor is None:
            raise HTTPException(404, "Сеанс FPV-монитора завершён.")
        response.headers["Cache-Control"] = "no-store"
        return monitor.view(after, frame_after, recognition_after=recognition_after)

    @api.delete("/api/fpv/session/{identity}")
    def stop(identity: str):
        slot.close(identity)
        return {"stopped": slot.get(identity) is None}

    @api.get("/api/research/library")
    def library():
        return {"models": laboratory_status(settings), "physical_fpv": "NOT RUN",
                "artifacts": [{"id": name, "label": title, "present": (ROOT / path).is_file(),
                               "url": f"/research-artifacts/{name}"} for name, (title, path) in ARTIFACTS.items()]}

    @api.get("/research-artifacts/{name}")
    def artifact(name: str):
        if name not in ARTIFACTS or not (path := ROOT / ARTIFACTS[name][1]).is_file():
            raise HTTPException(404, "Артефакт исследования отсутствует.")
        return FileResponse(path)

    @api.post("/api/model-lab")
    async def comparison(request: Request, device: Device = "auto",
                         reference: Annotated[str | None, Field(max_length=32)] = None):
        expected = normalized(reference or "") or None
        if expected and not PLATE_PATTERN.fullmatch(expected):
            raise HTTPException(422, "Эталон должен иметь формат учебного знака А123ВС00 или А123ВС000.")
        with TemporaryDirectory(prefix="aerovision-model-lab-") as directory:
            path = Path(directory) / "image"
            await store_upload(request, path, min(32, settings.max_upload_mib) * 1024**2)
            return await anyio.to_thread.run_sync(compare, settings, path, expected, device, preview)

    return api
