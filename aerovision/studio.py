import base64
from contextlib import asynccontextmanager
from dataclasses import asdict
import json
import logging
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory, gettempdir
import threading
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

import anyio
import cv2
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field, ValidationError
from starlette.background import BackgroundTask
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect

from research.ocr_validation.physical import create_app as create_physical_app

from . import __version__
from .benchmark import experiment, to_csv
from .capabilities import studio_capabilities
from .capture import decode_image, open_video, read_frames
from .config import CameraOptions, BenchmarkOptions, Options, ProcessingOptions, Settings, SimulationOptions
from .domain import AeroVisionError, Frame, TO_CYRILLIC
from .fusion import Fusion
from .player import router as player_router
from .fpv import MonitorSlot, camera_inventory, camera_source
from .pipeline import DETECTOR_FILE, OCR_DICTIONARY, OCR_FILE, Pipeline, Result
from .simulator import FPS, HEIGHT, WIDTH, sequence, write_fixture
from .storage import Storage
from .studio_additions import router as additions_router, store_upload


LOG = logging.getLogger(__name__)
STATIC = Path(__file__).with_name("static")


class LabRequest(Options):
    simulation: SimulationOptions = Field(default_factory=SimulationOptions)
    processing: ProcessingOptions = Field(default_factory=ProcessingOptions)


def preview_image(image: Frame, *, lossless: bool = False) -> str:
    height, width = image.shape[:2]
    scale = min(1.0, 900 / max(height, width))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if lossless:
        mimetype = "image/png"
        success, data = cv2.imencode(".png", image)
    else:
        mimetype = "image/jpeg"
        success, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 83])
    if not success:
        raise AeroVisionError("Не удалось закодировать превью.")
    return "data:" + mimetype + ";base64," + base64.b64encode(data).decode("ascii")


def result_payload(pipeline: Pipeline, result: Result, *, fusion: Fusion | None = None,
                   index: int = 0) -> dict:
    rows = []
    fused = {}
    if fusion:
        confirmed = {position: item for position, item in enumerate(result.observations) if item.detection.confirmed}
        fused = dict(zip(confirmed, fusion.update(index, list(confirmed.values())), strict=True))
    for position, observation in enumerate(result.observations):
        detection, reading = observation.detection, observation.reading
        row = {"raw": reading.raw, "text": reading.text, "confidence": reading.confidence,
               "quality": reading.quality, "reason": reading.reason, "detail": reading.detail,
               "box": detection.box, "detector": detection.source, "detection_score": detection.score,
               "confirmed_detection": detection.confirmed}
        if reading.text:
            row["display_text"] = reading.text.translate(TO_CYRILLIC)
        if position in fused:
            track, consensus = fused[position]
            row["track"] = track
            row["fusion"] = asdict(consensus) | {
                "display_text": (consensus.text or consensus.tentative).translate(TO_CYRILLIC),
            }
        analysis = observation.analysis
        if analysis is not None:
            row["diagnostics"] = {
                "crop_original": preview_image(analysis.original, lossless=True),
                "crop_processed": preview_image(analysis.processed, lossless=True),
                "perspective": analysis.perspective,
                "original": asdict(analysis.original_reading),
                "processed": asdict(analysis.processed_reading),
            }
            if analysis.rectified is not None and analysis.rectified_reading is not None:
                row["diagnostics"].update(crop_rectified=preview_image(analysis.rectified, lossless=True),
                                          rectified=asdict(analysis.rectified_reading))
        rows.append(row)
    height, width = result.original.shape[:2]
    output = {"type": "frame", "index": index, "width": width, "height": height,
              "latency_ms": result.latency_ms, "device": pipeline.device,
              "notes": pipeline.notes, "observations": rows}
    output["original"] = preview_image(result.original)
    output["enhanced"] = (preview_image(result.enhanced) if result.enhanced is not result.original
                          else output["original"])
    if result.crop_original is not None and result.crop_enhanced is not None:
        output["crop_original"] = preview_image(result.crop_original)
        output["crop_enhanced"] = preview_image(result.crop_enhanced)
    return output


def stream_frames(settings: Settings, source: Path, processing: ProcessingOptions,
                  *, allow_type1a: bool = False):
    try:
        with open_video(source) as capture:
            pipeline = Pipeline(settings.model_dir, processing)
            fusion = Fusion() if processing.fusion else None
            rate = capture.get(cv2.CAP_PROP_FPS)
            started = perf_counter()
            for index, pts, frame in read_frames(capture):
                result = pipeline.process(frame, preview=True, allow_type1a=allow_type1a)
                payload = result_payload(pipeline, result, fusion=fusion, index=index)
                payload.update(pts_ms=pts if pts is not None and math.isfinite(pts) else None, fps=(index+1) / (perf_counter()-started),
                               source_fps=rate if 0 < rate < 1000 else None)
                yield payload
        yield {"type": "end"}
    except (AeroVisionError, cv2.error, OSError) as error:
        yield {"type": "error", "message": str(error)}
    except Exception:
        LOG.exception("Ошибка видеопотока")
        yield {"type": "error", "message": "Ошибка видеопотока. Подробности записаны в журнал сервера."}


async def stream_response(iterator):
    try:
        while (item := await anyio.to_thread.run_sync(next, iterator, None)) is not None:
            yield json.dumps(item, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    finally:
        with anyio.CancelScope(shield=True):
            await anyio.to_thread.run_sync(iterator.close)


class VideoStream(StreamingResponse):
    def __init__(self, iterator, temporary: TemporaryDirectory | None = None):
        super().__init__(stream_response(iterator), media_type="application/x-ndjson")
        self.temporary = temporary

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        except ClientDisconnect:
            pass
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    if self.temporary:
                        await anyio.to_thread.run_sync(self.temporary.cleanup)


class BenchmarkJob:
    def __init__(self, models: Path, storage: Storage):
        self.models, self.storage = models, storage
        self.lock = threading.Lock()
        self.status = {"state": "idle"}

    def snapshot(self) -> dict:
        with self.lock:
            return self.status.copy()

    def update(self, **fields):
        with self.lock:
            self.status.update(fields)

    def start(self, options: BenchmarkOptions):
        with self.lock:
            if self.status["state"] == "running":
                raise HTTPException(409, "Эксперимент уже выполняется.")
            self.status = {"state": "running", "done": 0, "total": len(options.levels) * (options.clips+1)}
        thread = threading.Thread(target=self._run, args=(options,), daemon=True, name="benchmark")
        thread.start()

    def _run(self, options: BenchmarkOptions):
        try:
            report = experiment(self.models, options, lambda done, total: self.update(done=done, total=total))
            self.update(state="finished", run_id=self.storage.save(report))
        except (AeroVisionError, OSError, cv2.error) as error:
            self.update(state="error", error=str(error))
        except Exception:
            LOG.exception("Ошибка эксперимента")
            self.update(state="error", error="Ошибка эксперимента. Подробности записаны в журнал сервера.")


class LocalRequests:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        origin = headers.get("origin")
        expected_origin = f"{scope['scheme']}://{headers.get('host')}"
        if scope["method"] not in ("GET", "HEAD", "OPTIONS") and origin and origin != expected_origin:
            response = Response("Запрос с другого источника отклонён.", status_code=403)
            await response(scope, receive, send)
            return

        async def send_headers(message):
            if message["type"] == "http.response.start":
                outbound = MutableHeaders(scope=message)
                outbound["X-Content-Type-Options"] = "nosniff"
                outbound["Content-Security-Policy"] = (
                    "default-src 'self'; img-src 'self' data: blob:; object-src 'none'; "
                    "frame-ancestors 'none'; base-uri 'none'"
                )
            await send(message)

        await self.app(scope, receive, send_headers)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.load()
    capabilities = studio_capabilities()
    cv2.setNumThreads(2)
    storage = Storage(settings.data_dir / "experiments.sqlite3")
    benchmark = BenchmarkJob(settings.model_dir, storage)
    fpv = MonitorSlot()
    pending = Path(gettempdir()) / f"aerovision-physical-{uuid4().hex}"

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await anyio.to_thread.run_sync(fpv.close)
            shutil.rmtree(pending, ignore_errors=True)

    app = FastAPI(title="AeroVision", version=__version__, lifespan=lifespan)
    app.add_middleware(LocalRequests)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.mount("/physical-tool", create_physical_app(settings.data_dir / "physical-trials", pending))
    def live_processor(processing):
        pipeline = None

        def build():
            nonlocal pipeline
            if pipeline is None:
                pipeline = Pipeline(settings.model_dir, processing)
            fusion = Fusion() if processing.fusion else None
            processed = 0
            started = perf_counter()

            def analyze(image, index):
                nonlocal processed

                result = pipeline.process(image, preview=True, allow_type1a=True)
                payload = result_payload(pipeline, result, fusion=fusion, index=processed)
                processed += 1
                payload.update(index=index, pts_ms=None, fps=processed / max(perf_counter()-started, .001),
                               source_fps=None)
                return payload

            return analyze

        return build

    app.include_router(player_router(settings, result_payload))
    app.include_router(additions_router(settings, fpv, preview_image, capabilities, live_processor))

    @app.exception_handler(AeroVisionError)
    def app_error(request: Request, error: AeroVisionError):
        return Response(json.dumps({"detail": str(error)}, ensure_ascii=False),
                        status_code=422, media_type="application/json")

    @app.exception_handler(cv2.error)
    def opencv_error(request: Request, error: cv2.error):
        LOG.warning("OpenCV не обработал запрос: %s", error)
        return Response('{"detail":"OpenCV не удалось обработать входные данные."}',
                        status_code=422, media_type="application/json")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/settings")
    def current_settings():
        return {
            "version": __version__, "capture_backend": capabilities.capture_backend,
            "capabilities": asdict(capabilities), "processing": settings.processing, "camera": settings.camera,
            "simulator": SimulationOptions(), "benchmark": BenchmarkOptions(),
            "max_upload_mib": settings.max_upload_mib,
            "preset": {"name": "Pioneer FPV", "width": WIDTH, "height": HEIGHT, "fps": FPS},
            "cuda_provider": "CUDAExecutionProvider" in ort.get_available_providers(),
            "models": [{"name": name, "present": (settings.model_dir / file).is_file(),
                        "file": file} for name, file in (
                            ("YOLOX-tiny", DETECTOR_FILE), ("PP-OCRv5 eslav", OCR_FILE),
                            ("Словарь PaddleOCR", OCR_DICTIONARY),
                        )],
        }

    @app.get("/api/devices")
    def list_devices():
        return camera_inventory(capabilities.capture_backend, modes=False) if capabilities.live_recognition else []

    @app.post("/api/process/{kind}")
    async def process_upload(kind: Literal["image", "video"], request: Request,
                             options: Annotated[str | None, Field(max_length=4000)] = None,
                             suffix: str = "", diagnostics: bool = False):
        try:
            processing = ProcessingOptions.model_validate_json(options) if options else settings.processing
        except ValidationError as error:
            raise HTTPException(422, "Некорректные параметры обработки.") from error
        temporary = TemporaryDirectory(prefix="aerovision-")
        safe_suffix = suffix.lower() if re.fullmatch(r"\.[a-zA-Z0-9]{1,6}", suffix) else ".bin"
        path = Path(temporary.name) / ("input" + safe_suffix)
        handed_off = False
        try:
            await store_upload(request, path, settings.max_upload_mib * 1024**2)
            if kind == "video":
                iterator = stream_frames(settings, path, processing, allow_type1a=True)
                response = VideoStream(iterator, temporary)
                handed_off = True
                return response

            def analyze():
                image = decode_image(path)
                pipeline = Pipeline(settings.model_dir, processing)
                result = pipeline.process(image, preview=True, diagnostics=diagnostics, allow_type1a=True)
                return result_payload(pipeline, result) | {"diagnostic_mode": diagnostics}

            return await anyio.to_thread.run_sync(analyze)
        finally:
            if not handed_off:
                temporary.cleanup()

    # Compatibility for the Alpha 1 Linux NDJSON route. Both entry points
    # now reserve the same slot and use the exact same packet source.
    @app.post("/api/camera/{number}")
    def camera_stream(number: int, camera: CameraOptions | None = None,
                      processing: ProcessingOptions | None = None):
        if capabilities.capture_backend != "v4l2" or not capabilities.live_recognition:
            return JSONResponse({"type": "error", "message": "Для камеры используйте сеанс Studio."}, status_code=501)
        if not 0 <= number <= 9999 or camera is None or processing is None:
            raise HTTPException(422, "Недопустимый номер или параметры камеры.")
        try:
            fpv.ensure_available()
            source = camera_source("v4l2", f"/dev/video{number}", camera)
            identity = fpv.start(source.open, "v4l2", processor=live_processor(processing),
                                 cadence=processing.cadence)
        except AeroVisionError as error:
            return JSONResponse({"type": "error", "message": str(error)})

        monitor = fpv.get(identity)

        def items():
            version, last = -1, 0
            try:
                while True:
                    data = monitor.view(version, 2**53, recognition_after=last)
                    version = data["version"]
                    if data["state"] in ("error", "waiting") or data["recognition_error"]:
                        yield {"type": "error", "message": data["recognition_error"] or data["message"]}
                        return
                    if data["state"] == "ended":
                        yield {"type": "end"}
                        return
                    if item := data["recognition"]:
                        last = item["index"]
                        yield item
            finally:
                fpv.close(identity)

        response = VideoStream(items())
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.post("/api/sample")
    def sample_frame(processing: ProcessingOptions, diagnostics: bool = False):
        sample = next(sequence(SimulationOptions()))
        pipeline = Pipeline(settings.model_dir, processing)
        result = result_payload(pipeline, pipeline.process(sample.frame, preview=True, diagnostics=diagnostics))
        return result | {"truth": sample.text.translate(TO_CYRILLIC), "diagnostic_mode": diagnostics}

    @app.post("/api/lab/preview")
    def lab_preview(options: LabRequest):
        sample = next(sequence(options.simulation))
        if sample.frame is None:
            return {"clean": preview_image(sample.original), "state": sample.state, "truth": None}
        enabled = options.processing.enhance.model_copy(update={"enabled": True})
        enhanced_options = options.processing.model_copy(update={"enhance": enabled})
        baseline_options = options.processing.model_copy(update={"enhance": enabled.model_copy(update={"enabled": False})})
        baseline = Pipeline(settings.model_dir, baseline_options)
        enhanced = Pipeline(settings.model_dir, enhanced_options)
        return {"clean": preview_image(sample.original), "state": sample.state,
                "truth": sample.text.translate(TO_CYRILLIC) if sample.text else None,
                "baseline": result_payload(baseline, baseline.process(sample.frame, preview=True)),
                "enhance": result_payload(enhanced, enhanced.process(sample.frame, preview=True))}

    @app.post("/api/lab/export/{kind}")
    def lab_export(kind: Literal["image", "video"], options: SimulationOptions):
        temporary = TemporaryDirectory(prefix="aerovision-")
        path = Path(temporary.name) / "pioneer-fpv.zip"
        try:
            write_fixture(path, options, video=kind == "video")
        except Exception:
            temporary.cleanup()
            raise
        return FileResponse(path, filename=path.name, media_type="application/zip",
                            background=BackgroundTask(temporary.cleanup))

    @app.post("/api/benchmark", status_code=202)
    def start_experiment(options: BenchmarkOptions):
        benchmark.start(options)
        return benchmark.snapshot()

    @app.get("/api/benchmark/status")
    def benchmark_status():
        return benchmark.snapshot()

    @app.get("/api/benchmark/history")
    def experiment_history():
        return storage.history()

    @app.get("/api/benchmark/{run_id}")
    def experiment_report(run_id: int):
        report = storage.get(run_id)
        if report is None:
            raise HTTPException(404, "Эксперимент не найден.")
        return report

    @app.get("/api/benchmark/{run_id}/export/{kind}")
    def export_report(run_id: int, kind: Literal["csv", "json"]):
        report = experiment_report(run_id)
        body = to_csv(report) if kind == "csv" else json.dumps(report, ensure_ascii=False, indent=2)
        return Response(body, media_type="text/csv" if kind == "csv" else "application/json",
                        headers={"Content-Disposition": f'attachment; filename="aerovision-{run_id}.{kind}"'})

    return app
