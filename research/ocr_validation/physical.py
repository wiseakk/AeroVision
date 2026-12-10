"""Локальная разметка и проверка фотографий печатных учебных макетов."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter, time
from typing import Literal
from uuid import UUID, uuid4

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect
import uvicorn

from research.ocr.evaluate import to_csv
from research.ocr.metrics import summarize
from research.ocr_training.data import digest, write_json
from .calibrate import DEFAULT_MODELS, DEFAULT_ONNX, frozen_engines
from .print_sheet import CATALOG, catalog


MAX_UPLOAD = 32 * 1024**2
MAX_PIXELS = 52_000_000
MAX_PENDING = 8
PENDING_TTL = 15 * 60


class Conditions(BaseModel):
    distance_cm: int = Field(ge=20, le=2000)
    lighting: Literal["diffuse", "side", "dim"]
    angle_deg: int = Field(ge=0, le=75)
    movement: Literal["still", "pan"]


class Annotation(BaseModel):
    token: UUID
    sample_id: str
    preset_id: str
    box: tuple[int, int, int, int]
    conditions: Conditions


def sha(blob: bytes) -> str:
    return sha256(blob).hexdigest()


def encode_png(image: np.ndarray) -> bytes:
    ok, output = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Не удалось сохранить PNG.")
    return output.tobytes()


def decode_photo(blob: bytes) -> np.ndarray:
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError as error:
        raise ValueError("Установите зависимости разметки из requirements/research.txt.") from error

    if not blob or len(blob) > MAX_UPLOAD:
        raise ValueError("Выберите JPEG или PNG до 32 МиБ.")
    try:
        with Image.open(BytesIO(blob), formats=("JPEG", "PNG")) as source:
            if source.width * source.height > MAX_PIXELS or getattr(source, "n_frames", 1) != 1:
                raise ValueError("Выберите одиночное фото до 52 мегапикселей.")
            rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Повреждённое или неподдерживаемое фото. Выберите JPEG или PNG.") from error
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def crop_box(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    height, width = image.shape[:2]
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height and x2 - x1 >= 12 and y2 - y1 >= 8):
        raise ValueError("Рамка должна находиться внутри фото и иметь размер от 12×8 пикселей.")
    return image[y1:y2, x1:x2]


class PhysicalSession:
    def __init__(self, root: Path):
        self.root = root
        self.path = root / "manifest.json"
        self.checksum = root / "manifest.sha256"
        self.catalog = catalog()
        self.samples = {item["id"]: item for item in self.catalog["samples"]}
        self.presets = {item["id"] for item in self.catalog["capture_plan"]}
        self.lock = Lock()

    def initialize(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for folder in ("photos", "crops"):
            (self.root / folder).mkdir(exist_ok=True)
        if not self.path.exists():
            self.write({"schema": 1, "kind": "physical_teaching_props", "catalog_sha256": digest(CATALOG), "samples": []})

    def read(self) -> dict:
        if not self.path.exists() and not self.checksum.exists():
            return {"schema": 1, "kind": "physical_teaching_props", "catalog_sha256": digest(CATALOG), "samples": []}
        data = self.path.read_bytes()
        if sha(data) != self.checksum.read_text().strip():
            raise ValueError("SHA-256 manifest.json не совпадает с manifest.sha256.")
        manifest = json.loads(data)
        if (manifest["schema"], manifest["kind"], manifest["catalog_sha256"]) != (1, "physical_teaching_props", digest(CATALOG)):
            raise ValueError("Манифест относится к другой версии каталога.")
        return manifest

    def write(self, manifest: dict) -> None:
        write_json(self.path, manifest)
        temp = self.checksum.with_suffix(".tmp")
        temp.write_text(digest(self.path) + "\n", encoding="ascii")
        temp.replace(self.checksum)

    def verify_entry(self, item: dict) -> np.ndarray:
        annotation = Annotation.model_validate(item)
        identity = annotation.token.hex
        sample = self.samples.get(annotation.sample_id)
        if sample is None or sample["text"] != item["reference"] or annotation.preset_id not in self.presets:
            raise ValueError(f"{identity}: неверная карточка, эталон или режим.")
        images = []
        for field, directory in (("photo", "photos"), ("crop", "crops")):
            name = f"{directory}/{identity}.png"
            if item[field] != name:
                raise ValueError(f"{identity}: некорректный путь {field}.")
            path = self.root / name
            blob = path.read_bytes()
            if sha(blob) != item[f"{field}_sha256"]:
                raise ValueError(f"{identity}: SHA-256 {field} не совпадает.")
            frame = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"{identity}: повреждённый {field}.")
            images.append(frame)
        photo, crop = images
        if not np.array_equal(crop, crop_box(photo, annotation.box)):
            raise ValueError(f"{identity}: PNG вырезки отличается от размеченной области.")
        return crop

    def save(self, annotation: Annotation, pending: Path) -> dict:
        key = annotation.token.hex
        with self.lock:
            manifest = self.read()
            staged = pending / f"{key}.png"
            if not staged.is_file():
                raise ValueError("Сначала импортируйте фотографию.")
            if annotation.sample_id not in self.samples or annotation.preset_id not in self.presets:
                raise ValueError("Выберите известную карточку и режим съёмки.")
            blob = staged.read_bytes()
            photo_hash = sha(blob)
            if any(row["photo_sha256"] == photo_hash for row in manifest["samples"]):
                raise ValueError("Эта фотография уже добавлена в манифест.")
            photo = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
            crop = encode_png(crop_box(photo, annotation.box))
            item = annotation.model_dump(mode="json") | {
                "reference": self.samples[annotation.sample_id]["text"],
                "photo": f"photos/{key}.png", "photo_sha256": photo_hash,
                "crop": f"crops/{key}.png", "crop_sha256": sha(crop),
            }
            (self.root / item["photo"]).write_bytes(blob)
            (self.root / item["crop"]).write_bytes(crop)
            manifest["samples"].append(item)
            self.write(manifest)
            staged.unlink()
            return {"count": len(manifest["samples"]), "saved": key}


def create_app(root: Path, pending: Path) -> FastAPI:
    session = PhysicalSession(root)
    session.initialize()
    app = FastAPI(title="AeroVision · физические макеты", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.exception_handler(ValueError)
    @app.exception_handler(OSError)
    def session_error(request: Request, error):
        return JSONResponse({"detail": str(error)}, status_code=422)

    @app.get("/")
    def page():
        return FileResponse(Path(__file__).with_name("physical.html"), media_type="text/html")

    @app.get("/assets/{filename}")
    def assets(filename: Literal["physical.css", "physical.js"]):
        return FileResponse(Path(__file__).with_name(filename))

    @app.get("/api/session")
    def current():
        with session.lock:
            return session.catalog | {"count": len(session.read()["samples"])}

    @app.post("/api/photo")
    async def photo(request: Request):
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "Передайте исходные байты JPEG или PNG.")
        blob = bytearray()
        try:
            async for part in request.stream():
                if len(blob) + len(part) > MAX_UPLOAD:
                    raise HTTPException(413, "Выберите JPEG или PNG до 32 МиБ.")
                blob.extend(part)
            token = uuid4()

            def stage():
                with session.lock:
                    existing = []
                    expired = time() - PENDING_TTL
                    for path in pending.glob("*.png"):
                        if path.stat().st_mtime < expired:
                            path.unlink()
                        else:
                            existing.append(path)
                    if len(existing) >= MAX_PENDING:
                        raise HTTPException(429, "Слишком много неразмеченных фото. Сохраните или закройте открытые фото.")
                    image = encode_png(decode_photo(blob))
                    pending.mkdir(mode=0o700, exist_ok=True)
                    (pending / f"{token.hex}.png").write_bytes(image)

            await run_in_threadpool(stage)
            return {"token": str(token)}
        except ClientDisconnect as error:
            raise HTTPException(400, "Загрузка фотографии прервана.") from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/photo/{token}")
    def preview(token: UUID):
        path = pending / f"{token.hex}.png"
        if not path.is_file():
            raise HTTPException(404, "Фото отсутствует. Импортируйте его ещё раз.")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.delete("/api/photo/{token}", status_code=204)
    def discard(token: UUID):
        with session.lock:
            (pending / f"{token.hex}.png").unlink(missing_ok=True)
        return Response(status_code=204)

    @app.post("/api/annotation")
    def annotation(value: Annotation):
        try:
            return session.save(value, pending)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/manifest.json")
    def manifest():
        with session.lock:
            session.read()
            data = session.path.read_bytes()
        return Response(data, media_type="application/json", headers={
            "Content-Disposition": 'attachment; filename="manifest.json"', "Cache-Control": "no-store",
            "X-Manifest-SHA256": sha(data),
        })

    @app.get("/manifest.sha256")
    def manifest_sha256():
        with session.lock:
            session.read()
            data = session.path.read_bytes()
        return Response((sha(data) + "\n").encode("ascii"), media_type="text/plain", headers={
            "Content-Disposition": 'attachment; filename="manifest.sha256"', "Cache-Control": "no-store",
        })
    return app


def verify(root: Path) -> dict:
    session = PhysicalSession(root)
    manifest = session.read()
    seen = set()
    for item in manifest["samples"]:
        session.verify_entry(item)
        if item["photo_sha256"] in seen:
            raise ValueError("Повтор фотографии в манифесте.")
        seen.add(item["photo_sha256"])
    return manifest


def physical_evaluation(root: Path, output: Path, onnx: Path, models: Path, device: str) -> dict:
    manifest = verify(root)
    output.mkdir(parents=True, exist_ok=True)
    if not manifest["samples"]:
        status = {"status": "NOT RUN", "reason": "no_physical_photographs", "samples": 0}
        write_json(output / "report.json", status)
        return status
    session = PhysicalSession(root)
    engines, assets = frozen_engines(onnx, models, device)
    answers = []
    for item in manifest["samples"]:
        pixels = session.verify_entry(item)
        for name, engine in engines.items():
            started = perf_counter()
            result = engine.read(pixels)
            elapsed_ms = (perf_counter() - started) * 1000
            if engine.device != device:
                raise RuntimeError(f"{name}: устройство изменилось во время инференса.")
            answers.append({"model": name, "id": item["token"], "sample": item["sample_id"],
                            "preset": item["preset_id"], "crop_sha256": item["crop_sha256"],
                            "reference": item["reference"], **item["conditions"], **asdict(result), "elapsed_ms": elapsed_ms})
    summary = []
    for name in engines:
        selected = [row for row in answers if row["model"] == name]
        groups = [("all", selected)] + [(preset, [row for row in selected if row["preset"] == preset])
                                        for preset in sorted(session.presets)]
        for preset, items in groups:
            if items:
                metrics, _ = summarize(items)
                summary.append({"model": name, "preset": preset, "photos": len(items),
                                "latency_p50_ms": float(np.median([item["elapsed_ms"] for item in items])), **metrics})
    status = {"status": "RUN", "samples": len(manifest["samples"]), "summary": summary,
              "device": device, "manifest_sha256": digest(session.path), "assets": assets}
    write_json(output / "report.json", status | {"predictions": answers})
    to_csv(output / "summary.csv", summary)
    to_csv(output / "predictions.csv", answers)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    server = commands.add_parser("serve")
    server.add_argument("session", type=Path)
    server.add_argument("--port", type=int, default=8785)
    verifier = commands.add_parser("verify")
    verifier.add_argument("session", type=Path)
    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("session", type=Path)
    evaluator.add_argument("output", type=Path)
    evaluator.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    evaluator.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    evaluator.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.action == "serve":
        with TemporaryDirectory(prefix="ocr-physical-") as directory:
            uvicorn.run(create_app(args.session, Path(directory)), host="127.0.0.1", port=args.port)
    elif args.action == "verify":
        entries = verify(args.session)["samples"]
        print(f"Проверено фотографий и вырезок: {len(entries)}.")
    else:
        status = physical_evaluation(args.session, args.output, args.onnx, args.models, args.device)
        print(f"{status['status']} · фотографий: {status['samples']}")


if __name__ == "__main__":
    main()
