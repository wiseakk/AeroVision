"""Локальный покадровый просмотр с распознаванием в Studio."""

from asyncio import Event, Lock, create_task, wait_for
from contextlib import ExitStack, asynccontextmanager
from math import isfinite
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Annotated
from uuid import uuid4

import anyio
import cv2
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import UUID4, Field, ValidationError

from .capture import open_video
from .config import ProcessingOptions, Settings
from .domain import AeroVisionError
from .fusion import Fusion
from .pipeline import Pipeline
from .studio_additions import store_upload


IDLE_SECONDS = 120
SWEEP_SECONDS = 15


class Player:
    resources: ExitStack

    def __init__(self, path: Path, resources: ExitStack, models: Path,
                 processing: ProcessingOptions, result_payload, identity: str):
        self.identity = identity
        self.capture = resources.enter_context(open_video(path))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        count = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not (0 < self.fps < 1000 and 1 <= count <= 2**31 - 1 and isfinite(count / self.fps)):
            raise AeroVisionError("Не удалось определить длительность видео. Проверьте формат файла.")
        self.count = int(count)
        self.variable_rate = False
        self.pipeline = Pipeline(models, processing)
        self.result_payload = result_payload
        self.fusion = Fusion() if processing.fusion else None
        self.next_index = 0
        self.last_use = monotonic()

    def frame(self, index: int, seek: bool = False):
        if not 0 <= index < self.count:
            raise HTTPException(422, "Кадр за пределами видео.")
        started = monotonic()
        reposition = index != self.next_index
        # При ошибке следующая попытка должна заново установить позицию декодера.
        self.next_index = None
        if seek or reposition:
            self.fusion = Fusion() if self.pipeline.options.fusion else None
        if reposition and not self.capture.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise AeroVisionError("Декодер не поддерживает перемотку этого видео.")
        success, frame = self.capture.read()
        if not success or frame is None:
            if index and not reposition and not seek:
                # A container can overstate its frame count. Keep the last decoded frame.
                self.count = index
                return {"type": "end", "count": index}
            raise AeroVisionError("Не удалось прочитать кадр. Проверьте целостность видео.")
        nominal = index * 1000 / self.fps
        # OpenCV's native MJPEG decoder reports the next frame's time after read().
        timestamp = (nominal if self.capture.get(cv2.CAP_PROP_BACKEND) == cv2.CAP_OPENCV_MJPEG
                     else self.capture.get(cv2.CAP_PROP_POS_MSEC))
        pts = timestamp if isfinite(timestamp) and timestamp > 0 else nominal
        if abs(pts - nominal) > 1500 / self.fps:
            self.variable_rate = True
        if seek and index and self.variable_rate:
            raise AeroVisionError("Точная перемотка этого видео недоступна. Начните воспроизведение сначала.")
        if max(frame.shape[:2]) > 4096:
            raise AeroVisionError("Размер кадра превышает 4096 пикселей по одной из сторон.")
        result = self.pipeline.process(frame, preview=True, allow_type1a=True)
        payload = self.result_payload(self.pipeline, result, fusion=self.fusion, index=index)
        self.next_index = index + 1
        self.last_use = monotonic()
        payload.update(pts_ms=round(pts, 5), variable_rate=self.variable_rate, source_fps=self.fps,
                       fps=1 / max(.001, self.last_use - started))
        return payload


def router(settings: Settings, result_payload):
    # Один активный декодер на Studio. Закрытие и перемотка ждут окончания чтения.
    lock = Lock()
    current: Player | None = None
    latest_upload = None

    async def close_current():
        nonlocal current
        if current:
            old, current = current, None
            await anyio.to_thread.run_sync(old.resources.close)

    async def expire_idle(shutdown: Event):
        while not shutdown.is_set():
            try:
                await wait_for(shutdown.wait(), SWEEP_SECONDS)
            except TimeoutError:
                async with lock:
                    if current and monotonic() - current.last_use >= IDLE_SECONDS:
                        await close_current()

    @asynccontextmanager
    async def lifespan(app):
        shutdown = Event()
        task = create_task(expire_idle(shutdown))
        try:
            yield
        finally:
            shutdown.set()
            await task
            async with lock:
                await close_current()

    routes = APIRouter(prefix="/api/player", lifespan=lifespan)

    @routes.post("")
    async def open_file(request: Request, response: Response,
                        options: Annotated[str | None, Field(max_length=4000)] = None, suffix: str = "",
                        session_id: UUID4 | None = None):
        nonlocal current, latest_upload
        try:
            processing = ProcessingOptions.model_validate_json(options) if options else settings.processing
        except ValidationError as error:
            raise HTTPException(422, "Некорректные параметры обработки.") from error
        # Studio может закрыть видео ещё до доставки ответа с первым кадром.
        token = latest_upload = (session_id or uuid4()).hex
        response.headers["Cache-Control"] = "no-store"
        with ExitStack() as resources:
            folder = resources.enter_context(TemporaryDirectory(prefix="aerovision-player-"))
            extension = suffix.lower() if re.fullmatch(r"\.[a-zA-Z0-9]{1,6}", suffix) else ".bin"
            path = Path(folder) / ("video" + extension)
            await store_upload(request, path, settings.max_upload_mib * 1024**2)
            async with lock:
                if token != latest_upload:
                    raise HTTPException(409, "Выбрано другое видео.")
                await close_current()
                player = await anyio.to_thread.run_sync(
                    Player, path, resources, settings.model_dir, processing, result_payload, token)
                preview = await anyio.to_thread.run_sync(player.frame, 0)
                if await request.is_disconnected() or token != latest_upload:
                    raise HTTPException(409, "Загрузка отменена.")
                player.resources = resources.pop_all()
                current = player
                return {"id": player.identity, "count": player.count, "fps": player.fps, "frame": preview}

    def active(identity: str) -> Player:
        if not current or current.identity != identity:
            raise HTTPException(410, "Сеанс завершён. Откройте видео ещё раз.")
        return current

    @routes.post("/{identity}/frame/{index}")
    async def frame(identity: str, index: int, response: Response, seek: bool = False):
        response.headers["Cache-Control"] = "no-store"
        async with lock:
            return await anyio.to_thread.run_sync(active(identity).frame, index, seek)

    @routes.post("/{identity}/keepalive", status_code=204)
    async def keepalive(identity: str):
        async with lock:
            active(identity).last_use = monotonic()

    @routes.delete("/{identity}", status_code=204)
    async def close(identity: str):
        nonlocal latest_upload
        if identity == latest_upload:
            latest_upload = None
        async with lock:
            if current and current.identity == identity:
                await close_current()

    return routes
