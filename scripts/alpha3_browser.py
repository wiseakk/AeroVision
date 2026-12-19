"""Локальная проверка Studio. Из корня проекта запустите python -m scripts.alpha3_browser.

Нужны локальные модели, Node.js, модуль playwright и Chromium. При необходимости
укажите NODE_PATH и PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH. Сеть не требуется.
"""

import asyncio
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import uvicorn

from aerovision.config import ProcessingOptions, Settings, SimulationOptions
from aerovision.domain import TO_CYRILLIC
from aerovision.simulator import sequence
from aerovision.studio import create_app
from aerovision.video_files import synthetic_avi_writer


def fixtures(root: Path) -> list[str]:
    samples = list(sequence(SimulationOptions(seed=42, level=0, frames=20)))
    first = samples[0]
    second = next(sequence(SimulationOptions(seed=57, level=0)))
    for name, image in (("single.png", first.frame),
                        ("multi.png", np.hstack((first.frame, second.frame))),
                        ("empty.png", np.zeros_like(first.frame))):
        (root / name).write_bytes(cv2.imencode(".png", image)[1].tobytes())

    height, width = first.frame.shape[:2]
    writer = synthetic_avi_writer(root / "sample.avi", 5, (width, height))
    try:
        if not writer.isOpened():
            raise RuntimeError("Не удалось создать учебный AVI")
        for sample in samples:
            writer.write(sample.frame)
    finally:
        writer.release()
    return [sample.text.translate(TO_CYRILLIC) for sample in (first, second)]


async def run(root: Path) -> int:
    labels = fixtures(root)
    app = create_app(Settings(data_dir=root / "data", processing=ProcessingOptions(device="cpu")))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(15):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Studio завершила работу при запуске")
                    await asyncio.sleep(.01)
            tests = Path(__file__).with_suffix(".cjs")
            process = await asyncio.create_subprocess_exec("node", tests, url, root, *labels)
            return await process.wait()
        finally:
            server.should_exit = True
            await task


if __name__ == "__main__":
    # Сохраняем платформенную вёрстку, но не перечисляем реальные устройства.
    with (TemporaryDirectory(prefix="aerovision-browser-") as directory,
          patch("aerovision.studio.camera_inventory", return_value=[]),
          patch("aerovision.studio_additions.camera_inventory", return_value=[])):
        raise SystemExit(asyncio.run(run(Path(directory))))
