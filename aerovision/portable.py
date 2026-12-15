"""Portable entry point. Uvicorn, Studio and the console share one process."""

import asyncio
from hashlib import file_digest
import http.client
import json
import os
from pathlib import Path
import socket
import sys
import threading
import traceback
import webbrowser


ROOT = Path(__file__).resolve().parents[1]


def verify(root):
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        with (root / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Контрольная сумма не совпала для {name}. Распакуйте архив заново.")


def ready(port):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        for path in ("/api/settings", "/"):
            client.request("GET", path)
            response = client.getresponse()
            body = response.read()
            if response.status != 200:
                raise RuntimeError(f"Studio {path} — HTTP {response.status}")
            if path == "/" and b"AeroVision Studio" not in body:
                raise RuntimeError("Стартовая страница Studio повреждена.")
            if path == "/api/settings" and not all(item["present"] for item in json.loads(body)["models"]):
                raise RuntimeError("Комплект моделей неполон.")
    finally:
        client.close()


async def serve():
    verify(ROOT)
    import uvicorn
    from .config import Settings
    from .studio import create_app

    settings = Settings.load()
    if sys.platform == "win32":
        home = Path(os.environ["LOCALAPPDATA"])
    else:
        home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    settings.data_dir = home / "AeroVision" / "data"
    settings.processing.device = "cpu"
    server = uvicorn.Server(uvicorn.Config(create_app(settings), log_level="warning",
                                           loop="asyncio", http="h11", ws="none",
                                           timeout_graceful_shutdown=5))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(30):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Сервер остановлен при запуске.")
                    await asyncio.sleep(.05)
                await asyncio.to_thread(ready, port)
            url = f"http://127.0.0.1:{port}/"
            print(f"Studio {url}", flush=True)
            print("Для завершения нажмите Enter в этом окне.", flush=True)
            if "--no-browser" not in sys.argv and not webbrowser.open(url):
                print("Не удалось открыть браузер. Скопируйте адрес Studio вручную.")

            def stop_on_enter():
                if sys.stdin.readline():
                    server.should_exit = True

            threading.Thread(target=stop_on_enter, daemon=True).start()
            await task
        finally:
            server.should_exit = True
            await task


if __name__ == "__main__":
    os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = "16777216"
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass
    except Exception as error:
        traceback.print_exc()
        print(f"Не удалось запустить AeroVision. {error}\nПроверьте распаковку архива и доступ к папке результатов.")
        if sys.stdin.isatty():
            input("Нажмите Enter для выхода.")
        sys.exit(1)
