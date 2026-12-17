"""Intel preview wrapper: existing Studio, only local files and synthetic inputs."""

import os
import re
import runpy
from pathlib import Path

if __name__ == "__main__":
    os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = "16777216"

import cv2
from fastapi.responses import HTMLResponse, JSONResponse

from aerovision import capture, fpv, simulator, studio
from aerovision.studio_additions import SCENARIOS

_core_create_app = studio.create_app
_REPLACED = {"/", "/api/devices", "/api/fpv/devices", "/api/fpv/device",
             "/api/camera/{number}"}
_UNSUPPORTED = "В Intel Preview доступны только учебные сцены и файлы."


class _SimulatorCV:
    """Select OpenCV's built-in MJPEG backend for the generated AVI."""

    @staticmethod
    def VideoWriter(path, codec, fps, size):
        return cv2.VideoWriter(path, cv2.CAP_OPENCV_MJPEG, codec, fps, size)

    def __getattr__(self, name):
        return getattr(cv2, name)


_core_file_capture = capture.file_capture


def open_preview_file(path):
    if Path(path).suffix.lower() == ".avi":
        reader = cv2.VideoCapture(str(path), cv2.CAP_OPENCV_MJPEG)
        if reader.isOpened():
            return reader
        reader.release()
    return _core_file_capture(path)


def create_preview_app(settings):
    page = (studio.STATIC / "index.html").read_text(encoding="utf-8")
    for value in ("device", "camera"):
        page, count = re.subn(rf'<option value="{value}">[^<]*</option>', "", page)
        if count != 1:
            raise RuntimeError(f"Unexpected Studio source selector: {value}")
    studio.BACKEND = "files-only"
    app = _core_create_app(settings)
    old = [route for route in app.router.routes if getattr(route, "path", None) in _REPLACED]
    if {route.path for route in old} != _REPLACED or len(old) != len(_REPLACED):
        raise RuntimeError("Unexpected Studio routes for Intel Preview")
    app.router.routes[:] = [route for route in app.router.routes if route not in old]

    @app.get("/", response_class=HTMLResponse)
    def home():
        return page

    @app.get("/api/devices")
    def devices():
        return []

    @app.get("/api/fpv/devices")
    def fpv_devices():
        return {"backend": "files-only", "devices": [], "decoders": [], "scenarios": SCENARIOS}

    @app.post("/api/fpv/device")
    @app.post("/api/camera/{number}")
    def no_camera():
        return JSONResponse({"detail": _UNSUPPORTED}, status_code=501)

    return app


if __name__ == "__main__":
    simulator.cv2 = _SimulatorCV()
    capture.file_capture = fpv.file_capture = open_preview_file
    studio.create_app = create_preview_app
    runpy.run_module("aerovision.portable", run_name="__main__")
