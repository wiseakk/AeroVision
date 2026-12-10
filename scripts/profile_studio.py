"""Профилирование Studio на фиксированных учебных кадрах через локальный HTTP."""

import argparse
from collections import defaultdict
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter, sleep
from unittest.mock import patch

import cv2
import httpx
import numpy as np
import uvicorn

from aerovision import pipeline, recognition, studio
from aerovision.config import ProcessingOptions, Settings, SimulationOptions
from aerovision.pipeline import Pipeline
from aerovision.simulator import sequence


def timing(function, times, key):
    @wraps(function)
    def measured(*args, **kwargs):
        start = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            times[key] += (perf_counter() - start) * 1000
    return measured


def cases(root):
    for index, sample in enumerate(sequence(SimulationOptions(seed=707, level=.2, frames=12))):
        path = root / f"case-{index:02}.png"
        assert cv2.imwrite(str(path), sample.frame)
        yield path


def direct(path, settings, options):
    times = defaultdict(float)
    start = perf_counter()
    payload = path.read_bytes()
    times["file_read"] = (perf_counter()-start)*1000
    start = perf_counter()
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    times["decode"] = (perf_counter()-start)*1000
    engine = timing(Pipeline, times, "pipeline_setup")(settings.model_dir, options)
    engine.detector.detect = timing(engine.detector.detect, times, "detection")
    engine.recognizer.read = timing(engine.recognizer.read, times, "ocr")
    with (patch.object(pipeline, "enhance_image", timing(pipeline.enhance_image, times, "preprocess")),
          patch.object(pipeline, "quality", timing(pipeline.quality, times, "preprocess")),
          patch.object(pipeline, "rectify", timing(pipeline.rectify, times, "preprocess"))):
        result = engine.process(image, preview=True)
    with patch.object(studio.cv2, "imencode", timing(studio.cv2.imencode, times, "jpeg")):
        response = timing(studio.result_payload, times, "response")(engine, result)
    timing(json.dumps, times, "response")(response, ensure_ascii=False, allow_nan=False)
    times["response"] -= times["jpeg"]
    if engine.device != options.device:
        raise RuntimeError(f"Запрошено {options.device}, реально {engine.device}.")
    return dict(times), fingerprint(response)


def fingerprint(response):
    rows = response["observations"]
    values = {"original": response["original"], "enhanced": response["enhanced"],
              "crop_original": response.get("crop_original"), "crop_enhanced": response.get("crop_enhanced"),
              "observations": rows}
    return sha256(json.dumps(values, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def http_measure(settings, paths, devices):
    app = studio.create_app(settings)

    @app.middleware("http")
    async def clock(request, call_next):
        start = perf_counter()
        response = await call_next(request)
        response.headers["Server-Timing"] = str((perf_counter()-start)*1000)
        return response

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=15, trust_env=False) as api:
                for _ in range(100):
                    if server.started:
                        break
                    sleep(.02)
                outputs = {}
                for device in devices:
                    options = ProcessingOptions(device=device)
                    params = {"options": options.model_dump_json(), "suffix": ".png"}
                    api.post("/api/process/image", params=params, content=paths[0].read_bytes()).raise_for_status()
                    samples = []
                    for path in paths:
                        content = path.read_bytes()
                        started = perf_counter()
                        response = api.post("/api/process/image", params=params, content=content).raise_for_status()
                        elapsed = (perf_counter()-started)*1000
                        server_ms = float(response.headers["Server-Timing"])
                        samples.append({"http_total": elapsed, "server_total": server_ms, "http_outside_asgi": elapsed-server_ms,
                                        "fingerprint": fingerprint(response.json())})
                    outputs[device] = samples
            return outputs
        finally:
            server.should_exit = True
            thread.join(10)


def run(output):
    with TemporaryDirectory(prefix="av-profile-") as raw:
        directory = Path(raw)
        settings = Settings.load()
        settings.data_dir = directory / "data"
        paths = list(cases(directory))
        http = http_measure(settings, paths, ("cpu", "cuda"))
        results = {}
        for device in http:
            options = ProcessingOptions(device=device)
            direct(paths[0], settings, options)
            samples = []
            for path, via_http in zip(paths, http[device], strict=True):
                row, signature = direct(path, settings, options)
                if signature != via_http["fingerprint"]:
                    raise RuntimeError("Режимы прямого и HTTP-вызова дали разные результаты.")
                samples.append({"id": path.name, **row, **via_http})
            names = sorted(set().union(*(row.keys() for row in samples)) - {"id", "fingerprint"})
            results[device] = {"samples": samples, "median_ms": {
                name: float(np.median([row.get(name, 0) for row in samples])) for name in names}}
        report = {"fixture_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in paths},
                  "count": len(paths), "detector": "hybrid", "results": results}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        for device, result in results.items():
            print(device, result["median_ms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--without-dictionary-cache", action="store_true",
                        help="Изолировать вклад повтора проверки YAML при тех же настройках приложения.")
    args = parser.parse_args()
    if args.without_dictionary_cache:
        with patch.object(recognition, "read_dictionary", recognition.read_dictionary.__wrapped__):
            run(args.output)
    else:
        run(args.output)


if __name__ == "__main__":
    main()
