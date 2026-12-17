"""Проверка частоты и повторного запуска FPV с настоящими моделями на учебном AVI."""

import argparse
from hashlib import sha256
from inspect import signature
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np
import onnxruntime
import psutil

from aerovision.config import ProcessingOptions, Settings
from aerovision.fpv import MonitorSlot, Replay
from aerovision.fusion import Fusion
from aerovision.pipeline import Pipeline
from aerovision.studio import result_payload
from scripts.fpv_stability import fixture


def resources(process):
    return {"rss_mib": round(process.memory_info().rss / 2**20, 2),
            "threads": process.num_threads(),
            "fds": process.num_fds() if hasattr(process, "num_fds") else None}


def session(slot, path, pipeline, cadence, seconds):
    process = psutil.Process()
    before = resources(process)
    timings, rss = [], []
    recognized = 0

    def build():
        fusion = Fusion()

        def analyze(image, index):
            nonlocal recognized
            start = monotonic()
            result = pipeline.process(image, preview=True, allow_type1a=True)
            data = result_payload(pipeline, result, fusion=fusion, index=len(timings))
            if pipeline.device != pipeline.options.device:
                raise RuntimeError(f"Смена устройства во время вывода: {pipeline.notes}")
            data["index"] = index
            recognized += any(item["text"] for item in data["observations"])
            timings.append((monotonic() - start) * 1000)
            return data

        return analyze

    # В Alpha 2 параметра cadence ещё нет. Измеряем исходный Monitor без подмены его цикла.
    options = {} if cadence == "alpha2" else {"cadence": cadence}
    version = frame = last = updates = 0
    started = monotonic()
    report_at = started + 1
    identity = slot.start(Replay(path, "normal", loop=True).open, "replay", processor=build, **options)
    monitor = slot.get(identity)
    try:
        while monotonic() - started < seconds:
            view = monitor.view(version, frame, wait=.5, recognition_after=last)
            version = view["version"]
            if view["state"] in ("error", "ended") or view["recognition_error"]:
                raise RuntimeError(view["recognition_error"] or view["message"])
            if item := view["frame"]:
                frame = item["index"]
            if item := view["recognition"]:
                if item["index"] <= last:
                    raise RuntimeError("Нарушена последовательность результатов")
                last = item["index"]
                updates += 1
            if monotonic() >= report_at:
                rss.append(resources(process)["rss_mib"])
                report_at += 1
        elapsed = monotonic() - started
    finally:
        closing = monotonic()
        slot.close(identity)
    close_ms = (monotonic() - closing) * 1000
    if monitor.thread.is_alive() or monitor.worker.is_alive() or slot.get(identity) is not None:
        raise RuntimeError("Не удалось освободить сеанс")
    if monitor.recognition_error or not updates or not recognized or not frame:
        raise RuntimeError(monitor.recognition_error or "Нет кадров или распознанных строк")
    steady = rss[min(10, len(rss) // 4):]
    n = max(1, len(steady) // 4)
    return dict(device=pipeline.device, cadence=cadence, seconds=round(elapsed, 3),
                frames=frame, preview_fps=round(frame / elapsed, 2),
                ocr_updates=updates, ocr_fps=round(updates / elapsed, 2),
                analyses_including_shutdown=len(timings), nonempty_including_shutdown=recognized,
                analysis_ms_p50_p95=np.percentile(timings, [50, 95]).round(2).tolist(),
                close_ms=round(close_ms, 2), before=before, after=resources(process),
                rss_steady_first_last_quarter_mib=[median(steady[:n]), median(steady[-n:])],
                rss_peak_sample_mib=max(rss))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--rounds", type=int, default=1)
    modes = ["eco", "balanced", "max"] if "cadence" in signature(MonitorSlot.start).parameters else ["alpha2"]
    parser.add_argument("--cadence", choices=modes, nargs="+", default=modes)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 2 or args.rounds < 1:
        parser.error("Нужны хотя бы 2 секунды и 1 запуск")
    cv2.setNumThreads(2)
    with TemporaryDirectory() as temp:
        path = Path(temp) / "signal.avi"
        fixture(path)
        print(json.dumps(dict(sha256=sha256(path.read_bytes()).hexdigest(), opencv=cv2.__version__,
                              ort=onnxruntime.__version__)), flush=True)
        pipeline = Pipeline(Settings.load().model_dir, ProcessingOptions(device=args.device))
        slot = MonitorSlot()
        with Replay(path, "normal", loop=False).open() as source:
            for _ in range(3):
                ok, image = source.capture.read()
                if not ok:
                    raise RuntimeError("Не удалось декодировать тестовый кадр")
                result_payload(pipeline, pipeline.process(image, preview=True, allow_type1a=True))
        if pipeline.device != args.device:
            raise RuntimeError(f"Устройство недоступно: {pipeline.notes}")
        for _ in range(args.rounds):
            for cadence in args.cadence:
                print(json.dumps(session(slot, path, pipeline, cadence, args.seconds)), flush=True)


if __name__ == "__main__":
    main()
