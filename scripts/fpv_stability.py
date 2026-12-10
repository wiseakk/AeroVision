"""Длительная проверка общего FPV-конвейера на воспроизводимом учебном AVI."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import monotonic

import cv2
import psutil

from aerovision.config import SimulationOptions
from aerovision.fpv import MonitorSlot, Replay, SCENARIOS
from aerovision.simulator import FPS, HEIGHT, WIDTH, sequence


def fixture(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    try:
        if not writer.isOpened():
            raise RuntimeError("Не удалось создать учебное AVI/MJPEG.")
        for sample in sequence(SimulationOptions(seed=606, level=.2, frames=150)):
            if sample.frame is None:
                raise RuntimeError("Генератор выдал пустой кадр для контрольного AVI.")
            writer.write(sample.frame)
    finally:
        writer.release()


def run(output: Path, seconds: float, scenario: str, interval: float) -> dict:
    cv2.setNumThreads(2)
    output.mkdir(parents=True, exist_ok=True)
    clip = output / "training-signal.avi"
    fixture(clip)
    process = psutil.Process()
    initial_rss = process.memory_info().rss
    initial_fds, initial_threads = process.num_fds(), process.num_threads()
    slot = MonitorSlot()
    identity = slot.start(Replay(clip, scenario, loop=True).open, "replay")
    monitor = slot.get(identity)
    rows, states, samples, consumed = [], set(), [], 0
    frames_skipped = frame = version = 0
    started = monotonic()
    report_at = started
    peak_previews = 0
    try:
        while monotonic() - started < seconds:
            packet = monitor.view(version, frame, wait=interval)
            version = packet["version"]
            states.add(packet["state"])
            if packet["state"] in ("error", "ended"):
                raise RuntimeError(packet["message"])
            if item := packet["frame"]:
                frames_skipped += item["index"] - frame - 1
                frame = item["index"]
                samples.append(item["pipeline_ms"])
                consumed += 1
            if monotonic() >= report_at:
                with monitor.condition:
                    peak_previews = max(peak_previews, int(monitor.latest is not None))
                rows.append({"seconds": monotonic() - started, "rss_mib": process.memory_info().rss / 1024**2,
                             "fds": process.num_fds(), "preview_index": frame, **packet["metrics"]})
                report_at += 1
            monitor.stop_event.wait(interval)  # Медленный клиент намеренно пропускает превью.
    finally:
        slot.close(identity)
    if monitor.thread.is_alive() or not consumed:
        raise RuntimeError("Рабочий поток не остановился или не выдал предпросмотр.")
    steady = [item["rss_mib"] for item in rows if item["seconds"] >= min(10, seconds / 4)] or [rows[-1]["rss_mib"]]
    window = max(1, len(steady) // 4)
    report = {"scenario": scenario, "source": "synthetic_video_file", "physical_fpv": "NOT RUN",
              "video_sha256": sha256(clip.read_bytes()).hexdigest(),
              "seconds": monotonic() - started, "packets": monitor.measurements.received, "display_poll_interval_s": interval,
              "previews_consumed": consumed, "previews_skipped_by_slow_consumer": frames_skipped,
              "states": sorted(states), "reconnect_attempts": monitor.reconnects,
              "rss_initial_mib": initial_rss / 1024**2, "rss_peak_sampled_mib": max(row["rss_mib"] for row in rows),
              "rss_final_mib": process.memory_info().rss / 1024**2,
              "rss_steady_first_quarter_median_mib": median(steady[:window]),
              "rss_steady_last_quarter_median_mib": median(steady[-window:]),
              "peak_preview_slots_sampled": peak_previews,
              "fds_before_after": [initial_fds, process.num_fds()],
              "threads_before_after": [initial_threads, process.num_threads()],
              "sampled_pipeline_p50_ms": median(samples), "final_metrics": monitor.measurements.snapshot()}
    (output / "stability.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "stability.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--scenario", choices=SCENARIOS, default="mixed")
    parser.add_argument("--poll-interval", type=float, default=.15)
    args = parser.parse_args()
    if args.seconds <= 0 or args.poll_interval <= 0:
        parser.error("Время и интервал должны быть положительными.")
    print(json.dumps(run(args.output, args.seconds, args.scenario, args.poll_interval), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
