from dataclasses import dataclass, field
from hashlib import file_digest
import csv
import io
import os
import platform
from pathlib import Path
import subprocess
import threading
from time import perf_counter
from typing import Callable

import cv2
import numpy as np
import onnxruntime as ort
import psutil

from .config import BenchmarkOptions
from .domain import Observation, Reading, intersection_over_union
from .fusion import vote
from .pipeline import DETECTOR_FILE, OCR_DICTIONARY, OCR_FILE, Pipeline
from .simulator import FPS, HEIGHT, WIDTH, Sample, sequence


def edit_distance(actual: str, expected: str) -> int:
    previous = list(range(len(expected)+1))
    for row, left in enumerate(actual, 1):
        current = [row]
        for col, right in enumerate(expected, 1):
            current.append(min(current[-1]+1, previous[col]+1, previous[col-1]+(left != right)))
        previous = current
    return previous[-1]


@dataclass
class Scores:
    visible: int = 0
    negative: int = 0
    dropped: int = 0
    blackouts: int = 0
    tp: int = 0
    fp: int = 0
    false_reads: int = 0
    correct: int = 0
    wrong: int = 0
    rejected: int = 0
    errors: int = 0
    characters: int = 0
    clips: int = 0
    fusion_correct: int = 0
    fusion_wrong: int = 0
    fusion_reject: int = 0
    latency: list[float] = field(default_factory=list)

    def record(self, sample: Sample, observations: list[Observation], latency: float) -> Reading | None:
        self.latency.append(latency)
        self.blackouts += sample.state == "blackout"
        observations = [item for item in observations if item.detection.confirmed]
        matched = None
        if sample.box is not None:
            overlaps = [intersection_over_union(sample.box, candidate.detection.box) for candidate in observations]
            index = max(range(len(overlaps)), key=overlaps.__getitem__, default=None)
            if index is not None and overlaps[index] >= 0.5:
                matched = observations[index]
        self.tp += matched is not None
        self.fp += len(observations) - int(matched is not None)
        self.false_reads += sum(candidate.reading.text is not None for candidate in observations if candidate is not matched)
        if sample.text is None:
            self.negative += 1
            return None
        self.visible += 1
        reading = matched.reading if matched else None
        text = reading.text if reading else None
        self.correct += text == sample.text
        self.wrong += text is not None and text != sample.text
        self.rejected += text is None
        self.errors += edit_distance(text or "", sample.text)
        self.characters += len(sample.text)
        return reading or Reading("", None, 0, 0)

    def record_clip(self, expected: str, readings: list[Reading]) -> None:
        self.clips += 1
        text = vote(readings).text
        self.fusion_correct += text == expected
        self.fusion_wrong += text is not None and text != expected
        self.fusion_reject += text is None

    def summary(self) -> dict:
        return {
            "processed": len(self.latency), "visible": self.visible, "negative": self.negative,
            "dropped": self.dropped, "blackout": self.blackouts, "tp": self.tp, "fp": self.fp,
            "fn": self.visible-self.tp,
            "precision": self.tp / (self.tp + self.fp) if self.tp + self.fp else None,
            "recall": self.tp / self.visible if self.visible else None,
            "exact_match": self.correct / self.visible if self.visible else None,
            "cer": self.errors / self.characters if self.characters else None,
            "correct": self.correct, "wrong": self.wrong, "rejected": self.rejected,
            "false_reads": self.false_reads, "clips": self.clips,
            "fusion_exact": self.fusion_correct / self.clips if self.clips else None,
            "fusion_correct": self.fusion_correct, "fusion_wrong": self.fusion_wrong,
            "fusion_rejected": self.fusion_reject,
            "fps": len(self.latency) * 1000 / sum(self.latency) if self.latency else None,
            "latency_p50_ms": float(np.percentile(self.latency, 50)) if self.latency else None,
            "latency_p95_ms": float(np.percentile(self.latency, 95)) if self.latency else None,
        }


class MemorySampler:
    def __init__(self, measure_vram: bool):
        self.measure_vram = measure_vram
        self.process = psutil.Process()
        self.ram = 0.0
        self.vram: float | None = None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()

    def _sample(self):
        while True:
            self.ram = max(self.ram, self.process.memory_info().rss / 1024**2)
            if self.measure_vram:
                try:
                    output = subprocess.check_output(
                        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                        stderr=subprocess.DEVNULL, text=True, timeout=1,
                    )
                    values = [int(value.strip()) for pid, _, value in (line.partition(",") for line in output.splitlines())
                              if pid.strip() == str(os.getpid()) and value.strip().isdigit()]
                    if values:
                        self.vram = max(self.vram or 0, sum(values))
                except (OSError, subprocess.SubprocessError):
                    self.measure_vram = False
            if self.done.wait(0.20):
                break


def run_benchmark(models: Path, options: BenchmarkOptions,
                  progress: Callable[[int, int], None] = lambda done, total: None) -> dict:
    enhanced_options = options.processing.model_copy(update={
        "enhance": options.processing.enhance.model_copy(update={"enabled": True}),
    })
    baseline_options = enhanced_options.model_copy(update={
        "enhance": enhanced_options.enhance.model_copy(update={"enabled": False}),
    })
    pipelines = {name: Pipeline(models, config) for name, config in (
        ("baseline", baseline_options), ("enhance", enhanced_options),
    )}
    warmup = next(sequence(options.simulation.model_copy(update={"level": 0.0, "frames": 1})))
    for pipeline in pipelines.values():
        pipeline.process(warmup.frame)
    started = perf_counter()
    rows = []
    total = len(options.levels) * (options.clips + 1)
    completed = 0
    for level in options.levels:
        settings = options.simulation.model_copy(update={"level": level, "seed": options.seed, "frames": options.frames})
        scores = {name: Scores() for name in pipelines}
        for clip in range(options.clips + 1):
            reads = {name: [] for name in pipelines}
            expected = None
            for sample in sequence(settings, clip=clip, negative=clip == options.clips):
                expected = sample.reference
                if sample.frame is None:
                    for score in scores.values():
                        score.dropped += 1
                    continue
                names = tuple(pipelines) if sample.index % 2 == 0 else tuple(reversed(pipelines))
                for name in names:
                    result = pipelines[name].process(sample.frame)
                    reading = scores[name].record(sample, result.observations, result.latency_ms)
                    if reading is not None:
                        reads[name].append(reading)
            if expected and options.processing.fusion:
                for name, score in scores.items():
                    score.record_clip(expected, reads[name][-8:])
            completed += 1
            progress(completed, total)
        for name, score in scores.items():
            rows.append({"mode": name, "level": level, "device": pipelines[name].device, **score.summary()})
    return {"rows": rows, "duration_sec": perf_counter()-started,
            "notes": list(dict.fromkeys(note for pipeline in pipelines.values() for note in pipeline.notes))}


def experiment(models: Path, options: BenchmarkOptions, progress=lambda done, total: None) -> dict:
    with MemorySampler(options.processing.device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers()) as memory:
        output = run_benchmark(models, options, progress)
    artifacts = {}
    names = (OCR_FILE, OCR_DICTIONARY) if options.processing.detector == "geometry" else (DETECTOR_FILE, OCR_FILE, OCR_DICTIONARY)
    for name in names:
        with (models / name).open("rb") as artifact:
            artifacts[name] = file_digest(artifact, "sha256").hexdigest()
    return {
        **output, "settings": options.model_dump(), "model_sha256": artifacts,
        "preset": {"width": WIDTH, "height": HEIGHT, "fps": FPS, "name": "Pioneer FPV"},
        "environment": {"python": platform.python_version(), "opencv": cv2.__version__,
                        "onnxruntime": ort.__version__, "numpy": np.__version__, "platform": platform.platform(),
                        "cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
                        "providers": ort.get_available_providers()},
        "peak_ram_mib": memory.ram, "peak_vram_mib": memory.vram,
    }


def to_csv(report: dict) -> str:
    output = io.StringIO(newline="")
    rows = [{"seed": report["settings"]["seed"], **row, "peak_ram_mib_run": report["peak_ram_mib"],
             "peak_vram_mib_run": report["peak_vram_mib"]} for row in report["rows"]]
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()
