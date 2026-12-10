"""Сравнение замороженной ONNX-модели с PP-OCRv5 на закрытых выборках."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from aerovision.benchmark import MemorySampler
from aerovision.config import ROOT
from aerovision.recognition import PaddleRecognizer, normalized
from aerovision.runtime import Inference
from research.ocr.assets import validate_assets
from research.ocr.evaluate import read_manifest, score, to_csv
from research.ocr.metrics import edits, paired
from research.ocr.models import Prediction
from .adapter import CompactONNX
from .data import check_leakage, digest, GROUPS, historical_texts, load_manifest, protocol, read_image, write_json


SPLITS = ("test", "unseen", "historical_final")
MODELS = ("ppocr", "custom")
DEVICES = ("cpu", "cuda")


class PaddleControl:
    def __init__(self, models: Path, device: str, threshold: float):
        weights, dictionary = validate_assets(models, "ppocr")
        self.engine = Inference(weights, device)
        self.ocr = PaddleRecognizer(self.engine, dictionary)
        self.threshold = threshold

    @property
    def device(self) -> str:
        return self.engine.device

    def read(self, image: np.ndarray) -> Prediction:
        answer = self.ocr.read(image, 0.0, self.threshold)
        return Prediction(answer.raw, answer.text, answer.confidence, answer.reason)


def get_split(cards: Path, history: Path, split: str) -> tuple[Path, dict]:
    if split == "historical_final":
        return history / "final", read_manifest(history, "final")
    return cards / split, load_manifest(cards, split)


def measure(cards: Path, history: Path, onnx: Path, models: Path, split: str, name: str, device: str) -> dict:
    cv2.setNumThreads(2)
    folder, manifest = get_split(cards, history, split)
    threshold = protocol()["recognition_threshold"]
    with MemorySampler(measure_vram=device == "cuda") as memory:
        initial = memory.process.memory_info().rss / 1024**2
        engine = (PaddleControl(models, device, threshold) if name == "ppocr"
                  else CompactONNX(onnx, device, threshold))
        dummy = np.full((42, 190, 3), 218, np.uint8)
        cv2.putText(dummy, "LAB 12", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, .85, (18, 18, 18), 2)
        for _ in range(10):
            engine.read(dummy)
        rows = []
        for sample in manifest["samples"]:
            image = read_image(folder, sample)
            started = perf_counter()
            result = engine.read(image)
            rows.append({"id": sample["id"], "elapsed_ms": (perf_counter()-started)*1000, **asdict(result)})
        if engine.device != device:
            raise RuntimeError(f"{name}: запрошен {device}, фактически использован {engine.device}.")
        last = memory.process.memory_info().rss / 1024**2
    latency = [item["elapsed_ms"] for item in rows]
    peak_ram = max(initial, last, memory.ram)
    return {"model": name, "filter": "raw", "device": device, "split": split,
            "latency_p50_ms": float(np.percentile(latency, 50)), "latency_p95_ms": float(np.percentile(latency, 95)),
            "fps": len(rows)*1000/sum(latency), "ram_peak_mib": peak_ram, "ram_delta_mib": peak_ram-initial,
            "vram_peak_mib": memory.vram, "predictions": rows}


def interval(success: int, total: int) -> list[float]:
    rate = success/total
    z = 1.959963984540054
    scale = 1 + z*z/total
    midpoint = (rate + z*z/(2*total)) / scale
    radius = z * np.sqrt((rate*(1-rate) + z*z/(4*total))/total) / scale
    return [0.0 if success == 0 else float(midpoint-radius),
            1.0 if success == total else float(midpoint+radius)]


def paired_cer(control: list[dict], custom: list[dict], seed: int, count: int) -> dict:
    by_id = {entry["id"]: entry for entry in control}
    cases = []
    for entry in custom:
        expected = entry["reference"]
        if expected is not None:
            old = by_id[entry["id"]]
            cases.append((len(edits(expected, normalized(entry["raw"])))
                          - len(edits(expected, normalized(old["raw"]))), len(expected)))
    values = np.asarray(cases)
    draws = np.random.default_rng(seed).integers(0, len(values), size=(count, len(values)))
    sample = values[draws].sum(axis=1)
    bounds = np.percentile(sample[:, 0] / sample[:, 1], [2.5, 97.5])
    return {"cer_delta": float(values[:, 0].sum()/values[:, 1].sum()),
            "cer_ci_low": float(bounds[0]), "cer_ci_high": float(bounds[1])}


def evaluate(cards: Path, history: Path, onnx: Path, models: Path, output: Path) -> None:
    settings = protocol()
    manifests = {split: load_manifest(cards, split) for group in GROUPS.values() for split in group}
    check_leakage(manifests, historical_texts(history, settings))
    metadata = json.loads(onnx.with_suffix(".json").read_bytes())
    if (metadata["onnx_sha256"] != digest(onnx)
            or metadata["signature"]["manifests"] != {split: digest(cards / split / "manifest.json") for split in ("train", "val")}):
        raise ValueError("ONNX не связан с текущим замороженным обучением.")
    output.mkdir(parents=True, exist_ok=True)
    total, groups, confusions = [], [], []
    results = {}
    manifest_hashes = {}
    with TemporaryDirectory(prefix="ocr-training-benchmark-") as directory:
        path = Path(directory) / "worker.json"
        for split in SPLITS:
            folder, manifest = get_split(cards, history, split)
            manifest_hashes[split] = digest(folder / "manifest.json")
            for name in MODELS:
                for device in DEVICES:
                    subprocess.run([sys.executable, "-m", "research.ocr_training.evaluate", str(cards),
                                    str(onnx), str(path), "--history", str(history), "--models", str(models),
                                    "--worker", split, name, device], check=True)
                    row, strata, errors, predictions = score(json.loads(path.read_bytes()), manifest)
                    row["exact_ci"] = interval(row["exact"], row["positive"])
                    row["false_read_ci"] = interval(row["false_read"], row["negative"])
                    total.append(row)
                    extra = {"split": split, "device": device}
                    groups.extend(extra | item for item in strata)
                    confusions.extend(extra | item for item in errors)
                    results[(split, name, device)] = predictions
                    print(f"{split} {name} {device} · {row['exact']}/{row['positive']} "
                          f"CER={row['raw_cer']:.2%} FP={row['false_read']}/{row['negative']} "
                          f"p50={row['latency_p50_ms']:.2f} мс", flush=True)

    effects, parity = [], []
    for split in SPLITS:
        baseline, candidate = [results[(split, name, "cpu")] for name in MODELS]
        seed, resamples = settings["bootstrap_seed"], settings["bootstrap_resamples"]
        effects.append({"split": split, **paired(baseline, candidate, seed, resamples),
                        **paired_cer(baseline, candidate, seed, resamples)})
        for name in MODELS:
            first, second = [results[(split, name, device)] for device in DEVICES]
            identical = sum((a["id"], a["raw"], a["accepted"], a["reason"]) ==
                            (b["id"], b["raw"], b["accepted"], b["reason"])
                            for a, b in zip(first, second, strict=True))
            parity.append({"split": split, "model": name, "identical": identical, "samples": len(first)})
    base_model, _ = validate_assets(models, "ppocr")
    import onnxruntime as ort

    write_json(output / "report.json", {
        "manifests": manifest_hashes, "custom": metadata, "ppocr_bytes": base_model.stat().st_size,
        "environment": {"python": platform.python_version(), "system": platform.platform(),
                        "onnxruntime": ort.__version__, "opencv": cv2.__version__},
        "summary": total, "strata": groups, "paired": effects, "confusions": confusions, "cpu_cuda_parity": parity,
        "predictions": [{"split": split, "model": model, "device": device, "samples": items}
                        for (split, model, device), items in results.items()],
    })
    for name, rows in (("summary", total), ("strata", groups), ("paired", effects), ("confusions", confusions)):
        if rows:
            to_csv(output / f"{name}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cards", type=Path)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", type=Path, default=ROOT / "exports/ocr-research/cards")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        write_json(args.output, measure(args.cards, args.history, args.onnx, args.models, *args.worker))
    else:
        evaluate(args.cards, args.history, args.onnx, args.models, args.output)


if __name__ == "__main__":
    main()
