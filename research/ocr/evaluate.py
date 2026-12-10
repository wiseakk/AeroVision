"""Сравнение замороженных OCR-моделей и фильтров на локальных карточках."""

import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import aerovision
import cv2
import numpy as np
import onnxruntime as ort

from aerovision.benchmark import MemorySampler
from aerovision.config import EnhanceOptions, ROOT
from aerovision.enhance import enhance_image
from .assets import ASSETS_PATH, validate_assets
from .dataset import LOCK, validate_split, write_json
from .metrics import paired, summarize
from .models import load_model


PROTOCOL = Path(__file__).with_name("protocol.json")
MODELS = ("ppocr", "cct", "tesseract")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_manifest(directory: Path, split: str) -> dict:
    fixed = json.loads(LOCK.read_bytes())["splits"][split]["manifest_sha256"]
    path = directory / split / "manifest.json"
    if digest(path) != fixed:
        raise ValueError(f"{split}: SHA-256 манифеста отличается от зафиксированной.")
    manifest = json.loads(path.read_bytes())
    validate_split(manifest, split)
    return manifest


def validate_partition(directory: Path) -> dict:
    manifests = {split: read_manifest(directory, split) for split in ("dev", "final")}
    dev, final = (manifest["samples"] for manifest in manifests.values())
    if ({item["text"] for item in dev if item["text"]} & {item["text"] for item in final if item["text"]}
            or {item["sha256"] for item in dev} & {item["sha256"] for item in final}):
        raise ValueError("Разработка и финальный набор пересекаются.")
    return manifests


def load_image(directory: Path, sample: dict) -> np.ndarray:
    contents = (directory / sample["image"]).read_bytes()
    if sha256(contents).hexdigest() != sample["sha256"]:
        raise ValueError(f"{sample['id']}: SHA-256 изображения отличается.")
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if image is None or list(image.shape[1::-1]) != sample["roi_size"]:
        raise ValueError(f"{sample['id']}: размер изображения отличается от манифеста.")
    return image


def filter_settings(names: list[str]) -> EnhanceOptions:
    return EnhanceOptions(enabled=bool(names), perspective=False, **{
        name: name in names for name in ("denoise", "contrast", "sharpen", "stripes")
    })


def measure(directory: Path, split: str, assets: Path, model: str, mode: str) -> dict:
    settings = json.loads(PROTOCOL.read_bytes())
    cv2.setNumThreads(settings["opencv_threads"])
    selected_filter = filter_settings(settings["filters"][mode])
    os.environ["OMP_THREAD_LIMIT"] = str(settings["omp_thread_limit"])
    manifest = read_manifest(directory, split)
    answers = []
    with MemorySampler(measure_vram=False) as memory:
        initial_rss = memory.process.memory_info().rss / 1024**2
        engine = load_model(model, assets, settings)
        try:
            warmup = np.full((44, 196, 3), 218, np.uint8)
            cv2.line(warmup, (145, 3), (145, 40), (15, 15, 15), 2)
            cv2.putText(warmup, "P531KM 81", (5, 28), cv2.FONT_HERSHEY_SIMPLEX, .88, (21, 21, 21), 2)
            for _ in range(settings["warmup_frames"]):
                engine.read(enhance_image(warmup, selected_filter))
            for sample in manifest["samples"]:
                image = load_image(directory / split, sample)
                start = perf_counter()
                prediction = engine.read(enhance_image(image, selected_filter))
                elapsed = (perf_counter()-start)*1000
                answers.append({"id": sample["id"], "elapsed_ms": elapsed, **asdict(prediction)})
            final_rss = memory.process.memory_info().rss / 1024**2
        finally:
            close = getattr(engine, "close", None)
            if close is not None:
                close()
    latencies = [item["elapsed_ms"] for item in answers]
    peak_ram = max(initial_rss, final_rss, memory.ram)
    return {"model": model, "filter": mode, "latency_p50_ms": float(np.percentile(latencies, 50)),
            "latency_p95_ms": float(np.percentile(latencies, 95)), "fps": len(latencies)*1000/sum(latencies),
            "ram_peak_mib": peak_ram, "ram_delta_mib": peak_ram-initial_rss, "predictions": answers}


def to_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(run: dict, manifest: dict) -> tuple[dict, list[dict], list[dict], list[dict]]:
    labels = {sample["id"]: sample for sample in manifest["samples"]}
    predictions = run.pop("predictions")
    if len(predictions) != len(labels) or {item["id"] for item in predictions} != set(labels):
        raise ValueError("Набор предсказаний отличается от манифеста.")
    results = [{"reference": (sample := labels[item["id"]])["text"],
                **{factor: sample[factor] for factor in ("font", "size", "condition", "negative_kind")},
                **item} for item in predictions]
    summary, confusions = summarize(results)
    key = {name: run[name] for name in ("model", "filter")}
    stratified = []
    for factor in ("font", "size", "condition", "negative_kind"):
        for bucket in sorted({item[factor] for item in results if item[factor] is not None}):
            values, _ = summarize([item for item in results if item[factor] == bucket])
            stratified.append(key | {"factor": factor, "bucket": bucket} | values)
    errors = [key | {"reference_symbol": old, "recognized_symbol": new, "count": count}
              for (old, new), count in confusions.most_common()]
    return run | summary, stratified, errors, results


def run_research(directory: Path, output: Path, models: Path, split: str) -> None:
    settings = json.loads(PROTOCOL.read_bytes())
    manifest = validate_partition(directory)[split]
    for name in MODELS:
        validate_assets(models, name)

    output.mkdir(parents=True, exist_ok=True)
    summary, groups, confusions = [], [], []
    results = {}
    with TemporaryDirectory(prefix="ocr-measures-") as directory_temp:
        path = Path(directory_temp) / "worker.json"
        for name in MODELS:
            for mode in settings["filters"]:
                # Отдельный процесс для каждой пары модели и фильтра изолирует RSS.
                subprocess.run([sys.executable, "-m", "research.ocr.evaluate", str(directory), str(path),
                                "--models", str(models), "--split", split, "--worker", name, mode], check=True)
                entry, strata, errors, answers = score(json.loads(path.read_bytes()), manifest)
                summary.append(entry)
                groups.extend(strata)
                confusions.extend(errors)
                results[(name, mode)] = answers
                print(f"{split} {name} {mode} · exact={entry['exact']}/{entry['positive']} "
                      f"refused={entry['refused']} false={entry['false_read']}", flush=True)

    effects = []
    for (name, mode), result in results.items():
        comparator = ("ppocr", "raw") if mode == "raw" else (name, "raw")
        if (name, mode) != comparator:
            effect = paired(results[comparator], result, settings["paired_seed"], settings["paired_resamples"])
            effects.append({"model": name, "filter": mode, "against_model": comparator[0],
                            "against_filter": comparator[1], **effect})
    write_json(output / "report.json", {
        "split": split, "manifest_sha256": digest(directory / split / "manifest.json"),
        "protocol_sha256": digest(PROTOCOL), "assets_sha256": digest(ASSETS_PATH),
        "protocol": settings, "model_assets": json.loads(ASSETS_PATH.read_bytes()),
        "environment": {"aerovision": aerovision.__version__, "python": platform.python_version(),
                        "system": platform.platform(),
                        "onnxruntime": ort.__version__, "opencv": cv2.__version__, "numpy": np.__version__},
        "summary": summary, "strata": groups, "paired": effects, "confusions": confusions,
        "predictions": [{"model": name, "filter": mode, "samples": items}
                        for (name, mode), items in results.items()],
    })
    for name, rows in (("summary", summary), ("strata", groups), ("paired", effects), ("confusions", confusions)):
        if rows:
            to_csv(output / f"{name}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cards", type=Path, help="Каталог с зафиксированными dev и final.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("dev", "final"), required=True)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--worker", nargs=2, metavar=("MODEL", "FILTER"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, measure(args.cards, args.split, args.models, *args.worker))
        else:
            run_research(args.cards, args.output, args.models, args.split)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
