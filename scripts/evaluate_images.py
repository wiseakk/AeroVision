"""Проверка локальных изображений по manifest.json, совместимая с AeroVision 0.1."""

import argparse
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def read_samples(manifest_path, decode, pattern):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["kind"] not in ("physical", "digital", "audit"):
        raise ValueError("Поле kind должно быть physical, digital или audit.")
    seen = set()
    for record in manifest["samples"]:
        if record["id"] in seen:
            raise ValueError(f"Повторный идентификатор: {record['id']}.")
        seen.add(record["id"])
        path = manifest_path.parent / record["image"]
        with path.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != record["sha256"]:
                raise ValueError(f"Неверная SHA-256 у {record['id']}.")
        image = decode(path)
        height, width = image.shape[:2]
        text, box = record["text"], record["box"]
        if (text is None) != (box is None):
            raise ValueError(f"У {record['id']} нужны оба эталона или два значения null.")
        if box is not None:
            x1, y1, x2, y2 = box
            if (not all(type(coordinate) is int for coordinate in box)
                    or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
                    or not pattern.fullmatch(text)):
                raise ValueError(f"Неверная разметка {record['id']}.")
        yield record, image


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def measure(samples, pipeline, enhanced, supports_diagnostics, quality, enhance_image, iou):
    totals = dict(positive=0, negative=0, tp=0, fp=0, negative_with_fp=0, candidates=0,
                  oracle_exact=0, oracle_refused=0, oracle_original_exact=0, oracle_processed_exact=0,
                  oracle_lost_after_enhance=0, oracle_recovered_after_enhance=0,
                  exact=0, refused=0, wrong=0, false_reads=0)
    detail = []
    for sample, image in samples:
        expected, target = sample["text"], sample["box"]
        processed = pipeline.process(image, diagnostics=True) if supports_diagnostics else pipeline.process(image)
        confirmed = [item for item in processed.observations if getattr(item.detection, "confirmed", True)]
        totals["candidates"] += len(processed.observations) - len(confirmed)
        group = "negative" if target is None else "positive"
        totals[group] += 1
        best = max(confirmed, key=lambda item: iou(item.detection.box, target), default=None) if target else None
        match = best if best is not None and iou(best.detection.box, target) >= .5 else None
        totals["tp"] += match is not None
        totals["fp"] += len(confirmed) - int(match is not None)
        totals["negative_with_fp"] += target is None and bool(confirmed)
        totals["false_reads"] += sum(bool(item.reading.text) for item in confirmed if item is not match)

        exact_crop = original_read = processed_read = None
        if target is not None:
            x1, y1, x2, y2 = target
            original = image[y1:y2, x1:x2]
            preprocessed = enhance_image(original, enhanced)
            if supports_diagnostics:
                exact_crop, original_read, processed_read = pipeline.compare_crops(original, preprocessed)
            else:
                threshold = pipeline.options.recognition_threshold
                original_read = pipeline.recognizer.read(original, quality(original), threshold)
                processed_read = (original_read if preprocessed is original else
                                  pipeline.recognizer.read(preprocessed, quality(preprocessed), threshold))
                exact_crop = processed_read
            original_correct = original_read.text == expected
            processed_correct = processed_read.text == expected
            totals["oracle_original_exact"] += original_correct
            totals["oracle_processed_exact"] += processed_correct
            totals["oracle_lost_after_enhance"] += original_correct and not processed_correct
            totals["oracle_recovered_after_enhance"] += processed_correct and not original_correct
            actual = match.reading.text if match else None
            totals["oracle_exact"] += exact_crop.text == expected
            totals["oracle_refused"] += exact_crop.text is None
            totals["exact"] += actual == expected
            totals["wrong"] += actual is not None and actual != expected
            totals["refused"] += actual is None

        detail.append({
            "id": sample["id"], "target": target, "expected": expected,
            "detector_match_iou": iou(match.detection.box, target) if match else None,
            "ocr_on_reference": None if exact_crop is None else {
                "accepted": exact_crop.text, "raw": exact_crop.raw, "reason": getattr(exact_crop, "reason", None),
                "original": original_read.text, "processed": processed_read.text,
            },
            "observations": [{
                "box": item.detection.box, "detector": item.detection.source,
                "confirmed": getattr(item.detection, "confirmed", True),
                "accepted": item.reading.text, "raw": item.reading.raw,
                "reason": getattr(item.reading, "reason", None),
            } for item in processed.observations],
        })
    totals["fn"] = totals["positive"] - totals["tp"]
    totals["precision"] = ratio(totals["tp"], totals["tp"] + totals["fp"])
    totals["recall"] = ratio(totals["tp"], totals["positive"])
    totals["negative_false_rate"] = ratio(totals["negative_with_fp"], totals["negative"])
    totals["oracle_exact_rate"] = ratio(totals["oracle_exact"], totals["positive"])
    totals["oracle_refusal_rate"] = ratio(totals["oracle_refused"], totals["positive"])
    totals["exact_rate"] = ratio(totals["exact"], totals["positive"])
    totals["refusal_rate"] = ratio(totals["refused"], totals["positive"])
    return totals, detail


def run(args) -> dict:
    sys.path.insert(0, str(args.project.resolve()))
    import cv2
    from aerovision import __version__
    from aerovision.capture import decode_image
    from aerovision.config import EnhanceOptions, ProcessingOptions
    from aerovision.domain import PLATE_PATTERN, intersection_over_union
    from aerovision.enhance import enhance_image, quality
    from aerovision.pipeline import DETECTOR_FILE, OCR_DICTIONARY, OCR_FILE, Pipeline

    cv2.setNumThreads(2)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    samples = list(read_samples(args.manifest, decode_image, PLATE_PATTERN))
    if not samples:
        raise ValueError("В наборе нет изображений.")
    rows, details = [], []
    for detector in ("yolox", "hybrid"):
        for enabled in (False, True):
            settings = EnhanceOptions(enabled=enabled)
            pipeline = Pipeline(args.models, ProcessingOptions(device=args.device, detector=detector, enhance=settings))
            diagnostic_api = hasattr(pipeline, "compare_crops")
            results, detail = measure(samples, pipeline, settings, diagnostic_api, quality, enhance_image,
                                      intersection_over_union)
            mode = {"detector": detector, "enhance": enabled, "device": pipeline.device}
            rows.append(mode | results)
            details.append(mode | {"samples": detail})
    weights = {}
    for name in (DETECTOR_FILE, OCR_FILE, OCR_DICTIONARY):
        with (args.models / name).open("rb") as file:
            weights[name] = file_digest(file, "sha256").hexdigest()
    import onnxruntime

    return {"aerovision": __version__, "manifest_kind": manifest["kind"],
            "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
            "weights_sha256": weights, "opencv": cv2.__version__, "onnxruntime": onnxruntime.__version__,
            "rows": rows, "detail": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json":
        parser.error("Укажите выходной путь с расширением .json.")
    try:
        report = run(args)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=report["rows"][0].keys())
            writer.writeheader()
            writer.writerows(report["rows"])
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
