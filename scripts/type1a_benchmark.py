"""Offline Type 1A synthetic benchmark: python -m scripts.type1a_benchmark."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import cv2
import numpy as np

from aerovision.domain import Box, intersection_over_union

LETTERS = "ABEKMHOPCTYX"
REGIONS = ("77", "99", "50", "97", "177", "199", "750", "797")
BUCKETS = ("clear", "small", "perspective", "low_light", "motion", "glare")
NEGATIVES = ("empty", "sign", "single_line", "reversed_rows")


@dataclass(frozen=True)
class Spec:
    seed: int
    positives: int
    negatives: int
    parity: int
    buckets: tuple[str, ...] = BUCKETS


@dataclass(frozen=True)
class Sample:
    bucket: str
    frame: np.ndarray
    text: str | None = None
    box: Box | None = None
    oracle: np.ndarray | None = None


def split_spec(split: str) -> Spec:
    return {"tuning": Spec(173819, 120, 60, 0), "heldout": Spec(814730, 480, 240, 1)}[split]


def labels(split: str) -> list[str]:
    spec = split_spec(split)
    rng = np.random.default_rng(spec.seed)
    serials = rng.permutation(np.arange(spec.parity, 1000, 2))[:spec.positives]
    return [
        f"{rng.choice(list(LETTERS))}{serial:03d}"
        + "".join(rng.choice(list(LETTERS), size=2))
        + str(rng.choice(REGIONS[:4] if i % 2 == (i // 6) % 2 else REGIONS[4:]))
        for i, serial in enumerate(serials)
    ]


def _card(rows: tuple[str, ...], rng: np.random.Generator) -> np.ndarray:
    ink, paper = int(rng.integers(10, 52)), int(rng.integers(212, 254))
    card = np.full((220, 330, 3), paper, np.uint8)
    cv2.rectangle(card, (4, 4), (325, 215), (ink,) * 3, 2, cv2.LINE_AA)
    for row_i, value in enumerate(rows):
        font = int(rng.choice((cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
                               cv2.FONT_HERSHEY_COMPLEX)))
        baseline = (88, 174)[row_i] if len(rows) == 2 else 135
        weight = int(rng.integers(3, 6))
        scale = rng.uniform(1.95, 2.5)
        width = cv2.getTextSize(value, font, scale, weight)[0][0]
        cv2.putText(card, value, ((330 - width) // 2 + int(rng.integers(-8, 9)), baseline),
                    font, scale, (ink,) * 3, weight, cv2.LINE_AA)
    for x in (20, 310):
        cv2.circle(card, (x, 111), 4, (ink,) * 3, 1, cv2.LINE_AA)
    return card


def _background(rng: np.random.Generator) -> np.ndarray:
    coarse = rng.integers(20, 165, size=(8, 13, 3), dtype=np.uint8)
    frame = cv2.resize(coarse, (640, 384), interpolation=cv2.INTER_CUBIC)
    tone = tuple(int(t) for t in rng.integers(23, 140, size=3))
    cv2.ellipse(frame, (320, 210), (280, 132), 0, 0, 360, tone, -1, cv2.LINE_AA)
    return frame


def _sample(rng: np.random.Generator, bucket: str, text: str | None) -> Sample:
    frame = _background(rng)
    if bucket == "empty":
        return Sample(bucket, frame)
    if text is not None:
        rows = (text[:4], text[4:])
    else:
        rows = {
            "sign": ("PARK", "ZONE"),
            "single_line": ("A17B",),
            "reversed_rows": ("BC777", "A101"),
        }[bucket]
    card = _card(rows, rng)
    w = rng.uniform(64, 120) if bucket == "small" else rng.uniform(155, 282)
    h = w * 220 / 330
    x, y = rng.uniform(177, 461), rng.uniform(115, 270)
    quad = np.float32(((-w / 2, -h / 2), (w / 2, -h / 2),
                       (w / 2, h / 2), (-w / 2, h / 2)))
    tilt = rng.uniform(-.20, .20) if bucket == "perspective" else rng.uniform(-.036, .036)
    rotation = np.float32(((np.cos(tilt), -np.sin(tilt)), (np.sin(tilt), np.cos(tilt))))
    quad = quad @ rotation.T
    quad += np.float32((x, y))
    jitter = .09 if bucket == "perspective" else .012
    quad += rng.uniform(-jitter * w, jitter * w, size=(4, 2)).astype(np.float32)
    width, height = card.shape[1], card.shape[0]
    source = np.float32(((0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)))
    matrix = cv2.getPerspectiveTransform(source, quad)
    cv2.warpPerspective(card, matrix, (640, 384), dst=frame, borderMode=cv2.BORDER_TRANSPARENT)
    if bucket == "low_light":
        frame = np.clip(frame.astype(np.float32) * rng.uniform(.26, .48)
                        + rng.normal(0, 4, frame.shape[:2])[..., None], 0, 255).astype(np.uint8)
    elif bucket == "motion":
        kernel = np.zeros((9, 9), np.float32)
        kernel[4, :] = 1 / 9
        frame = cv2.filter2D(frame, -1, kernel)
    elif bucket == "glare":
        yy, xx = np.ogrid[:384, :640]
        cx, cy = x + w * rng.uniform(-.35, .35), y + h * rng.uniform(-.2, .2)
        glare = np.exp(-(((xx - cx) / (.21 * w)) ** 2 + ((yy - cy) / (.55 * h)) ** 2))
        frame = np.clip(frame.astype(np.float32) + glare[..., None] * rng.uniform(62, 115),
                        0, 255).astype(np.uint8)
    if text is None:
        return Sample(bucket, frame)
    x1, y1 = np.floor(quad.min(axis=0)).astype(int)
    x2, y2 = np.ceil(quad.max(axis=0)).astype(int) + 1
    box = (max(0, int(x1)), max(0, int(y1)), min(640, int(x2)), min(384, int(y2)))
    # Invert the actual scene transform after degradation. The oracle removes
    # only localization/pose error, not blur, glare, noise or sampling loss.
    oracle = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(quad, source), (width, height))
    return Sample(bucket, frame, text, box, oracle)


def samples(split: str):
    spec = split_spec(split)
    rng = np.random.default_rng(spec.seed + 1)
    for i, text in enumerate(labels(split)):
        yield _sample(rng, spec.buckets[i % len(spec.buckets)], text)
    for i in range(spec.negatives):
        yield _sample(rng, NEGATIVES[i % len(NEGATIVES)], None)


def count(case: Sample, observations, geometry_matched: bool, oracle: str | None) -> Counter:
    accepted = [item for item in observations if item.reading.text]
    out = Counter(frames=1, accepted_frames=int(bool(accepted)), accepted_observations=len(accepted))
    if case.text is None:
        out.update(negative=1, false_accept_negative_frames=int(bool(accepted)))
        return out
    assert case.box is not None
    hits = [intersection_over_union(item.detection.box, case.box) >= .5 for item in observations]
    exact = [hit and item.reading.text == case.text for hit, item in zip(hits, observations)]
    wrong = sum(bool(item.reading.text) and not good for good, item in zip(exact, observations))
    out.update(positive=1, geometry_matched=int(geometry_matched), detected=int(any(hits)),
               oracle_evaluated=1, oracle_accepted=int(bool(oracle)), oracle_exact=int(oracle == case.text),
               oracle_wrong_accept=int(bool(oracle) and oracle != case.text), e2e_exact=int(any(exact)),
               accepted_positive_frames=int(bool(accepted)), wrong_accept_positive_frames=int(bool(wrong)),
               wrong_accept_positive_observations=wrong)
    return out


def _ratio(counts: Counter, numerator: str, denominator: str):
    return {"n": counts[numerator], "N": counts[denominator],
            "rate": round(counts[numerator] / counts[denominator], 6) if counts[denominator] else None}


def summarize(counts: Counter) -> dict:
    return dict(counts=dict(counts), rates={
        "geometry_recall_iou_0_5": _ratio(counts, "geometry_matched", "positive"),
        "pipeline_detection_recall_iou_0_5": _ratio(counts, "detected", "positive"),
        "oracle_exact": _ratio(counts, "oracle_exact", "oracle_evaluated"),
        "oracle_wrong_per_accepted": _ratio(counts, "oracle_wrong_accept", "oracle_accepted"),
        "end_to_end_exact": _ratio(counts, "e2e_exact", "positive"),
        "wrong_accept_per_positive": _ratio(counts, "wrong_accept_positive_frames", "positive"),
        "wrong_accept_per_accepted_positive": _ratio(counts, "wrong_accept_positive_frames", "accepted_positive_frames"),
        "false_accept_per_negative": _ratio(counts, "false_accept_negative_frames", "negative"),
    })


def main() -> None:
    from aerovision.config import ProcessingOptions, Settings
    from aerovision.enhance import quality
    from aerovision.pipeline import DETECTOR_FILE, OCR_DICTIONARY, OCR_FILE, Pipeline
    import onnxruntime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("tuning", "heldout"), default="tuning")
    parser.add_argument("--models", type=Path, default=Settings.load().model_dir)
    parser.add_argument("--detectors", nargs="+", choices=("geometry", "yolox", "hybrid"),
                        default=("geometry", "yolox"))
    args = parser.parse_args()
    required = {OCR_FILE, OCR_DICTIONARY}
    if set(args.detectors) - {"geometry"}:
        required.add(DETECTOR_FILE)
    missing = [str(args.models / name) for name in sorted(required) if not (args.models / name).is_file()]
    if missing:
        parser.error("missing pinned model assets: " + ", ".join(missing))
    cv2.setNumThreads(2)
    engines = {detector: Pipeline(args.models, ProcessingOptions(
        device="cpu", detector=detector, enhance={"enabled": False})) for detector in args.detectors}
    reader = next(iter(engines.values()))
    spec = split_spec(args.split)
    scores = {mode: defaultdict(Counter) for mode in engines}
    elapsed = {mode: [] for mode in engines}
    digest = hashlib.sha256()
    for case in samples(args.split):
        digest.update(json.dumps((case.bucket, case.text, case.box)).encode("ascii"))
        digest.update(case.frame.tobytes())
        crop = case.oracle
        oracle = None
        geom = False
        if crop is not None and case.box is not None:
            digest.update(crop.tobytes())
            oracle = reader.recognizer.read_type1a(crop, quality(crop), reader.options.recognition_threshold).text
            geom = any(intersection_over_union(item.box, case.box) >= .5 for item in
                       reader.geometry.detect_type1a(case.frame, max(.45, reader.options.detection_threshold)))
        for mode, engine in engines.items():
            started = perf_counter()
            result = engine.process(case.frame, allow_type1a=True)
            elapsed[mode].append((perf_counter() - started) * 1000)
            row = count(case, result.observations, geom, oracle)
            scores[mode]["all"].update(row)
            scores[mode][case.bucket].update(row)

    print(json.dumps({
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "split": args.split, "seed": spec.seed, "fixture_sha256": digest.hexdigest(),
        "opencv": cv2.__version__, "numpy": np.__version__, "onnxruntime": onnxruntime.__version__,
        "platform": platform.platform(),
        "models": {name: hashlib.sha256((args.models / name).read_bytes()).hexdigest() for name in sorted(required)},
        "by_detector": {mode: {"p50_pipeline_ms": round(float(np.median(elapsed[mode])), 3),
                               "p95_pipeline_ms": round(float(np.percentile(elapsed[mode], 95)), 3),
                               "buckets": {key: summarize(row) for key, row in rows.items()}}
                        for mode, rows in scores.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
