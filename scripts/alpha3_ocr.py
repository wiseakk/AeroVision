"""CPU-only, file-free evaluation on fictional signs. See docs/ALPHA3_OCR.md."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

from aerovision.config import ProcessingOptions
from aerovision.domain import LETTERS, intersection_over_union
from aerovision.pipeline import DETECTOR_FILE, OCR_DICTIONARY, OCR_FILE, Pipeline
from aerovision.recognition import normalized
from aerovision.simulator import draw_plate, draw_scene, place_plate
from scripts.type1a_benchmark import BUCKETS, Sample, Spec, _sample, count, samples, split_spec, summarize
from scripts.type1a_benchmark import NEGATIVES as COMPACT_NEGATIVES


SINGLE = {"tuning": Spec(341025, 120, 60, 0), "heldout": Spec(341026, 480, 240, 1),
          "dark": Spec(341027, 120, 60, 0, ("low_light",))}
NEGATIVES = {"empty": None, "sign": "PARKING", "misplaced": "AB123C77", "short_region": "A101BC7"}


def single_labels(split):
    spec = SINGLE[split]
    rng = np.random.default_rng(spec.seed)
    serials = rng.permutation(np.arange(spec.parity, 1000, 2))[:spec.positives]
    for i, serial in enumerate(serials):
        start, a, b = rng.choice(list(LETTERS), 3)
        region = f"{rng.integers(100):02d}" if (i // 6) % 2 else str(rng.integers(100, 1000))
        yield f"{start}{serial:03d}{a}{b}{region}"


def low_light(frame, rng):
    signal = frame * rng.uniform(.26, .48) + rng.normal(0, 4, (*frame.shape[:2], 1))
    return np.clip(signal, 0, 255).astype(np.uint8)


def dark_compact_samples():
    spec = SINGLE["dark"]
    rng = np.random.default_rng(spec.seed + 200)
    for text in single_labels("dark"):
        yield _sample(rng, "low_light", text)
    for i in range(spec.negatives):
        case = _sample(rng, COMPACT_NEGATIVES[i % len(COMPACT_NEGATIVES)], None)
        yield Sample(case.bucket, low_light(case.frame, rng))


def single_samples(split):
    spec = SINGLE[split]
    rng = np.random.default_rng(spec.seed + 100)
    cases = [(spec.buckets[i % len(spec.buckets)], text) for i, text in enumerate(single_labels(split))]
    cases.extend(list(NEGATIVES.items()) * (spec.negatives // len(NEGATIVES)))
    for bucket, text in cases:
        x, y = int(rng.integers(180, 300)), int(rng.integers(170, 214))
        frame = draw_scene(rng, x, y)
        if text is None:
            yield Sample(bucket, low_light(frame, rng) if split == "dark" else frame)
            continue
        font = int(rng.choice((cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
                               cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX)))
        plate = draw_plate(text, font, int(rng.integers(219, 251)))
        h, w = plate.shape[:2]
        dx = rng.uniform(43, 61) if bucket == "small" else rng.uniform(72, 108)
        dy = dx * h / w
        quad = np.float32(((-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy)))
        quad += np.float32((x, y))
        jitter = (10, 7) if bucket == "perspective" else (1, 1)
        quad += rng.uniform(-1, 1, (4, 2)) * jitter
        frame = place_plate(frame, plate, quad)
        if bucket == "low_light" or split == "dark":
            frame = low_light(frame, rng)
        elif bucket == "motion":
            frame = cv2.blur(frame, (5, 1))
        elif bucket == "glare":
            yy, xx = np.ogrid[:frame.shape[0], :frame.shape[1]]
            cx = x + dx * rng.uniform(-.75, .75)
            glare = np.exp(-(((xx - cx) / (.34 * dx)) ** 2 + ((yy - y) / dy) ** 2))
            frame = np.clip(frame + glare[..., None] * rng.uniform(62, 115), 0, 255).astype(np.uint8)
        left, top, width, height = cv2.boundingRect(quad)
        box = (left, top, left + width, top + height)
        source = np.float32(((0, 0), (w-1, 0), (w-1, h-1), (0, h-1)))
        oracle = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(quad, source), (w, h))
        yield Sample(bucket, frame, text if bucket in BUCKETS else None, box, oracle)


def evaluate(args):
    opts = ProcessingOptions(device="cpu", detector=args.detector, enhance={"enabled": args.enhance})
    engine = Pipeline(args.models, opts)
    one = args.layout == "1"
    reader = engine.recognizer.read if one else engine.recognizer.read_type1a
    detect = engine.geometry.detect if one else engine.geometry.detect_type1a
    if one:
        spec, fixtures = SINGLE[args.split], single_samples(args.split)
    elif args.split == "dark":
        spec, fixtures = SINGLE["dark"], dark_compact_samples()
    else:
        spec, fixtures = split_spec(args.split), samples(args.split)
    assets = [args.models / name for name in (OCR_FILE, OCR_DICTIONARY)]
    if opts.detector != "geometry":
        assets.append(args.models / DETECTOR_FILE)
    if args.compact:
        from research.ocr_training.adapter import CompactONNX
        compact = CompactONNX(args.compact, "cpu", opts.recognition_threshold)
        assets.append(args.compact)
    digest = hashlib.sha256()
    scores = defaultdict(Counter)
    errors = []
    exact_indices = []
    for index, case in enumerate(fixtures):
        digest.update(json.dumps((case.bucket, case.text, case.box)).encode("ascii"))
        digest.update(case.frame.tobytes())
        extra = Counter()
        oracle = None
        geom = False
        if case.oracle is not None:
            digest.update(case.oracle.tobytes())
            if args.compact:
                prediction = compact.read(case.oracle).accepted
                if case.text:
                    extra.update(compact_exact=int(prediction == case.text),
                                 compact_wrong=int(bool(prediction) and prediction != case.text))
                else:
                    extra.update(compact_negative_crops=1, compact_false_accept=int(bool(prediction)))
        if case.text:
            reading = reader(case.oracle, 1., opts.recognition_threshold)
            oracle = reading.text
            if reading.reason:
                extra["oracle_" + reading.reason] += 1
                raw = normalized(reading.raw)
                if len(raw) == len(case.text) and any({a, b} == {"O", "0"} for a, b in zip(raw, case.text)):
                    extra["oracle_reject_with_O0"] += 1
            threshold = opts.detection_threshold if one else max(.45, opts.detection_threshold)
            geom = any(intersection_over_union(item.box, case.box) >= .5 for item in detect(case.frame, threshold))
        observations = engine.process(case.frame, allow_type1a=True).observations
        row = count(case, observations, geom, oracle)
        if row["e2e_exact"]:
            exact_indices.append(index)
        if row["wrong_accept_positive_frames"] or row["false_accept_negative_frames"]:
            errors.append(dict(index=index, bucket=case.bucket, truth=case.text,
                               accepted=[obs.reading.text for obs in observations if obs.reading.text]))
        if case.text and row["detected"] and not row["accepted_positive_frames"]:
            best = max(observations, key=lambda obs: intersection_over_union(obs.detection.box, case.box))
            extra["frame_" + best.reading.reason] += 1
        row.update(extra)
        scores["all"].update(row)
        scores[case.bucket].update(row)
    return dict(layout=args.layout, split=args.split, seed=spec.seed, fixture_sha256=digest.hexdigest(),
                options=opts.model_dump(), opencv=cv2.__version__, numpy=np.__version__, onnxruntime=onnxruntime.__version__,
                models={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in assets},
                exact_indices=exact_indices, errors=errors, buckets={key: summarize(row) for key, row in scores.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(SINGLE), default="tuning")
    parser.add_argument("--layout", choices=("1", "1A"), default="1")
    parser.add_argument("--detector", choices=("geometry", "yolox", "hybrid"), default="yolox")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--compact", type=Path, help="Optional frozen CompactOCR for single-line crops only")
    parser.add_argument("--enhance", action="store_true")
    args = parser.parse_args()
    if args.compact and args.layout != "1":
        parser.error("CompactOCR is trained on single-line plates only")
    cv2.setNumThreads(2)
    print(json.dumps(evaluate(args), indent=2))


if __name__ == "__main__":
    main()
