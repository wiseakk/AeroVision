"""Run: python -m research.ocr_validation.layout_evaluate --models models"""

import argparse
import json
from pathlib import Path
from statistics import median

from aerovision.config import ProcessingOptions
from aerovision.domain import intersection_over_union
from aerovision.pipeline import Pipeline
from research.ocr_validation.layout_fixtures import fixtures


def evaluate(models: Path, split: str, detector: str, *, type1a: bool = False) -> dict:
    settings = ProcessingOptions(device="cpu", detector=detector, enhance={"enabled": False})
    pipeline = Pipeline(models, settings)
    stats = {}
    timings = {}
    def process(frame):
        return pipeline.process(frame, allow_type1a=True) if type1a else pipeline.process(frame)

    # Warm load/inference once before collecting wall time.
    process(next(fixtures(split)).scene)
    for item in fixtures(split):
        row = stats.setdefault(item.layout, dict(positive=0, negative=0, localized=0,
            scene_exact=0, scene_wrong_accept=0, negative_accept=0,
            reference_crop_exact=0, reference_crop_wrong_accept=0))
        result = process(item.scene)
        timings.setdefault(item.layout, []).append(result.latency_ms)
        readings = [obs.reading.text for obs in result.observations if obs.reading.text]
        if item.text is None:
            row["negative"] += 1
            row["negative_accept"] += int(bool(readings))
            continue
        row["positive"] += 1
        relevant = [obs for obs in result.observations
                    if intersection_over_union(obs.detection.box, item.box) >= .5]
        row["localized"] += int(bool(relevant))
        row["scene_exact"] += int(any(obs.reading.text == item.text for obs in relevant))
        row["scene_wrong_accept"] += int(any(text != item.text for text in readings))
        crop, _, _ = (pipeline.compare_crops(item.crop, item.crop, allow_type1a=True) if type1a
                      else pipeline.compare_crops(item.crop, item.crop))
        row["reference_crop_exact"] += int(crop.text == item.text)
        row["reference_crop_wrong_accept"] += int(crop.text is not None and crop.text != item.text)
    for layout, times in timings.items():
        stats[layout]["median_scene_ms"] = round(median(times), 2)
    return {"scope": "generated school fixtures; not physical accuracy",
            "device": pipeline.device, "detector": detector, "split": split, "type1a_enabled": type1a, "layouts": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=Path("models"), type=Path)
    parser.add_argument("--split", choices=("development", "evaluation"), default="evaluation")
    parser.add_argument("--detector", choices=("geometry", "yolox", "hybrid"), default="yolox")
    parser.add_argument("--type1a", action="store_true", help="Enable the experimental Type 1A path (0.9 Alpha).")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.models, args.split, args.detector, type1a=args.type1a), indent=2))


if __name__ == "__main__":
    main()
