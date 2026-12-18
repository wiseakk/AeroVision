"""Validation-only ablation of geometric corroboration for weak neural hits."""
from collections import Counter
import json
from pathlib import Path
import cv2

from aerovision.config import ProcessingOptions
from aerovision.domain import intersection_over_union as iou
from aerovision.pipeline import Pipeline
from .data import records, scene


def measure():
    engine = Pipeline(Path("models"), ProcessingOptions(device="cuda"))
    result = {}
    for compact in (False, True):
        group = {}
        for row in records("validation",compact):
            case = scene(row,compact)
            boxes = engine.detector.neural.detect(case.frame,.005)
            strong = [b for b in boxes if b.score >= .30]
            geometry = engine.geometry.detect_type1a(case.frame, .45)
            for threshold in (.30,.10,.05,.02,.005):
                for corroborate in (False,True):
                    chosen = strong.copy()
                    for b in boxes:
                        if not threshold <= b.score < .30:
                            continue
                        if not corroborate or any(iou(b.box,g.box) >= .65 for g in geometry):
                            chosen.append(b)
                    c = group.setdefault(f"{threshold}:{corroborate}",Counter())
                    if case.text:
                        hit = any(iou(b.box,case.box) >= .5 for b in chosen)
                        c["detected"] += hit
                        c["motion"] += hit and case.bucket == "motion"
                        c["spurious"] += len(chosen)-hit
                    else:
                        c["negative_candidates"] += len(chosen)
        result["1A" if compact else "1"] = group
    if engine.device != "cuda":
        raise RuntimeError(engine.notes)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(2)
    measure()
