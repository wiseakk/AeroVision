"""AeroVision baseline on deterministic school mock plates, no live inputs."""
import argparse
import hashlib
import json
import platform
import subprocess
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import onnxruntime
import psutil

from aerovision.config import ProcessingOptions, Settings, SimulationOptions
from aerovision.domain import intersection_over_union
from aerovision.pipeline import Pipeline
from aerovision.simulator import sequence

args = argparse.ArgumentParser(description=__doc__)
args.add_argument("--type1a", action="store_true")
flags = {"allow_type1a": True} if args.parse_args().type1a else {}
cv2.setNumThreads(2)
settings = Settings.load()
engine = Pipeline(settings.model_dir, ProcessingOptions(device="cpu", detector="yolox", enhance={"enabled": False}))
assert engine.device == "cpu"
fixture = []
digest = hashlib.sha256()
for level in (0, .35):
    opts = SimulationOptions(seed=72319, frames=3, level=level, blackout=0, drop=0)
    for clip in range(12):
        # Exclude non-visible cases in the synthetic positive bucket. Include
        # empty scenes in a separate bucket under the same seed/domain.
        for negative in (False, True):
            for case in sequence(opts, clip=clip, negative=negative):
                assert case.frame is not None
                digest.update(case.frame.tobytes())
                digest.update((case.text or "").encode())
                fixture.append((str(level), case))
for _, case in fixture[:3]:
    engine.process(case.frame, **flags)
reader = psutil.Process()
memory_start = reader.memory_info().rss
observed_rss = memory_start
rows = {}
for level, case in fixture:
    row = rows.setdefault(level, dict(positive=0, negative=0, exact=0, matched_iou_ge_half=0,
                                     wrong_or_nonmatching_positive_accepts=0, false_positive=0, latency=[]))
    started = perf_counter()
    out = engine.process(case.frame, **flags)
    row["latency"].append(1000 * (perf_counter() - started))
    observed_rss = max(observed_rss, reader.memory_info().rss)
    accepted = [item for item in out.observations if item.reading.text]
    if case.text:
        row["positive"] += 1
        matched = [item for item in out.observations if intersection_over_union(item.detection.box, case.box) >= .5]
        row["matched_iou_ge_half"] += bool(matched)
        row["exact"] += any(item.reading.text == case.text for item in matched)
        row["wrong_or_nonmatching_positive_accepts"] += any(item.reading.text != case.text or not any(item is candidate for candidate in matched) for item in accepted)
    else:
        row["negative"] += 1
        row["false_positive"] += bool(accepted)
for row in rows.values():
    times = row.pop("latency")
    row["median_ms"] = round(median(times), 3)
    row["p95_ms"] = round(float(np.percentile(times, 95)), 3)
print(json.dumps(dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      platform=platform.platform(), opencv=cv2.__version__, onnxruntime=onnxruntime.__version__,
                      type1a_enabled=bool(flags), frames=len(fixture), fixture_sha256=digest.hexdigest(), by_level=rows,
                      rss_start_mib=round(memory_start/2**20, 2), rss_observed_peak_mib=round(observed_rss/2**20, 2)),
                 indent=2))
