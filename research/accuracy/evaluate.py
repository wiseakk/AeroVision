"""Full-frame scoring. No labels or expected layout reach Pipeline.process."""
from collections import Counter, defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from aerovision.benchmark import edit_distance
from aerovision.config import ProcessingOptions
from aerovision.domain import intersection_over_union as iou
from aerovision.pipeline import Pipeline
from aerovision.recognition import normalized, type1a_fields
from .data import ROOT, scene
from .rc import fold as records


def score(case, observations, oracle, compact):
    obs = [o for o in observations if o.detection.confirmed]
    texts = [o for o in obs if o.reading.text]
    c = Counter(frames=1, candidates=len(obs))
    if not case.text:
        c.update(negative=1, false_positive=int(bool(texts)), negative_candidates=len(obs))
        return c
    truth = case.text
    hits = [o for o in obs if iou(case.box, o.detection.box) >= .5]
    correct = [o for o in hits if o.reading.text == truth]
    best = max(hits, key=lambda o: iou(case.box, o.detection.box), default=None)
    raw = normalized(best.reading.raw) if best else ""
    c.update(n=1, detected=int(bool(hits)), accepted=int(bool(texts)), refused=int(not texts),
             exact=int(bool(correct)), wrong=int(len(texts) > len(correct)),
             ocr_exact=int(oracle.text == truth), chars=len(truth),
             raw_edits=edit_distance(raw, truth), oracle_edits=edit_distance(normalized(oracle.raw), truth))
    if correct:
        return c
    if not hits:
        c["box" if any(iou(case.box, o.detection.box) > 0 for o in obs) else "miss"] += 1
        return c
    if texts:
        c["wrong_read"] += 1
    else:
        c["reject_" + (best.reading.reason or "unknown")] += 1
    if raw == truth:
        c["rejected_exact_raw"] += 1
    if len(raw) == len(truth):
        diffs = [(x,y) for x,y in zip(raw,truth) if x != y]
        if diffs:
            c["substitution"] += 1
            if all({x,y} == {"O","0"} for x,y in diffs):
                c["only_O0"] += 1
    else:
        c["length"] += 1
    if oracle.text == truth:
        c["oracle_recovers"] += 1
    if best.analysis:
        a = best.analysis
        crop = a.original if a.rectified is None else a.rectified
        if compact and type1a_fields(crop) is None:
            c["no_rows"] += 1
        if a.rectified is not None and a.original_reading.text == truth:
            c["lost_after_rectification"] += 1
    return c


def evaluate(engine, args, compact, seen):
    reader = engine.recognizer.read_type1a if compact else engine.recognizer.read
    totals = defaultdict(Counter)
    timing = []
    digest = sha256()
    rows = records(args.split, compact)
    if args.archived:
        from scripts.alpha3_ocr import single_samples
        from scripts.type1a_benchmark import samples
        cases = samples("heldout") if compact else single_samples("heldout")
    else:
        cases = (scene(row,compact) for row in rows)
    for i, case in enumerate(cases):
        pixels = case.frame.tobytes()
        if seen is not None:
            fingerprint = sha256(pixels).hexdigest()
            if fingerprint in seen:
                raise ValueError("Repeated frame in test or overlap with development data")
            seen.add(fingerprint)
        digest.update(pixels)
        result = engine.process(case.frame, allow_type1a=True, diagnostics=args.diagnostics)
        if engine.device != args.device:
            raise RuntimeError(engine.notes)
        if case.text and i >= 3:
            timing.append(result.latency_ms)
        oracle = reader(case.oracle, 1., engine.options.recognition_threshold) if case.text else None
        if case.text and getattr(engine, "verifier", None) is not None:
            from aerovision.compact import resolve
            oracle = resolve(engine.verifier, case.oracle, case.oracle, oracle, oracle, oracle,
                             engine.options.recognition_threshold)
        stats = score(case, result.observations, oracle, compact)
        for group in ("all", case.bucket):
            totals[group].update(stats)
    return dict(counts=dict(totals), frames_sha256=digest.hexdigest(),
                latency_ms_p50_p95=np.percentile(timing,[50,95]).round(2).tolist(),
                fps=round(1000/np.mean(timing),2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--split", choices=["validation","test","development","blind"], default="validation")
    parser.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--archived", action="store_true")
    parser.add_argument("--threshold", type=float, default=.30)
    parser.add_argument("--motion", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    ROOT.mkdir(exist_ok=True,parents=True)
    engine = Pipeline(Path("models"), ProcessingOptions(device=args.device, detection_threshold=args.threshold))
    if args.motion:
        if args.split != "development":
            parser.error("Experimental checkpoint allowed on development only")
        from aerovision.runtime import Inference
        engine.verifier = Inference(ROOT/"compact-gru-motion.onnx",args.device)
        engine.inferences[-1] = engine.verifier
    results = dict(options=vars(args))
    seen = None
    if args.split in ("test","blind"):
        if args.archived or args.diagnostics:
            parser.error("Use the frozen full-frame pipeline for test")
        seen = set()
        for label in ("1","1A"):
            with np.load(ROOT/f"train-{label}.npz") as train:
                seen.update(train["hashes"])
            for row in records("validation",label=="1A") + (records("development", label=="1A") if args.split=="blind" else []):
                seen.add(sha256(scene(row,label=="1A").frame.tobytes()).hexdigest())
    for compact, label in ((False,"1"), (True,"1A")):
        results[label] = evaluate(engine,args,compact,seen)
        print(label, results[label]["counts"]["all"], flush=True)
        (ROOT/(args.name+".json")).write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
