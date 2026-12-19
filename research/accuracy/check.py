"""Validation diagnostic. Compare independent CompactOCR with PP-OCRv5, without exposing truth to either."""
from pathlib import Path
import cv2
import numpy as np
import json
import sys

from aerovision.config import ProcessingOptions
from aerovision.domain import intersection_over_union as iou
from aerovision.pipeline import Pipeline
from aerovision.recognition import normalized, type1a_fields, decode_ctc
from aerovision.runtime import Inference
from research.ocr_training.encoding import ALPHABET
from .data import ROOT, records, scene
from .prepare import tensor

VARIANT = "-invalid" if "--invalid" in sys.argv else "-aug" if "--aug" in sys.argv else ""


def read(net, crop):
    compact = type1a_fields(crop) is not None
    if not compact and crop.shape[1]/crop.shape[0]<2:
        return ["",0,0]
    x = tensor(crop,compact)[None].astype(np.float32)/127.5-1
    logits = net.run(x)[0]
    probs = np.exp(logits-logits.max(axis=-1,keepdims=True))
    tokens = decode_ctc(probs/probs.sum(axis=-1,keepdims=True),(*ALPHABET,"?"))
    scores = [t.score for t in tokens] or [0.]
    return ["".join(t.symbol for t in tokens),round(min(scores),5),round(sum(scores)/len(scores),5)]


def main():
    cv2.setNumThreads(2)
    engine = Pipeline(Path("models"), ProcessingOptions(device="cuda"))
    engine.verifier = None  # Compare raw PP-OCRv5 against each research checkpoint.
    net = Inference(ROOT/f"compact-gru{VARIANT}.onnx","cpu")
    with (ROOT/f"validation{VARIANT}.jsonl").open("w") as out:
        for compact in (False,True):
            crops, texts = [], []
            for row in records("validation",compact):
                case = scene(row,compact)
                obs = engine.process(case.frame,allow_type1a=True,diagnostics=True).observations
                items = []
                for item in obs:
                    if not item.detection.confirmed:
                        continue
                    a = item.analysis
                    aligned = a.rectified if a.rectified is not None else a.original
                    if case.text and iou(item.detection.box,case.box)>=.50:
                        crops.append(tensor(aligned,type1a_fields(aligned) is not None))
                        texts.append(case.text)
                    r = item.reading
                    items.append(dict(hit=bool(case.text) and iou(item.detection.box,case.box)>=.50,
                                      raw=normalized(r.raw),text=r.text,reason=r.reason,
                                      aligned=read(net,aligned),original=read(net,a.original),
                                      before=normalized((a.rectified_reading or a.original_reading).raw),
                                      after=normalized(a.processed_reading.raw)))
                print(json.dumps([compact,case.bucket,case.text,items]),file=out)


            layout = "1A" if compact else "1"
            np.savez(ROOT/f"actual-{layout}.npz",images=np.stack(crops),texts=texts)


if __name__=="__main__":
    main()
