"""Generate train-only geometric crops and noisy bounding boxes without reusing validation frames."""
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np

from aerovision.detection import GeometryDetector
from aerovision.domain import intersection_over_union as iou
from aerovision.enhance import rectify
from .data import ROOT, records, scene
from .prepare import tensor


def cuts(job):
    row, compact = job
    case = scene(row, compact)
    return extract(case, compact, row[0]+500000)


def extract(case, compact, seed):
    rng = np.random.default_rng(seed)
    detector = GeometryDetector()
    boxes = (detector.detect_type1a if compact else detector.detect)(case.frame,.45)
    hit = max(boxes,key=lambda b:iou(case.box,b.box),default=None)
    aligned = None
    if hit and iou(case.box,hit.box) >= .65:
        aligned = rectify(case.frame,hit.corners,compact=compact)
    x,y,r,b = case.box
    w,h = r-x,b-y
    dx = max(1,round(w*.022))
    dy = max(2,round(h*.07))
    box = case.frame[max(0,y+rng.integers(-dy,dy+1)):b+rng.integers(-dy,dy+1),
                     max(0,x+rng.integers(-dx,dx+1)):r+rng.integers(-dx,dx+1)]
    if aligned is None:
        aligned = case.frame[y:b,x:r]
    return tensor(aligned,compact), tensor(box,compact), case.text


def main():
    with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        for compact, label in ((False,"1"),(True,"1A")):
            jobs = [(r,compact) for r in records("train",compact)]
            a,b,texts = zip(*pool.map(cuts,jobs,chunksize=48))
            np.savez(ROOT/f"aug-{label}.npz",images=np.stack(a+b),texts=texts+texts)
            print(label,len(a+b),flush=True)


if __name__=="__main__":
    main()
