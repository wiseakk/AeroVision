"""Directional integration on training scenes with and without projective jitter."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import cv2
import numpy as np

from .augment import extract
from .data import ROOT, records, scene


def distort(job):
    row, compact = job
    seed, _, text = row
    rng = np.random.default_rng(seed+991001)
    bucket = rng.choice(["clear", "perspective", "perspective", "small", "low_light"])
    case = scene((seed, bucket, text), compact)
    length = int(rng.integers(3, 12 if compact else 8))
    # Average subpixel shifts along a short line, including nearly horizontal motion.
    dy = rng.uniform(-.24,.24)
    kernel = np.zeros((15,15),np.float32)
    for shift in np.linspace(-(length-1)/2,(length-1)/2,41):
        x,y = 7+shift,7+shift*dy
        i,j = int(y),int(x)
        kernel[i:i+2,j:j+2] += np.outer([1-y+i,y-i],[1-x+j,x-j])
    frame = cv2.filter2D(case.frame,-1,kernel/kernel.sum())
    return extract(replace(case,frame=frame),compact,seed+991002)


if __name__ == "__main__":
    with ProcessPoolExecutor(6,initializer=cv2.setNumThreads,initargs=(1,)) as pool:
        for compact,label in ((False,"1"),(True,"1A")):
            jobs = [(r,compact) for r in records("train",compact)]
            a,b,texts = zip(*pool.map(distort,jobs,chunksize=48))
            np.savez(ROOT/f"motion-{label}.npz",images=np.stack(a+b),texts=texts+texts)
            print(label,len(a+b),flush=True)
