"""Train-only distractors. Explicitly label out-of-alphabet glyphs instead of inventing digits."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import cv2
import numpy as np
from aerovision.domain import PLATE_PATTERN
from .augment import cuts
from .data import ROOT, plan


def jobs():
    folds = list(plan())
    used = {text for _, _, rows in folds for _, _, text in rows}
    rng = np.random.default_rng(692041)
    for split,compact,rows in folds:
        if split != "train":
            continue
        examples = []
        for seed,bucket,text in rows:
            mode = int(rng.integers(5))
            if mode == 0:
                value = text[:7]
            elif mode == 1:
                value = text[1:4]+text[0]+text[4:]
            else:
                pos = int(rng.integers(len(text)))
                symbol = rng.choice(list("DFGILNQRSUVWZ" if mode == 2 else "ABEKMHOPCTYX0123456789"))
                value = text[:pos]+symbol+text[pos+1:]
            if not PLATE_PATTERN.fullmatch(value) and value not in used:
                used.add(value)
                examples.append(([seed+800000,bucket,value],compact))
        yield compact,examples


def main():
    with ProcessPoolExecutor(6,initializer=cv2.setNumThreads,initargs=(1,)) as pool:
        for compact, examples in jobs():
            a,b,texts = zip(*pool.map(cuts,examples,chunksize=48))
            layout = "1A" if compact else "1"
            print(layout,len(texts),sha256(" ".join(texts).encode()).hexdigest(),flush=True)
            np.savez(ROOT/f"invalid-{layout}.npz",images=np.stack(a+b),texts=texts+texts)


if __name__=="__main__":
    main()
