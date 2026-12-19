"""Generate OCR inputs from training scenes and validation oracle crops only."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import cv2
import numpy as np

from .data import ROOT, records, scene


from aerovision.compact import tensor


def render(job):
    row, compact, train = job
    case = scene(row,compact)
    image = case.oracle
    if train:
        rng = np.random.default_rng(row[0]+300000)
        h, w = image.shape[:2]
        src = np.float32([[0,0],[w,0],[w,h],[0,h]])
        dst = src + (rng.uniform(-1,1,(4,2))*[.018*w,.045*h]).astype(np.float32)
        image = cv2.warpPerspective(image,cv2.getPerspectiveTransform(src,dst),(w,h),
                                    borderMode=cv2.BORDER_REPLICATE)
    return tensor(image,compact), case.text, sha256(case.frame.tobytes()).hexdigest()


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    seen = set()
    with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        for split in ("validation","train"):
            for compact in (False, True):
                rows = records(split,compact)
                jobs = [(r,compact,split=="train") for r in rows if r[1] in
                        ("clear","perspective","motion","glare","small","low_light")]
                images, texts, hashes = zip(*pool.map(render, jobs, chunksize=48))
                if len(set(hashes)) != len(jobs) or seen.intersection(hashes):
                    raise ValueError("Duplicate frame")
                seen.update(hashes)
                path = ROOT/(split+("-1A" if compact else "-1")+".npz")
                np.savez(path,images=np.stack(images),texts=texts,hashes=hashes)
                print(path,len(texts),flush=True)


if __name__ == "__main__":
    main()
