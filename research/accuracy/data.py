"""Fixed single-image splits. Generate evaluation pixels only for the requested split."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from aerovision.domain import LETTERS
from aerovision.simulator import draw_plate, draw_scene
from scripts.alpha3_ocr import single_labels
from scripts.make_reliability_fixture import REFERENCES
from scripts.type1a_benchmark import BUCKETS, Sample, _background, _card, labels

# Per layout. Each case has a different full string and a private scene seed.
SPLITS = {"train": (691031, 9000, 0), "validation": (691032, 240, 120), "test": (691033, 600, 300)}
FONTS = ("DejaVu Sans", "Liberation Sans")
ROOT = Path("dist/accuracy")
LOCK = Path(__file__).with_name("splits.json")


def historical():
    used = set(REFERENCES)
    for split in ("tuning", "heldout"):
        used.update(labels(split))
        used.update(single_labels(split))
    used.update(single_labels("dark"))
    for path in sorted(Path("data").glob("ocr-*/*/manifest.json")):
        used.update(x["text"] for x in json.loads(path.read_bytes())["samples"] if x.get("text"))
    return used


def plan(splits=SPLITS, excluded=()):
    used = historical().union(excluded)
    for split, (seed, size, negatives) in splits.items():
        rng = np.random.default_rng(seed)
        for compact in (False, True):
            rows = []
            for i in range(size + negatives):
                while True:
                    a, b, c = rng.choice(list(LETTERS), 3)
                    region = (f"{rng.integers(1,100):02d}" if (i // 6) % 2
                              else str(rng.integers(100, 1000)))
                    text = f"{a}{rng.integers(1,1000):03d}{b}{c}{region}"
                    if text not in used:
                        used.add(text)
                        break
                bucket = BUCKETS[i % 6] if i < size else ("empty", "letters", "order", "short")[i % 4]
                if bucket == "empty":
                    text = None
                elif i >= size:
                    text = {"letters": text[:2] + "F" + text[3:], "order": text[1:4] + a + text[4:],
                            "short": text[:7]}[bucket]
                    # Repeated malformed signs must not cross splits either.
                    if text in used:
                        raise ValueError("Repeated distractor")
                    used.add(text)
                rows.append([seed * 100000 + compact * 20000 + i, bucket, text])
            yield split, compact, rows


@lru_cache
def font_path(family):
    return Path(subprocess.check_output(["fc-match", "--format", "%{file}", family + ":style=Bold"], text=True))


def manifest():
    return {"fonts": {f: sha256(font_path(f).read_bytes()).hexdigest() for f in FONTS},
            "splits": {s + ("-1A" if c else "-1"): sha256(json.dumps(rows).encode()).hexdigest()
                       for s, c, rows in plan()}}


def records(split, compact):
    if manifest() != json.loads(LOCK.read_bytes()):
        raise RuntimeError("Split or font differs from the frozen protocol")
    return next(rows for s, c, rows in plan() if s == split and c == compact)


@lru_cache
def font(family):
    return ImageFont.truetype(str(font_path(family)), 80)


def typeset(card, text, compact, family, rng):
    # Rasterize open fonts locally. Do not copy any old samples.
    boxes = [(40, 35, 290, 90), (35, 120, 295, 175)] if compact else [(12, 12, 301, 76), (318, 9, 408, 55)]
    pos = 4 if compact else 6
    for (x, y, r, b), field in zip(boxes, (text[:pos], text[pos:])):
        face = font(family)
        l, t, right, bottom = face.getbbox(field)
        tile = Image.new("L", (right-l, bottom-t), int(card[10, 10, 0]))
        ImageDraw.Draw(tile).text((-l, -t), field, font=face, fill=25)
        inset = int(rng.integers(1, 6))
        card[y:b, x+inset:r-inset] = cv2.resize(np.array(tile), (r-x-2*inset, b-y), interpolation=cv2.INTER_AREA)[..., None]


def scene(row, compact):
    seed, bucket, text = row
    rng = np.random.default_rng(seed)
    x, y = int(rng.integers(165, 310)), int(rng.integers(151, 196))
    frame = draw_scene(rng, x, y)
    if rng.random() < .5:
        frame = cv2.resize(_background(rng), (480, 320))
    if not text:
        return Sample(bucket, frame)
    style = int(rng.integers(6))
    value = text if style < 4 else ""
    if compact:
        card = _card((value[:4], value[4:]), rng)
        width = rng.uniform(64, 120) if bucket == "small" else rng.uniform(155, 270)
    else:
        card = draw_plate(value or "A123BC77", style % 4, int(rng.integers(216, 251)))
        if not value:
            card[7:81, 8:305] = card[10, 10]
            card[6:60, 315:410] = card[10, 10]
        width = rng.uniform(86, 122) if bucket == "small" else rng.uniform(144, 216)
    if not value:
        typeset(card, text, compact, FONTS[style-4], rng)
    h, w = card.shape[:2]
    height = width * h / w
    quad = np.float32([[-1,-1],[1,-1],[1,1],[-1,1]]) * np.float32([width/2,height/2])
    strong = bucket == "perspective"
    tilt = rng.uniform(-1,1) * (.15 if strong else .025)
    quad = quad @ np.float32([[np.cos(tilt),np.sin(tilt)],[-np.sin(tilt),np.cos(tilt)]])
    quad += np.float32([x,y]) + rng.uniform(-1, 1, (4,2)) * [width*(.075 if strong else .012), height*(.15 if strong else .025)]
    src = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    cv2.warpPerspective(card, cv2.getPerspectiveTransform(src, quad), (480,320), dst=frame,
                        borderMode=cv2.BORDER_TRANSPARENT)
    if bucket == "motion":
        frame = cv2.blur(frame, (9 if compact else 5, 1))
    elif bucket == "low_light":
        noise = rng.normal(0, 4, (320,480,1)).astype(np.float32)
        frame = np.clip(frame.astype(np.float32)*rng.uniform(.26,.48)+noise, 0, 255).astype(np.uint8)
    elif bucket == "glare":
        yy, xx = np.ogrid[:320,:480]
        glare = np.exp(-(((xx-x-width*rng.uniform(-.35,.35))/(width*.18))**2+((yy-y)/(.55*height))**2))
        frame = np.clip(frame+glare[...,None]*rng.uniform(62,115), 0, 255).astype(np.uint8)
    if bucket not in BUCKETS:
        return Sample(bucket, frame)
    x1, y1, bw, bh = cv2.boundingRect(quad)
    oracle = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(quad,src), (w,h))
    return Sample(bucket, frame, text, (x1,y1,x1+bw,y1+bh), oracle)


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2))
