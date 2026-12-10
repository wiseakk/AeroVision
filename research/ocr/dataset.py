"""Детерминированные лабораторные карточки для исследования OCR."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from aerovision.domain import LETTERS, PLATE_PATTERN
from scripts.make_reliability_fixture import REFERENCES, plate, rasterize


FONTS = ("DejaVu Sans", "DejaVu Sans Mono", "Liberation Sans", "Noto Sans")
SIZES = {"small": (96, 123), "medium": (148, 185), "large": (230, 288)}
CONDITIONS = ("clean", "perspective_light", "blur", "interference")
NEGATIVES = {
    "blank": "", "mesh": "", "trim": "", "glare": "",
    "word": "SERVICE", "near_format": "A72Z TX 99",
}
SPLITS = {"dev": (31703, 2, 8), "final": (83071, 5, 16)}
LOCK = Path(__file__).with_name("dataset-lock.json")


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fonts_fingerprint() -> dict:
    result = {}
    for family in FONTS:
        found = subprocess.check_output(
            ["fc-match", "--format", "%{family}\n%{file}", f"{family}:style=Bold"], text=True
        )
        families, path = found.splitlines()
        if family not in families.split(","):
            raise ValueError(f"Не найден шрифт {family}. Fontconfig предлагает {families}.")
        file = Path(path)
        result[family] = {"filename": file.name, "sha256": sha256(file.read_bytes()).hexdigest()}
    return result


def combination(rng: np.random.Generator, region_digits: int, seen: set[str]) -> str:
    while True:
        first, second, third = rng.choice(list(LETTERS), 3)
        number = rng.integers(1, 1000)
        region = rng.integers(0 if region_digits == 2 else 100, 10**region_digits)
        text = f"{first}{number:03d}{second}{third}{region:0{region_digits}d}"
        if text not in seen:
            seen.add(text)
            return text


def negative_plate(kind: str, font: str) -> np.ndarray:
    backdrop = '<rect x="1" y="1" width="438" height="92" rx="8" fill="#efefe9" stroke="#18181a" stroke-width="4"/>'
    if kind == "mesh":
        detail = "".join(f'<path d="M {x} 12 V 81" stroke="#20252c" stroke-width="7"/>'
                         for x in range(12, 439, 19))
    elif kind == "trim":
        detail = '<path d="M8 62 L432 42" stroke="#535863" stroke-width="12"/>'
    elif kind == "glare":
        detail = ('<path d="M150 0 H201 L352 94 H293 Z" fill="white"/>'
                  '<circle cx="55" cy="50" r="13" fill="#bcb9b0"/>')
    else:
        text = NEGATIVES[kind]
        detail = (f'<text x="220" y="70" font-family="{font}" font-size="55" font-weight="bold"'
                  f' text-anchor="middle" fill="#1a1c20">{text}</text>')
    return rasterize(backdrop + detail)


def exposure(rng: np.random.Generator, condition: str) -> tuple[float, float, float]:
    if condition == "perspective_light":
        return float(rng.uniform(.49, .85)), float(rng.uniform(.74, 1.53)), float(rng.uniform(-.38, .36))
    return float(rng.uniform(.88, 1.07)), float(rng.uniform(.93, 1.11)), 0.0


def capture(sign: np.ndarray, rng: np.random.Generator, size: str, condition: str) -> tuple[np.ndarray, dict]:
    width = int(rng.integers(*SIZES[size]))
    height = width * sign.shape[0] / sign.shape[1]
    angle = float(rng.uniform(-11, 11) if condition == "perspective_light" else rng.uniform(-1.7, 1.7))
    skew = float(rng.uniform(-.18, .18) if condition == "perspective_light" else rng.uniform(-.015, .015))
    points = np.float32([[skew*width, abs(skew)*height/2], [width, 0],
                         [width-skew*width*.45, height], [0, height*(1+skew)]])
    rotation = cv2.getRotationMatrix2D((width/2, height/2), angle, 1.0)
    corners = cv2.transform(points[None], rotation)[0]
    margin = max(3, round(height*.12))
    corners += margin - corners.min(axis=0)
    out_width, out_height = np.ceil(corners.max(axis=0)+margin).astype(int)
    source = np.float32([[0, 0], [sign.shape[1]-1, 0], [sign.shape[1]-1, sign.shape[0]-1], [0, sign.shape[0]-1]])
    transform = cv2.getPerspectiveTransform(source, corners)
    background = tuple(int(value) for value in rng.integers(53, 117, size=3))
    warped = cv2.warpPerspective(sign, transform, (int(out_width), int(out_height)), borderValue=background)
    gain, gamma, gradient = exposure(rng, condition)
    illumination = gain + np.linspace(-gradient/2, gradient/2, out_width)
    image = np.float32((warped / 255.0)**gamma * 255 * illumination[None, :, None])

    blur_sigma, motion_length, noise_sigma, strips = 0.0, 1, 0.0, []
    if condition == "blur":
        blur_sigma = float(rng.uniform(.65, 1.65))
        motion_length = int(rng.choice([1, 3, 5, 7]))
        image = cv2.GaussianBlur(image, (0, 0), blur_sigma)
        image = cv2.filter2D(image, -1, np.full((1, motion_length), 1/motion_length, np.float32))
    if condition == "interference":
        noise_sigma = float(rng.uniform(5, 17))
        image += rng.normal(0, noise_sigma, (*image.shape[:2], 1)).astype(np.float32)
        for _ in range(int(rng.integers(2, 6))):
            start = int(rng.integers(0, out_height))
            count, offset = int(rng.integers(1, 4)), int(rng.integers(-5, 6))
            strength = int(rng.integers(23, 55)) * int(rng.choice([-1, 1]))
            band = image[start:start+count]
            image[start:start+count] = np.roll(band, offset, axis=1) + strength
            strips.append([start, count, offset, strength])

    capture_info = {
        "card_width": width, "roi_size": [int(out_width), int(out_height)], "angle": angle,
        "quad": corners.round(3).tolist(), "gain": gain, "gamma": gamma, "gradient": gradient,
        "blur_sigma": blur_sigma, "motion_length": motion_length, "noise_sigma": noise_sigma, "stripes": strips,
    }
    return np.uint8(np.clip(image, 0, 255)), capture_info


def save_sample(directory: Path, sample_id: str, image: np.ndarray, metadata: dict) -> dict:
    success, data = cv2.imencode(".png", image)
    if not success:
        raise OSError(f"Не удалось сохранить {sample_id}.")
    image_path = Path("images") / (sample_id + ".png")
    contents = data.tobytes()
    (directory / image_path).write_bytes(contents)
    return {"id": sample_id, "image": image_path.as_posix(), "sha256": sha256(contents).hexdigest()} | metadata


def generate_split(directory: Path, split: str, seen: set[str], renderer: dict) -> dict:
    seed, replicas, negatives_per_kind = SPLITS[split]
    rng = np.random.default_rng(seed)
    (directory / "images").mkdir(parents=True, exist_ok=True)
    records = []
    for group, (font, size, condition) in enumerate(product(FONTS, SIZES, CONDITIONS)):
        for replica in range(replicas):
            text = combination(rng, 2 + (group + replica) % 2, seen)
            separator = float(rng.uniform(.70, .79))
            sign = rasterize(plate(text, separator, font))
            image, configuration = capture(sign, rng, size, condition)
            metadata = {"text": text, "negative_kind": None, "font": font, "size": size,
                        "condition": condition, "separator": separator, **configuration}
            records.append(save_sample(directory, f"{split}-p{len(records)+1:03d}", image, metadata))

    for kind in NEGATIVES:
        for index in range(negatives_per_kind):
            font = FONTS[index % len(FONTS)]
            size = tuple(SIZES)[int(rng.integers(0, len(SIZES)))]
            condition_index = (index // len(FONTS) + index % len(FONTS)) % len(CONDITIONS)
            condition = CONDITIONS[condition_index]
            sign = negative_plate(kind, font)
            image, configuration = capture(sign, rng, size, condition)
            metadata = {"text": None, "negative_kind": kind, "font": font, "size": size,
                        "condition": condition, **configuration}
            records.append(save_sample(directory, f"{split}-n{len(records)+1:03d}", image, metadata))
    rng.shuffle(records)
    return {"schema": 1, "split": split, "seed": seed, "renderer": renderer, "samples": records}


def validate_split(manifest: dict, expected_split: str) -> set[str]:
    seed, replicas, negatives_per_kind = SPLITS[expected_split]
    if manifest["split"] != expected_split or manifest["seed"] != seed or manifest["schema"] != 1:
        raise ValueError(f"Неподдерживаемый манифест {expected_split}.")
    samples = manifest["samples"]
    texts = [sample["text"] for sample in samples if sample["text"] is not None]
    ids = {sample["id"] for sample in samples}
    expected = len(FONTS)*len(SIZES)*len(CONDITIONS)*replicas
    if (len(texts) != expected or len(set(texts)) != expected or len(ids) != len(samples)
            or any(not PLATE_PATTERN.fullmatch(text) for text in texts)
            or len(samples) != expected + len(NEGATIVES)*negatives_per_kind):
        raise ValueError(f"Неверное число уникальных карточек или отрицательных примеров в {expected_split}.")
    return set(texts)


def generate(output: Path) -> dict:
    cv2.setNumThreads(1)
    renderer = {
        "librsvg": subprocess.check_output(["rsvg-convert", "--version"], text=True).splitlines()[0],
        "opencv": cv2.__version__, "numpy": np.__version__, "fonts": fonts_fingerprint(),
    }
    used = set(REFERENCES)
    receipt = {"schema": 1, "renderer": renderer, "splits": {}}
    for split in SPLITS:
        directory = output / split
        manifest = generate_split(directory, split, used, renderer)
        texts = validate_split(manifest, split)
        path = directory / "manifest.json"
        write_json(path, manifest)
        receipt["splits"][split] = {"manifest_sha256": sha256(path.read_bytes()).hexdigest(),
                                    "positives": len(texts), "negatives": len(manifest["samples"])-len(texts)}
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = generate(args.output)
    write_json(args.output / "receipt.json", receipt)
    if LOCK.is_file() and json.loads(LOCK.read_bytes()) != receipt:
        parser.exit(1, "Манифесты отличаются от зафиксированной версии. Проверьте версии рендера и шрифтов.\n")
    for split, entry in receipt["splits"].items():
        print(split, entry)


if __name__ == "__main__":
    main()
