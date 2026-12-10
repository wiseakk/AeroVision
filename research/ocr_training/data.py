"""Подготовка пилотных, обучающих и отложенных карточек для OCR 0.4."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from research.ocr.dataset import CONDITIONS, NEGATIVES, SIZES, capture, combination, negative_plate, save_sample
from scripts.make_reliability_fixture import REFERENCES, plate, rasterize


PROTOCOL = Path(__file__).with_name("protocol.json")
LOCK = Path(__file__).with_name("dataset-lock.json")
GROUPS = {"pilot": ("pilot_train", "pilot_val"), "fit": ("train", "val"), "holdout": ("test", "unseen")}
FOLD_PREREQUISITES = {"pilot": (), "fit": GROUPS["pilot"], "holdout": GROUPS["pilot"] + GROUPS["fit"]}


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def protocol() -> dict:
    return json.loads(PROTOCOL.read_bytes())


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_manifest(root: Path, split: str) -> dict:
    folder = root / split
    path = folder / "manifest.json"
    manifest = json.loads(path.read_bytes())
    actual_hash = digest(path)
    if LOCK.is_file() and actual_hash != json.loads(LOCK.read_bytes())["manifests"][split]["sha256"]:
        raise ValueError(f"{split}: SHA-256 отличается от зафиксированной выборки.")
    if (actual_hash != (folder / "manifest.sha256").read_text().strip()
            or manifest["split"] != split or manifest["protocol_sha256"] != digest(PROTOCOL)):
        raise ValueError(f"{split}: манифест не соответствует текущему протоколу.")
    items = manifest["samples"]
    positive = sum(item["text"] is not None for item in items)
    settings = protocol()["splits"][split]
    if positive != settings["positives"] or len(items) - positive != settings["negatives"]:
        raise ValueError(f"{split}: неверное количество карточек.")
    return manifest


def check_leakage(manifests: dict[str, dict], historical: set[str]) -> None:
    texts = set(historical)
    images = set()
    for split, manifest in manifests.items():
        for item in manifest["samples"]:
            text, image = item["text"], item["sha256"]
            if text is not None:
                if text in texts:
                    raise ValueError(f"{split}: повтор эталонной строки {item['id']}.")
                texts.add(text)
            if image in images:
                raise ValueError(f"{split}: повтор изображения {item['id']}.")
            images.add(image)


def historical_texts(root: Path, settings: dict) -> set[str]:
    used = set(REFERENCES)
    for split, expected in settings["historical_manifest_sha256"].items():
        path = root / split / "manifest.json"
        if digest(path) != expected:
            raise ValueError(f"Исторический набор {split} отличается от 0.3.")
        used.update(item["text"] for item in json.loads(path.read_bytes())["samples"] if item["text"])
    return used


def renderer_fingerprint(fonts: tuple[str, ...]) -> dict:
    identity = {}
    for family in fonts:
        result = subprocess.check_output(
            ["fc-match", "--format", "%{family}\n%{file}", f"{family}:style=Bold"], text=True
        )
        families, path = result.splitlines()
        if family not in families.split(","):
            raise ValueError(f"Не найден шрифт {family}. Fontconfig предлагает {families}.")
        file = Path(path)
        identity[family] = {"filename": file.name, "sha256": digest(file)}
    return {"librsvg": subprocess.check_output(["rsvg-convert", "--version"], text=True).splitlines()[0],
            "opencv": cv2.__version__, "numpy": np.__version__, "fonts": identity}


def jobs_for(plan: dict, fonts: tuple[str, ...], used: set[str]):
    design = tuple(product(fonts, SIZES, CONDITIONS))
    seed = plan["seed"]
    for index in range(plan["positives"] + plan["negatives"]):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        font, size, condition = design[index % len(design)]
        positive = index < plan["positives"]
        kind = None if positive else tuple(NEGATIVES)[(index-plan["positives"]) % len(NEGATIVES)]
        digits = 2 + (index + index//len(design)) % 2
        text = combination(rng, digits, used) if positive or kind == "near_format" else None
        # Последняя цифра региона заменена на Z на карточках near_format. У них пустая CTC-цель.
        if kind == "near_format":
            text = text[:6] + text[6:-1] + "Z"
        yield index, rng, font, size, condition, kind, text


def generate_split(folder: Path, split: str, plan: dict, fonts: tuple[str, ...], used: set[str], workers: int,
                   *, protocol_path: Path = PROTOCOL, font_group: str | None = None) -> dict:
    (folder / "images").mkdir(parents=True, exist_ok=True)
    identity = renderer_fingerprint(fonts)
    if LOCK.is_file():
        group = font_group or ("unseen" if split == "unseen" else "known")
        expected = json.loads(LOCK.read_bytes())["renderers"][group]
        if identity != expected:
            raise ValueError(f"{split}: изменились версии рендера или файлы шрифтов.")

    def render(job) -> dict:
        index, rng, font, size, condition, kind, text = job
        divider = float(rng.uniform(.685, .79))
        if text is not None:
            sign = rasterize(plate(text, divider, font))
        else:
            sign = negative_plate(kind, font)
        image, details = capture(sign, rng, size, condition)
        return save_sample(folder, f"{split}-{index:05d}", image, {
            "text": text if kind is None else None, "negative_kind": kind,
            "font": font, "size": size, "condition": condition, "divider": divider, **details,
        })

    jobs = list(jobs_for(plan, fonts, used))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(render, jobs))
    rng = np.random.default_rng(plan["seed"])
    rng.shuffle(records)
    manifest = {"schema": 1, "split": split, "seed": plan["seed"], "protocol_sha256": digest(protocol_path),
                "renderer": identity, "samples": records}
    path = folder / "manifest.json"
    write_json(path, manifest)
    (folder / "manifest.sha256").write_text(digest(path) + "\n", encoding="utf-8")
    return manifest


def generate(root: Path, history: Path, stage: str, workers: int) -> None:
    cv2.setNumThreads(1)
    settings = protocol()
    historical = historical_texts(history, settings)
    initial = {split: load_manifest(root, split) for split in FOLD_PREREQUISITES[stage]}
    check_leakage(initial, historical)
    used = historical | {item["text"] for manifest in initial.values() for item in manifest["samples"] if item["text"]}
    for split in GROUPS[stage]:
        fonts = tuple(settings["unseen_fonts" if split == "unseen" else "fonts"])
        generate_split(root / split, split, settings["splits"][split], fonts, used, workers)
        initial[split] = load_manifest(root, split)
        print(split, digest(root / split / "manifest.json"), len(initial[split]["samples"]), flush=True)
    check_leakage(initial, historical)


def read_image(folder: Path, item: dict) -> np.ndarray:
    payload = (folder / item["image"]).read_bytes()
    if sha256(payload).hexdigest() != item["sha256"]:
        raise ValueError(f"{item['id']}: SHA-256 изображения отличается.")
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None or list(image.shape[1::-1]) != item["roi_size"]:
        raise ValueError(f"{item['id']}: повреждённое изображение.")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", type=Path, default=Path("exports/ocr-research/cards"))
    parser.add_argument("--stage", choices=GROUPS, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    generate(args.output, args.history, args.stage, args.workers)


if __name__ == "__main__":
    main()
