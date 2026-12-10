"""Отдельная загрузка и проверка закреплённых OCR-весов."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from aerovision.config import ROOT


ASSETS_PATH = Path(__file__).with_name("assets.json")


def assets_for(model: str) -> list:
    return json.loads(ASSETS_PATH.read_bytes())[model]


def matches(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest() == expected


def validate_assets(models: Path, model: str) -> list[Path]:
    paths = []
    for asset in assets_for(model):
        path = models / asset["file"]
        if not matches(path, asset["sha256"]):
            setup = "./scripts/fetch_models.sh" if model == "ppocr" else "python -m research.ocr.assets"
            raise ValueError(f"{path} отсутствует или SHA-256 отличается. Получите файл через {setup}.")
        paths.append(path)
    return paths


def download(models: Path) -> None:
    for model in ("cct", "tesseract"):
        for asset in assets_for(model):
            destination = models / asset["file"]
            if matches(destination, asset["sha256"]):
                print(f"{destination}: SHA-256 OK")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".ocr-assets-", dir=destination.parent) as temp:
                staged = Path(temp) / destination.name
                subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                                "--retry", "2", "--max-time", "180", "--output", str(staged), asset["url"]],
                               check=True)
                if not matches(staged, asset["sha256"]):
                    raise ValueError(f"Контрольная сумма {destination.name} отличается.")
                staged.replace(destination)
            print(f"{destination}: SHA-256 OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    download(args.models)
