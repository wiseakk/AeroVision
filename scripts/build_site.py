"""Сборка публичного двуязычного сайта из явного перечня файлов."""

import argparse
from html import escape
import json
from pathlib import Path
import re
import shutil


ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "site.css": "site/site.css", "site.js": "site/site.js",
    "studio-fpv.png": "docs/screenshots/aerovision-07-fpv.png",
    "studio-models.png": "docs/screenshots/aerovision-07-laboratory.png",
    "training.png": "docs/figures/ocr-training.png",
    "calibration.png": "docs/validation/ocr-confidence.png",
    "research.json": "docs/validation/research-center.json",
    "ocr-summary.csv": "docs/figures/ocr-research-summary.csv",
    "ocr-training.csv": "docs/figures/ocr-training-summary.csv",
}


def build(destination):
    (destination / "assets").mkdir(parents=True, exist_ok=True)
    (destination / "en").mkdir(exist_ok=True)
    template = (ROOT / "site/index.template.html").read_text()
    contents = json.loads((ROOT / "site/content.json").read_bytes())
    for name, source in ASSETS.items():
        shutil.copyfile(ROOT / source, destination / "assets" / name)
    for lang, article in contents.items():
        english = lang == "en"
        data = article | {"lang": lang, "root": "../" if english else "./",
                          "alternate": "../" if english else "./en/", "alternate_lang": "ru" if english else "en"}
        page = re.sub(r"@@([a-z_]+)@@", lambda match: escape(data[match[1]], quote=True), template)
        folder = destination / ("en" if english else "")
        (folder / "index.html").write_text(page, encoding="utf-8")
    (destination / ".nojekyll").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)


if __name__ == "__main__":
    main()
