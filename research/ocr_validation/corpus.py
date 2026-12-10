"""Новые разделённые выборки для калибровки и оценки замороженных OCR."""

import argparse
import json
from pathlib import Path

import cv2

from aerovision.config import ROOT
from research.ocr.evaluate import validate_partition
from research.ocr_training.data import GROUPS, check_leakage, digest, generate_split, historical_texts
from research.ocr_training.data import load_manifest, protocol as training_protocol, write_json

PROTOCOL = Path(__file__).with_name("protocol.json")
LOCK = ROOT / "docs/validation/calibration-manifests.json"
OLD_CARDS = ROOT / "data/ocr-training"
HISTORY = ROOT / "exports/ocr-research/cards"


def protocol() -> dict:
    return json.loads(PROTOCOL.read_bytes())


def previous_manifests(cards: Path, history: Path) -> dict:
    return validate_partition(history) | {
        split: load_manifest(cards, split) for group in GROUPS.values() for split in group
    }


def all_disjoint(manifests: dict, history: Path) -> None:
    from scripts.make_reliability_fixture import REFERENCES
    historical_texts(history, training_protocol())
    check_leakage(manifests, set(REFERENCES))


def read_split(root: Path, split: str) -> dict:
    folder = root / split
    path = folder / "manifest.json"
    manifest = json.loads(path.read_bytes())
    plan = protocol()["calibration"]["splits"][split]
    actual = digest(path)
    if LOCK.is_file() and actual != json.loads(LOCK.read_bytes())[split]["sha256"]:
        raise ValueError(f"{split}: манифест отличается от зафиксированного.")
    positives = sum(bool(item["text"]) for item in manifest["samples"])
    if (actual != (folder / "manifest.sha256").read_text().strip()
            or manifest["split"] != split or manifest["seed"] != plan["seed"]
            or manifest["protocol_sha256"] != digest(PROTOCOL)
            or positives != plan["positives"] or len(manifest["samples"]) - positives != plan["negatives"]):
        raise ValueError(f"{split}: манифест не соответствует протоколу.")
    return manifest


def generate(root: Path, cards: Path, history: Path, workers: int) -> None:
    cv2.setNumThreads(1)
    manifests = previous_manifests(cards, history)
    all_disjoint(manifests, history)
    used = historical_texts(history, training_protocol())
    used.update(item["text"] for manifest in manifests.values() for item in manifest["samples"] if item["text"])
    receipt = {}
    for split, plan in protocol()["calibration"]["splits"].items():
        group = plan["font_group"]
        fonts = training_protocol()["unseen_fonts" if group == "unseen" else "fonts"]
        generate_split(root / split, split, plan, tuple(fonts), used, workers, protocol_path=PROTOCOL, font_group=group)
        manifests[split] = read_split(root, split)
        receipt[split] = {"sha256": digest(root / split / "manifest.json"), "samples": len(manifests[split]["samples"])}
    all_disjoint(manifests, history)
    write_json(root / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cards", type=Path, default=OLD_CARDS)
    parser.add_argument("--history", type=Path, default=HISTORY)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    generate(args.output, args.cards, args.history, args.workers)


if __name__ == "__main__":
    main()
