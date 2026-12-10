"""Локальный архив весов, параметров и отчётов OCR с проверкой SHA-256."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_MANIFEST = "archive-manifest.json"
CALIBRATION = "exports/ocr-validation/calibration"
TRAINING = "exports/ocr-training"
REQUIRED = {
    f"{TRAINING}/compact-ocr.onnx", f"{TRAINING}/compact-ocr.json", f"{TRAINING}/full-gru/best.pt",
    f"{TRAINING}/full-gru/last.pt", f"{TRAINING}/full-gru/history.json",
    f"{CALIBRATION}/parameters.json", f"{CALIBRATION}/report.json", f"{TRAINING}/evaluation/report.json",
    "research/ocr_training/protocol.json", "research/ocr_training/dataset-lock.json",
    "research/ocr_validation/protocol.json", "docs/validation/calibration-manifests.json",
}
for root, names in (("data/ocr-training", ("pilot_train", "pilot_val", "train", "val", "test", "unseen")),
                    ("data/ocr-validation", ("cal-fit", "cal-test", "cal-unseen"))):
    REQUIRED.update(f"{root}/{split}/{name}" for split in names for name in ("manifest.json", "manifest.sha256"))
OPTIONAL = (
    "exports/ocr-research/cards/*/manifest.json", "exports/ocr-research/cards/receipt.json",
    "exports/ocr-research/*/*.csv", "exports/ocr-research/*/report.json",
    f"{TRAINING}/pilot*/history.json", f"{TRAINING}/evaluation/*.csv",
    f"{CALIBRATION}/*.csv", f"{CALIBRATION}/results.json", "exports/ocr-validation/audit/audit.json",
    "exports/ocr-validation/audit/timings.csv", "docs/validation/*.json", "docs/validation/*.csv",
    "docs/OCR_TRAINING.md", "docs/OCR_VALIDATION.md", "docs/figures/ocr-training*.csv",
)


def file_digest(file):
    digest = sha256()
    size = 0
    for part in iter(lambda: file.read(1024 * 1024), b""):
        digest.update(part)
        size += len(part)
    return {"sha256": digest.hexdigest(), "bytes": size}


def metadata(path: Path):
    with path.open("rb") as file:
        return file_digest(file)


def create(root: Path, destination: Path) -> dict:
    missing = sorted(name for name in REQUIRED if not (root / name).is_file())
    if missing:
        raise ValueError("Отсутствуют обязательные артефакты: " + ", ".join(missing))
    files = sorted(REQUIRED | {path.relative_to(root).as_posix() for pattern in OPTIONAL
                              for path in root.glob(pattern) if path.is_file()})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=".ocr-archive-", suffix=".zip", dir=destination.parent) as temp:
        path = Path(temp.name)
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            entries = {}
            for name in files:
                artifact = root / name
                archive.write(artifact, name)
                entries[name] = metadata(artifact)
            archive.writestr(ARCHIVE_MANIFEST, json.dumps({"schema": 1, "files": entries}, indent=2) + "\n")
        receipt = verify(path)
        os.link(path, destination)
    return {**receipt, "archive": str(destination)}


def read_entries(archive: ZipFile) -> dict:
    entries = json.loads(archive.read(ARCHIVE_MANIFEST))
    files = entries["files"]
    names = archive.namelist()
    if entries["schema"] != 1 or len(names) != len(set(names)) or set(names) != set(files) | {ARCHIVE_MANIFEST}:
        raise ValueError("Состав архива отличается от манифеста.")
    if not REQUIRED <= set(files):
        raise ValueError("Архив не содержит обязательные артефакты OCR.")
    for name in files:
        path = PurePosixPath(name)
        allowed = name in REQUIRED or any(path.match(pattern) for pattern in OPTIONAL)
        if path.is_absolute() or ".." in path.parts or "\\" in name or not allowed:
            raise ValueError(f"Недопустимый путь в архиве: {name}.")
    return files


def verify(path: Path) -> dict:
    with ZipFile(path) as archive:
        files = read_entries(archive)
        for name, expected in files.items():
            with archive.open(name) as file:
                if file_digest(file) != expected:
                    raise ValueError(f"Контрольная сумма отличается: {name}.")
    return {"archive": str(path), "files": len(files), **metadata(path)}


def restore(archive_path: Path, root: Path) -> dict:
    receipt = verify(archive_path)
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive, TemporaryDirectory(prefix=".ocr-restore-", dir=root) as temporary:
        files = read_entries(archive)
        missing = []
        for name, expected in files.items():
            target = root / name
            if not target.resolve().is_relative_to(root):
                raise ValueError(f"Путь выходит за пределы назначения: {name}.")
            if target.exists():
                if not target.is_file() or metadata(target) != expected:
                    raise ValueError(f"Файл назначения отличается: {name}. Укажите новый каталог.")
            else:
                missing.append(name)
        scratch = Path(temporary)
        for name in missing:
            stage = scratch / name
            stage.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, stage.open("wb") as file:
                shutil.copyfileobj(source, file)
            if metadata(stage) != files[name]:
                raise ValueError(f"Контрольная сумма при восстановлении отличается: {name}.")
        for name in missing:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(scratch / name, target)
    return {**receipt, "restored": len(missing), "destination": str(root)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_subparsers(dest="action", required=True)
    for name in ("create", "verify", "restore"):
        command = group.add_parser(name)
        command.add_argument("archive", type=Path)
        if name != "verify":
            command.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    operations = {"create": lambda: create(args.root, args.archive), "verify": lambda: verify(args.archive),
                  "restore": lambda: restore(args.archive, args.root)}
    try:
        print(json.dumps(operations[args.action](), ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
