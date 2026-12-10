"""Диагностика V4L2 и USB-приёмника без запуска захвата."""

import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess

from aerovision.v4l2 import FORMATS, v4l2_inventory


def receiver_info() -> dict:
    executable = shutil.which("lsusb")
    if executable is None:
        return {"usb_id": "534d:0021", "present": None, "detail": "Команда lsusb отсутствует."}
    result = subprocess.run([executable, "-d", "534d:0021"], capture_output=True, text=True, timeout=5)
    present = True if result.stdout.strip() else (None if result.stderr.strip() else False)
    return {"usb_id": "534d:0021", "present": present,
            "detail": result.stdout.strip() or result.stderr.strip() or "Приёмник не найден."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, help="Ограничить вывод указанным узлом V4L2.")
    parser.add_argument("--brief", action="store_true", help="Пропустить перечисление режимов.")
    args = parser.parse_args()
    nodes = v4l2_inventory(modes=not args.brief)
    if args.path is not None:
        nodes = [node for node in nodes if node["path"] == str(args.path)]
    try:
        receiver = receiver_info()
    except (OSError, subprocess.TimeoutExpired) as error:
        receiver = {"usb_id": "534d:0021", "present": None, "detail": str(error)}
    print(json.dumps({"kernel": platform.release(), "architecture": platform.machine(), "receiver": receiver,
                      "decoder_formats": sorted(FORMATS), "interfaces": nodes}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
