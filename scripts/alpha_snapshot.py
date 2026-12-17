"""Stage and collect side-by-side Alpha artifacts in a disposable Actions checkout."""

import argparse
from hashlib import file_digest
import os
from pathlib import Path
import re
import shutil
import subprocess


VERSION = "0.9.0a2"
LABEL = "AeroVision-0.9.0-Alpha.2"
DATA_FOLDER = "AeroVisionAlpha2"
BUILDS = {
    "windows": {
        "AeroVision-0.8-Windows-x64-CPU-Portable.zip": f"{LABEL}-Windows-x64-CPU-Portable.zip",
        "AeroVision-0.8-Windows-x64-Setup.exe": f"{LABEL}-Windows-x64-Setup.exe",
    },
    "linux": {
        "AeroVision-0.8-Linux-x64-CPU-Portable.tar.gz": f"{LABEL}-Linux-x64-CPU-Portable.tar.gz",
    },
    "macos": {
        "AeroVision-0.8.0-macOS-Intel-CPU-Portable.zip": f"{LABEL}-macOS-Intel-CPU-Portable.zip",
    },
}


def rewrite(path, substitutions):
    """Fail closed if the inherited recipe changed instead of building a mislabeled Alpha."""
    source = path.read_text(encoding="utf-8")
    for before, after in substitutions:
        count = source.count(before)
        if count != 1:
            raise ValueError(f"{path}: expected one occurrence of {before!r}, found {count}")
        source = source.replace(before, after)
    path.write_text(source, encoding="utf-8")


def isolate_version(root):
    path = root / "aerovision/__init__.py"
    source = path.read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "([^"]+)"$', source, flags=re.MULTILINE)
    if not match or match[1] not in {"0.8.0", "0.9.0-alpha.1", "0.9.0a1", VERSION}:
        raise ValueError(f"{path}: expected compatibility baseline or Alpha version")
    if match[1] != VERSION:
        rewrite(path, [(match[0], f'__version__ = "{VERSION}"')])
        return VERSION
    return match[1]


def prepare(root, target):
    version = isolate_version(root)
    rewrite(root / "aerovision/portable.py", [
        ('home / "AeroVision" / "data"', f'home / "{DATA_FOLDER}" / "data"'),
    ])
    smoke = root / "scripts/windows_smoke.py"
    source = smoke.read_text(encoding="utf-8")
    substitutions = [
        ('info["version"] == "0.8.0"', f'info["version"] == "{version}"'),
        ('[^>]*>0.8.0<', f'[^>]*>{re.escape(version)}<'),
    ]
    expected_info, expected_edge = substitutions
    if expected_info[0] not in source and expected_info[1] in source:
        substitutions.remove(expected_info)
    if expected_edge[0] not in source and expected_edge[1] in source:
        substitutions.remove(expected_edge)
    rewrite(smoke, substitutions + [
        ('process.communicate(b"\\n", timeout=15)',
         f'assert (work / "{DATA_FOLDER}" / "data" / "experiments.sqlite3").is_file()\n'
         '            process.communicate(b"\\n", timeout=15)'),
    ])

    if target == "windows":
        # Separate installer product identity, destination and shortcuts. Never upgrade stable in place.
        rewrite(root / "packaging/windows/setup.iss", [
            ("AppId=wiseakk.AeroVision", "AppId=wiseakk.AeroVision.Alpha2"),
            ("AppName=AeroVision", "AppName=AeroVision Alpha 2"),
            ("AppVersion=0.8.0", f"AppVersion={version}"),
            (r"Programs\AeroVision", r"Programs\AeroVisionAlpha2"),
            ("DefaultGroupName=AeroVision", "DefaultGroupName=AeroVision Alpha 2"),
            (r'Name: "{group}\AeroVision"', r'Name: "{group}\AeroVision Alpha 2"'),
            (r'Name: "{autodesktop}\AeroVision"', r'Name: "{autodesktop}\AeroVision Alpha 2"'),
        ])
        rewrite(root / "packaging/windows/README.txt", [
            ("AeroVision 0.8.0", f"AeroVision {version} · тестовая сборка"),
            (r'%LOCALAPPDATA%\AeroVision\data', rf'%LOCALAPPDATA%\{DATA_FOLDER}\data'),
        ])
    elif target == "linux":
        rewrite(root / "scripts/linux_portable.sh", [
            ("AeroVision 0.8 CPU", f"AeroVision {version} Alpha CPU"),
            ("Проверено на CachyOS.", "Сборка CI. Аппаратные тесты не проводились."),
            ("$XDG_DATA_HOME/AeroVision/data", f"$XDG_DATA_HOME/{DATA_FOLDER}/data"),
            ("~/.local/share/AeroVision/data", f"~/.local/share/{DATA_FOLDER}/data"),
        ])
    else:
        # Only the copy shipped inside the Alpha archive is changed.
        (root / "docs/MACOS_INTEL.md").write_text(
            f"""# AeroVision {version} · тестовая версия для Intel Mac

Распакуйте ZIP полностью и запустите `AeroVision.command`. Studio откроется
в браузере на указанном в Terminal адресе `127.0.0.1`. Для выхода нажмите Enter
в Terminal. Встроенный Python и CPU-модели включены. В отсутствие разрешения на
запуск неподписанной или ненотарифицированной сборки не отключайте Gatekeeper.

Для демонстрации загрузите фото или учебное видео. USB, приёмник и аппаратный
захват на этом Mac не проверены. Целевой CI: Intel macOS 15 (Sequoia).
По умолчанию данные отдельны от 0.8 и Alpha 1: `~/Library/Application Support/{DATA_FOLDER}/data`.
Контрольная сумма находится в `SHA256SUMS.txt` рядом с ZIP в артефакте CI.
""", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def collect(root, target):
    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True,
    ).strip()
    if source_commit != os.environ["GITHUB_SHA"]:
        raise RuntimeError("The checked-out commit does not match the workflow run")
    output = root / "alpha-out"
    output.mkdir()
    built = []
    for original, filename in BUILDS[target].items():
        source = root / "dist" / original
        if not source.is_file() or source.stat().st_size == 0:
            raise FileNotFoundError(source)
        target_file = output / filename
        shutil.copyfile(source, target_file)
        built.append(target_file)
    (output / "SOURCE-COMMIT.txt").write_text(
        f"{source_commit}\nAeroVision 0.9 Alpha 2 CI snapshot, {target}.\n"
        "This artifact is not a published release. Physical hardware: NOT RUN.\n",
        encoding="utf-8",
    )
    (output / "SHA256SUMS.txt").write_text(
        "".join(f"{digest(path)}  {path.name}\n" for path in sorted(built)),
        encoding="utf-8",
    )
    print((output / "SHA256SUMS.txt").read_text(encoding="utf-8"), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "collect"))
    parser.add_argument("target", choices=BUILDS)
    args = parser.parse_args()
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("GITHUB_REF") != "refs/heads/develop/v0.9":
        parser.error("Use only in the disposable develop/v0.9 Actions job.")
    root = Path(__file__).resolve().parents[1]
    (prepare if args.phase == "prepare" else collect)(root, args.target)


if __name__ == "__main__":
    main()
