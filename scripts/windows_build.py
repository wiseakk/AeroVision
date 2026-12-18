"""Build on Windows x64, in a clean checkout, with the MSVC developer environment."""

from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlretrieve
from zipfile import ZipFile

from aerovision.config import ROOT
from aerovision.studio_additions import ARTIFACTS


SOURCE = ROOT / "packaging/windows"
DIST = ROOT / "dist"
PACKAGE = DIST / "AeroVision"
RUNTIME = PACKAGE / "runtime"
BASE = "AeroVision-0.8-Windows-x64"
EMBED = "https://www.python.org/ftp/python/3.14.10/python-3.14.10-embed-amd64.zip"
EMBED_HASH = "90905e64a840557d8c1bc4f5b74db3d7ee85e3ffb217611cac1c7813acea4159"
RESEARCH = {
    "ocr": "assets.py assets.json dataset.py evaluate.py metrics.py models.py protocol.json",
    "ocr_training": "adapter.py data.py encoding.py evaluate.py protocol.json",
    "ocr_validation": "__init__.py calibrate.py corpus.py physical.py physical.css physical.js "
                      "physical.html print_sheet.py protocol.json",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def manifest(root, files):
    lines = [f"{digest(path)}  {path.relative_to(root).as_posix()}\n" for path in sorted(files)]
    (root / "SHA256SUMS.txt").write_text("".join(lines), encoding="utf-8", newline="\n")


def stage(app, lock="requirements/windows.txt"):
    files = {"aerovision/compact-gru.onnx", "config.toml", "THIRD_PARTY.md", "scripts/make_reliability_fixture.py",
             "docs/validation/calibration-results.json", lock}
    if lock == "requirements/cpu.txt":
        files.add("requirements/common.txt")
    files.update(path for _, path in ARTIFACTS.values())
    files.update(f"research/{folder}/{file}" for folder, names in RESEARCH.items() for file in names.split())
    files.update(f"models/{name}" for name in ("eslav.onnx", "eslav.yml", "plate_yolox_tiny_640.onnx",
                                               "YOLOX-LICENSE.txt", "YOLOX-NOTICE.txt"))
    tracked = subprocess.check_output(["git", "ls-files", "aerovision"], cwd=ROOT, text=True)
    files.update(name for name in tracked.splitlines() if name.endswith((".py", ".js", ".css", ".html", ".svg")))
    for name in sorted(files):
        target = app / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, target)
    custom = app / "exports/ocr-training"
    custom.mkdir(parents=True)
    for name in ("compact-ocr.json", "compact-ocr.onnx"):
        shutil.copyfile(SOURCE / "ocr" / name, custom / name)
    assets = json.loads((app / "docs/validation/calibration-results.json").read_bytes())["assets"]
    if (digest(app / "aerovision/compact-gru.onnx") !=
            "217561dddfd585322dff65887b6452db9b6a634a3abaa0bce0ec7329885a1989"
            or digest(custom / "compact-ocr.onnx") != assets["custom_onnx_sha256"]
            or digest(app / "models/eslav.onnx") != assets["ppocr_onnx_sha256"]
            or digest(app / "models/eslav.yml") != assets["ppocr_dictionary_sha256"]
            or digest(app / "models/plate_yolox_tiny_640.onnx") !=
            "e5350bb2152eb44fa129b2438d1e39bbbf3c27accfe51cd893ce6e17d028d0b9"):
        raise ValueError("Frozen weights, dictionary or calibration mismatch")
    manifest(app, (path for path in app.rglob("*") if path.is_file()))


def trim_wheels(lib):
    # pip console wrappers point at the build host. Only the embedded interpreter is used.
    for extra in ("bin", "onnxruntime/datasets"):
        if (lib / extra).exists():
            shutil.rmtree(lib / extra)
    for path in (lib / "cv2/data").glob("*.xml"):
        path.unlink()
    for path in (lib / "numpy").rglob("tests"):
        if path.is_dir():
            shutil.rmtree(path)


def stage_capture_runtime(runtime):
    """The experimental capture runtime is supplied only by the Alpha build."""
    if os.environ.get("AEROVISION_ALPHA_FFMPEG") != "1":
        return
    bundle = ROOT / ".alpha-ffmpeg"
    name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    shutil.copy2(bundle / name, runtime / name)
    shutil.copytree(bundle / "ffmpeg-source", runtime / "ffmpeg-source")


def build():
    if sys.platform != "win32" or sys.maxsize < 2**32:
        raise RuntimeError("Use the x64 Windows runner")
    RUNTIME.mkdir(parents=True)
    archive = DIST / "runtime.zip"
    urlretrieve(EMBED, archive)
    if digest(archive) != EMBED_HASH:
        raise ValueError("Unexpected CPython archive")
    with ZipFile(archive) as bundle:
        bundle.extractall(RUNTIME)
    archive.unlink()
    for executable in RUNTIME.glob("*.exe"):
        executable.unlink()
    (RUNTIME / "python314._pth").write_text("python314.zip\n.\nLib\n../app\n", encoding="ascii")
    crt = Path(os.environ["VCToolsRedistDir"]) / "x64/Microsoft.VC143.CRT"
    if not (crt / "msvcp140.dll").is_file():
        raise FileNotFoundError(crt)
    for dll in crt.glob("*.dll"):
        shutil.copyfile(dll, RUNTIME / dll.name)
    subprocess.run([sys.executable, "-m", "pip", "install", "--target", RUNTIME / "Lib",
                    "--no-compile", "--require-hashes", "--only-binary=:all:", "-r",
                    ROOT / "requirements/windows.txt"], check=True)
    trim_wheels(RUNTIME / "Lib")
    subprocess.run(["cl", "/nologo", "/utf-8", "/O2", "/MT", SOURCE / "launcher.c",
                    f"/Fe:{PACKAGE / 'AeroVision.exe'}", "/link", "/MANIFEST:EMBED",
                    f"/MANIFESTINPUT:{SOURCE / 'utf8.manifest'}"], cwd=DIST, check=True)
    stage(PACKAGE / "app")
    stage_capture_runtime(RUNTIME)
    shutil.copyfile(SOURCE / "README.txt", PACKAGE / "README.txt")
    shutil.make_archive(str(DIST / (BASE + "-CPU-Portable")), "zip", DIST, PACKAGE.name)


if __name__ == "__main__":
    if "--checksums" in sys.argv:
        manifest(DIST, [DIST / (BASE + "-CPU-Portable.zip"), DIST / (BASE + "-Setup.exe")])
    else:
        build()
