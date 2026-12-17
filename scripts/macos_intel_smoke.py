"""Verify extracted Intel Preview distribution, including offline-only route behavior."""

import platform
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts import windows_smoke


def run_smoke(package: Path):
    assert platform.system() == "Darwin" and platform.machine() == "x86_64"
    bundled = package / "runtime/bin/python3.13"
    assert (package / "AeroVision.command").is_file()
    assert (package / "AeroVision.sh").is_file()
    subprocess.run([bundled, "-I", "-c",
        "import platform, sys, cv2, onnxruntime; "
        "assert platform.machine() == 'x86_64'; "
        "assert sys.version_info[:3] == (3, 13, 18); "
        "assert 'CPUExecutionProvider' in onnxruntime.get_available_providers()"], check=True)

    original = windows_smoke.check_studio

    def check_studio(client):
        defaults = client.get("/api/settings").raise_for_status().json()
        assert defaults["capture_backend"] == "files-only"
        assert not defaults["capabilities"]["live_preview"] and not defaults["capabilities"]["live_recognition"]
        assert defaults["capabilities"]["file_replay"] and not defaults["capabilities"]["remote_processing"]
        assert client.get("/api/devices").raise_for_status().json() == []
        fpv = client.get("/api/fpv/devices").raise_for_status().json()
        assert fpv["backend"] == "files-only" and fpv["devices"] == [] and fpv["scenarios"]
        for endpoint in ("/api/camera/0", "/api/fpv/device"):
            assert client.post(endpoint).status_code == 501
        original(client)

    windows_smoke.check_studio = check_studio
    with TemporaryDirectory(prefix="AeroVision Проверка ") as folder:
        work = Path(folder)
        windows_smoke.run(package, work, repeat=False)
        windows_smoke.run(package, work, repeat=True)
    print("Intel x86_64 ZIP, offline-only routes, shutdown and restart OK")


if __name__ == "__main__":
    run_smoke(Path(sys.argv[1]).resolve())
