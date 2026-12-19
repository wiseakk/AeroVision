"""Black-box test of an extracted application. Only local, synthetic data."""

from io import BytesIO
import base64
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import httpx
import psutil


EXPECTED_VERSION = "1.0.0rc1"


def check_studio(client):
    def request(method, url, **kwargs):
        return client.request(method, url, **kwargs).raise_for_status()

    info = request("GET", "/api/settings").json()
    assert info["version"] == EXPECTED_VERSION and not info["cuda_provider"]
    assert all(item["present"] for item in info["models"])
    assert "AeroVision Studio" in request("GET", "/").text
    for name in ("studio.js", "studio-research.js", "studio-center.js", "studio.css",
                 "player.js", "workspace.css", "workspace.js", "road.svg"):
        assert request("GET", "/static/" + name).content
    if sys.platform == "win32" and os.environ.get("AEROVISION_ALPHA_FFMPEG") == "1":
        assert info["capture_backend"] == "dshow"
        assert info["capabilities"]["live_preview"] and info["capabilities"]["live_recognition"]
    library = request("GET", "/api/research/library").json()
    assert all(item["present"] for item in library["artifacts"] + library["models"])
    assert request("GET", "/research-artifacts/research-data").json()["groups"]
    print("Studio, research and model inventory OK")

    def fixture(kind, filename):
        response = request("POST", "/api/lab/export/" + kind, json={"level": 0, "frames": 4})
        return ZipFile(BytesIO(response.content)).read(filename)

    png = fixture("image", "signal.png")
    avi = fixture("video", "signal.avi")
    settings = dict(device="cpu", detector="yolox", enhance={"enabled": False})
    options = dict(options=json.dumps(settings))
    frame = request("POST", "/api/process/image", content=png, params={
        **options, "suffix": ".png", "diagnostics": "true"}).json()
    assert frame["device"] == "cpu" and frame["observations"][0]["text"]
    clip = request("POST", "/api/process/video", params={**options, "suffix": ".avi"}, content=avi)
    assert [json.loads(row)["type"] for row in clip.text.splitlines()] == ["frame"] * 4 + ["end"]
    player = request("POST", "/api/player", params={**options, "suffix": ".avi"}, content=avi).json()
    assert player["count"] == 4 and player["frame"]["index"] == 0
    session = "/api/player/" + player["id"]
    assert request("POST", session + "/frame/3?seek=true").json()["index"] == 3
    assert request("DELETE", session).status_code == 204
    lab = request("POST", "/api/lab/preview", json={"simulation": {"level": 0}, "processing": settings}).json()
    assert lab["baseline"]["observations"][0]["display_text"] == lab["truth"]
    crop = frame["observations"][0]["diagnostics"]["crop_original"]
    result = request("POST", "/api/model-lab?device=cpu", content=base64.b64decode(crop.split(",")[1])).json()
    assert {row["id"] for row in result["models"] if row["device"] == "cpu"} == {"custom", "ppocr"}, result["models"]
    print("PNG, AVI, YOLOX, lab, PP-OCRv5 and CNN + BiGRU on CPU OK")

    identity = request("POST", "/api/fpv/replay?loop=true", content=avi).json()["id"]
    session = "/api/fpv/session/" + identity
    after = -1
    for _ in range(10):
        report = request("GET", session, params={"after": after}).json()
        after = report["version"]
        if report["frame"]:
            break
    assert report["frame"] and request("DELETE", session).json()["stopped"]
    request("POST", "/api/benchmark", json={"clips": 1, "frames": 2, "levels": [0], "processing": settings})
    for _ in range(300):
        status = request("GET", "/api/benchmark/status").json()
        if status["state"] != "running":
            break
        time.sleep(.1)
    assert status["state"] == "finished", status
    export = f"/api/benchmark/{status['run_id']}/export/"
    assert request("GET", export + "json").json()["rows"]
    assert len(request("GET", export + "csv").text.splitlines()) > 1
    print("FPV replay, benchmark, JSON and CSV OK")


def run(package, work, repeat):
    environment = dict(os.environ, LOCALAPPDATA=str(work), XDG_DATA_HOME=str(work), TEMP=str(work), TMP=str(work), TMPDIR=str(work))
    if sys.platform == "win32":
        command = [package / "AeroVision.exe"]
        environment["PATH"] = os.environ["SystemRoot"] + r"\System32"
        for name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
            environment.pop(name, None)
    elif (package / "AeroVision.sh").exists():
        command = [package / "AeroVision.sh"]
    else:
        command = [sys.executable, "-B", "-m", "aerovision.portable"]
    log = work / "studio.log"
    with log.open("wb") as stream:
        process = subprocess.Popen([*command, "--no-browser"], cwd=package, env=environment,
                                   stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT)
        try:
            for _ in range(400):
                output = log.read_text(encoding="utf-8", errors="replace")
                address = re.search(r"Studio (http://127\.0\.0\.1:(\d+)/)", output)
                if address or process.poll() is not None:
                    break
                time.sleep(.1)
            assert address, output
            url, port = address.groups()
            with httpx.Client(base_url=url, trust_env=False, timeout=30) as client:
                if repeat:
                    assert client.get("/api/benchmark/history").json()
                else:
                    check_studio(client)
                    if sys.platform == "win32":
                        edge = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft/Edge/Application/msedge.exe"
                        browser = subprocess.run([edge, "--headless", "--disable-gpu", "--no-first-run",
                                                  f"--user-data-dir={work / 'browser'}", "--virtual-time-budget=5000",
                                                  "--dump-dom", url], capture_output=True, timeout=60, check=True)
                        version = re.escape(EXPECTED_VERSION.encode("ascii"))
                        pattern = rb'id="sidebar-version"[^>]*>' + version + b"<"
                        assert re.search(pattern, browser.stdout), browser.stderr[-400:]
                        print("Headless Edge loaded Studio OK")
            server = psutil.Process(process.pid)
            assert not server.children(recursive=True)
            if sys.platform == "win32":
                modules = [Path(m.path) for m in server.memory_maps() if m.path.lower().endswith("python314.dll")]
                assert modules == [package / "runtime/python314.dll"], modules
            process.communicate(b"\n", timeout=15)
            assert process.returncode == 0
            with socket.socket() as test:
                assert test.connect_ex(("127.0.0.1", int(port))) != 0
        except BaseException:
            print(log.read_text(encoding="utf-8", errors="replace")[-3000:])
            raise
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


if __name__ == "__main__":
    with TemporaryDirectory(prefix="Тест Studio ") as directory:
        for repeat in (False, True):
            run(Path(sys.argv[1]).resolve(), Path(directory), repeat)
    print("Shutdown, restart, persistence and port cleanup OK")
