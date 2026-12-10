"""Длительная проверка локального HTTP Studio на учебном AVI."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from time import monotonic, sleep

import httpx
import numpy as np
import psutil

from aerovision.config import ROOT
from scripts.fpv_stability import fixture


def wait(action, seconds=15):
    until = monotonic() + seconds
    while monotonic() < until:
        try:
            if value := action():
                return value
        except (httpx.TransportError, httpx.HTTPStatusError):
            pass
        sleep(.12)
    raise RuntimeError("Ожидание условия завершилось по тайм-ауту.")


def vram(pid):
    try:
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=3, check=True)
        return sum(int(size) for line in result.stdout.splitlines()
                   if len(fields := line.split(",")) == 2 and (process := fields[0].strip()) == str(pid)
                   and (size := fields[1].strip()).isdigit())
    except (OSError, subprocess.SubprocessError):
        return None


def start_studio(directory: Path, port: int, stream, *, weights=True):
    setup = (
        "import sys, uvicorn; from pathlib import Path; from aerovision.config import Settings; "
        "from aerovision.studio import create_app; "
        "path=Path(sys.argv[1]); settings=Settings.load(); settings.data_dir=path; settings.max_upload_mib=4; "
        "settings.model_dir=settings.model_dir if sys.argv[3]=='1' else path/'absent'; "
        "settings.experimental_ocr=settings.experimental_ocr if sys.argv[3]=='1' else path/'absent.onnx'; "
        "uvicorn.run(create_app(settings), host='127.0.0.1', port=int(sys.argv[2]), access_log=False)"
    )
    scratch = directory / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([sys.executable, "-c", setup, str(directory), str(port), str(int(weights))],
                            cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=os.environ | {"TMPDIR": str(scratch)})


def client(port):
    return httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=12, trust_env=False)


def get_state(api, identity, after=-1, frame_after=0):
    return api.get(f"/api/fpv/session/{identity}", params={"after": after, "frame_after": frame_after}).raise_for_status().json()


def start_replay(api, video, *, scenario="mixed"):
    result = api.post("/api/fpv/replay", params={"scenario": scenario, "loop": "true"}, content=video)
    return result.json()["id"] if result.status_code == 200 else None


def setup_checks(api, video, image):
    cases = {}
    cases["home"] = api.get("/").status_code
    cases["model_lab"] = api.get("/api/research/library").status_code
    cases["foreign_host"] = api.get("/api/settings", headers={"Host": "audit.invalid"}).status_code
    cases["foreign_origin"] = api.post("/api/fpv/replay", headers={"Origin": "http://audit.invalid"}, content=video).status_code
    cases["artifact_allowlist"] = api.get("/research-artifacts/not-listed").status_code
    cases["upload_limit"] = api.post("/api/fpv/replay", content=b"a" * (4 * 1024**2 + 1)).status_code
    cases["upload_limit_chunked"] = api.post("/api/process/video", content=(b"a" * 80000 for _ in range(60))).status_code
    cases["physical_upload_limit"] = api.post("/physical-tool/api/photo", headers={"Content-Type": "application/octet-stream"},
                                              content=(b"a" * 1024**2 for _ in range(33))).status_code
    cases["empty_upload"] = api.post("/api/fpv/replay", content=b"").status_code
    playlist = api.post("/api/fpv/replay", content=b"#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-ENDLIST\n")
    cases["playlist_container"] = playlist.status_code
    expected = {"home": 200, "model_lab": 200, "foreign_host": 400, "foreign_origin": 403,
                "artifact_allowlist": 404, "upload_limit": 413, "upload_limit_chunked": 413,
                "physical_upload_limit": 413, "empty_upload": 422, "playlist_container": 200}
    if cases != expected:
        raise RuntimeError(f"Контрольные статусы HTTP: {cases}")
    # Дождаться освобождения слота после отказа декодера и проверить повреждённый бинарный файл.
    playlist_id = playlist.json()["id"]
    wait(lambda: get_state(api, playlist_id)["state"] == "error")
    cases["playlist_result"] = "error"
    api.delete(f"/api/fpv/session/{playlist_id}").raise_for_status()
    invalid = start_replay(api, b"damaged video contents")
    if invalid is None:
        raise RuntimeError("Не удалось открыть сессию проверки плохого файла.")
    states = wait(lambda: (status := get_state(api, invalid))["state"] == "error" and status)
    cases["corrupt_result"] = states["state"]
    api.delete(f"/api/fpv/session/{invalid}").raise_for_status()
    cases["loopback_bind"] = api.base_url.host
    cases["physical_count"] = api.get("/physical-tool/api/session").raise_for_status().json()["count"]
    response = api.post("/api/model-lab?device=cpu", content=image)
    cases["valid_image"] = response.status_code
    if response.status_code != 200:
        raise RuntimeError(response.text)
    return cases


class Browser:
    def __init__(self, path, directory, port):
        self.port = port
        self.origin = f"http://127.0.0.1:{port}"
        self.socket = client(port + 1)
        self.log = (directory / "firefox.log").open("w")
        self.process = subprocess.Popen([str(path), "--port", str(port+1), "--profile-root", str(directory)],
                                        stdout=self.log, stderr=subprocess.STDOUT)
        self.session = None
        try:
            wait(lambda: self.socket.get("/status").json()["value"]["ready"])
            self.session = self.command("/session", "POST", {"capabilities": {"alwaysMatch": {
                "browserName": "firefox", "moz:firefoxOptions": {"args": ["-headless"],
                    "prefs": {"network.captive-portal-service.enabled": False,
                              "datareporting.healthreport.uploadEnabled": False}}
            }}})["sessionId"]
        except BaseException:
            self.close()
            raise

    def command(self, suffix, method="GET", body=None, in_session=False):
        path = ("/session/" + self.session if in_session else "") + suffix
        return self.socket.request(method, path, json=body).raise_for_status().json()["value"]

    def js(self, script):
        return self.command("/execute/sync", "POST", {"script": script, "args": []}, in_session=True)

    def visit(self, clip: Path):
        initial = self.command("/window", in_session=True)
        tab = self.command("/window/new", "POST", {"type": "tab"}, in_session=True)["handle"]
        self.command("/window", "POST", {"handle": tab}, in_session=True)
        try:
            self.command("/url", "POST", {"url": self.origin + "/#fpv"}, in_session=True)
            wait(lambda: self.js('return document.querySelector("#fpv-start") !== null'))
            self.js('const s=document.querySelector("#fpv-input");s.value="replay";s.dispatchEvent(new Event("change"));')
            el = self.command("/element", "POST", {"using": "css selector", "value": "#fpv-file"}, in_session=True)
            key = next(iter(el.values()))
            self.command("/element/" + key + "/value", "POST", {"text": str(clip)}, in_session=True)
            self.js('document.querySelector("#fpv-loop").checked=true;document.querySelector("#fpv-scenario").value="mixed";document.querySelector("#fpv-form").requestSubmit();')
            wait(lambda: self.js('return document.querySelector("#fpv-screen img") !== null'))
            sleep(3)
            wait(lambda: self.js('return document.querySelector("#fpv-screen img") !== null'))
        finally:
            self.command("/window", "DELETE", in_session=True)
            self.command("/window", "POST", {"handle": initial}, in_session=True)

    def close(self):
        try:
            if self.session:
                self.command("", "DELETE", in_session=True)
        finally:
            self.process.terminate()
            self.process.wait(timeout=10)
            self.socket.close()
            self.log.close()


def percentiles(values):
    return {f"p{q}": float(np.percentile(values, q)) for q in (50, 95, 99)} if values else {}


def run(output: Path, seconds: int, port: int, gecko: Path | None, cycle: float, *, overnight=False):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    clip = output / "training-signal.avi"
    fixture(clip)
    video = clip.read_bytes()
    image = (ROOT / "data/ocr-training/test/images/test-00048.png").read_bytes()
    counts = Counter()
    failures = []
    with TemporaryDirectory(prefix="av-stability-") as directory, (output / "server.log").open("w") as server_log:
        work = Path(directory)
        sideless = start_studio(work / "no-assets", port+2, server_log, weights=False)
        try:
            with client(port+2) as api:
                wait(lambda: api.get("/").raise_for_status())
                results = api.post("/api/model-lab", content=image).raise_for_status().json()
                assert all(not model["present"] and model.get("error") for model in results["models"])
                identity = start_replay(api, video, scenario="normal")
                wait(lambda: get_state(api, identity)["frame"])
                assert api.delete(f"/api/fpv/session/{identity}").json()["stopped"]
                counts["no_weights_monitor"] += 1
        finally:
            sideless.terminate()
            sideless.wait(timeout=20)

        server = start_studio(work / "studio", port, server_log)
        browser = None
        lab = None
        done = threading.Event()
        phase = {"name": "setup"}
        rows = []
        video_rows, stops, abandoned = [], [], []

        process = psutil.Process(server.pid)

        def snapshot(started):
            return {"seconds": round(monotonic()-started, 3), "rss_mib": process.memory_info().rss / 1024**2,
                    "cpu_percent_of_one_core": process.cpu_percent(), "vram_mib": vram(server.pid),
                    "threads": process.num_threads(), "fds": process.num_fds(), "phase": phase["name"]}

        def sample(started):
            metric_file = output / "resources.csv"
            process.cpu_percent()
            with metric_file.open("w", newline="") as file:
                writer = None
                while not done.is_set():
                    row = snapshot(started)
                    rows.append(row)
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    done.wait(5)

        def lab_client():
            with client(port) as api:
                index = 0
                while not done.wait(7):
                    device = ("cpu", "cuda")[index % 2]
                    concurrent = phase["name"] in ("monitor", "browser")
                    try:
                        result = api.post("/api/model-lab", params={"device": device, "reference": "T411EA819"},
                                          content=image).raise_for_status().json()
                        rows_model = result["models"]
                        if len(rows_model) != 2 or any(model.get("error") or model["device"] != device for model in rows_model):
                            raise RuntimeError(f"Сбой лаборатории {device}: {rows_model}")
                        counts["lab_" + device] += 1
                        counts["lab_concurrent"] += concurrent
                    except Exception as error:
                        failures.append(str(error))
                    index += 1

        with client(port) as api:
            collected = None
            try:
                wait(lambda: api.get("/api/settings").raise_for_status())
                checks = setup_checks(api, video, image)
                browser = Browser(gecko, work, port) if gecko else None
                for device in ("cpu", "cuda"):
                    models = api.post("/api/model-lab", params={"device": device}, content=image).raise_for_status().json()["models"]
                    assert all(model["device"] == device and not model.get("error") for model in models)
                started = monotonic()
                phase["name"] = "monitor"
                collected = threading.Thread(target=sample, args=(started,), daemon=True)
                collected.start()
                lab = threading.Thread(target=lab_client, daemon=True)
                lab.start()
                last_report = 0
                while monotonic()-started < seconds:
                    if browser and counts["monitor_cycles"] % 5 == 0:
                        phase["name"] = "browser"
                        browser.visit(clip)
                        counts["browser_tabs_opened_closed"] += 1
                    if overnight and counts["monitor_cycles"] % 10 == 0 and monotonic()-started < seconds-15:
                        phase["name"] = "idle_client"
                        lost = wait(lambda: start_replay(api, video, scenario="normal"))
                        wait(lambda: get_state(api, lost)["frame"])
                        missing_at = monotonic()
                        scratch = work / "studio/scratch"
                        wait(lambda: not list(scratch.glob("aerovision-fpv-*")), seconds=14)
                        abandoned.append((monotonic()-missing_at)*1000)
                        counts["sessions_released_without_client"] += 1
                    phase["name"] = "monitor"
                    if monotonic()-started >= seconds:
                        break
                    open_at = monotonic()
                    scenario = "normal" if overnight and counts["monitor_cycles"] % 8 == 0 else "mixed"
                    identity = wait(lambda: start_replay(api, video, scenario=scenario))
                    counts[f"{scenario}_cycles"] += 1
                    resume_ms = (monotonic()-open_at)*1000
                    counts["longest_start_ms"] = max(counts["longest_start_ms"], round(resume_ms))
                    counts["monitor_cycles"] += 1
                    finish_cycle = min(monotonic()+cycle, started+seconds)
                    after, index = -1, 0
                    states = set()
                    entry = get_state(api, identity)
                    while monotonic() < finish_cycle:
                        entry = get_state(api, identity, after, index)
                        states.add(entry["state"])
                        if entry["state"] in ("error", "ended"):
                            raise RuntimeError(f"Активная сессия прервалась: {entry['message']}")
                        after = entry["version"]
                        if frame := entry["frame"]:
                            counts["slow_client_skipped"] += frame["index"] - index - 1
                            counts["previews_received"] += 1
                            index = frame["index"]
                            if overnight:
                                video_rows.append({"seconds": monotonic()-started, "cycle": counts["monitor_cycles"],
                                                   "scenario": scenario, "preview_slots": entry["preview_slots"],
                                                   "pipeline_ms": frame["pipeline_ms"], **entry["metrics"]})
                        sleep(.17)
                    counts["cycles_with_recovery"] += {"waiting", "streaming"} <= states and entry["reconnects"] > 0
                    for metric in ("received", "invalid", "sequence_gaps", "freeze_events", "black_events"):
                        counts[f"last_poll_{metric}"] += entry["metrics"][metric] or 0
                    counts["source_packets_sampled"] += entry["metrics"]["received"]
                    stop_at = monotonic()
                    assert api.delete(f"/api/fpv/session/{identity}").raise_for_status().json()["stopped"]
                    stops.append((monotonic()-stop_at)*1000)
                    counts["monitor_stops"] += 1
                    elapsed = monotonic()-started
                    if elapsed-last_report >= 60 or elapsed >= seconds:
                        print(f"{elapsed:.0f} c · {counts['monitor_stops']} остановок · "
                              f"{counts['cycles_with_recovery']} восстановлений · {counts['lab_concurrent']} параллельных OCR",
                              flush=True)
                        last_report = elapsed
                duration = monotonic() - started
                done.set()
                lab.join(timeout=15)
                collected.join(timeout=6)
                phase["name"] = "idle"
                before = snapshot(started)
                sleep(12)
                after = snapshot(started)
                steady = [row for row in rows if row["seconds"] >= min(120, duration/4)] or rows
                quarter = max(1, len(steady)//4)
                def range_stats(key):
                    values = [row[key] for row in steady if row[key] is not None]
                    return dict(min=min(values), max=max(values), median=median(values),
                                first_quarter_median=median(values[:quarter]), last_quarter_median=median(values[-quarter:])) if values else None
                report = {"physical_fpv": "NOT RUN", "seconds": duration, "cycle_seconds": cycle,
                          "counts": dict(counts), "http_checks": checks, "errors": failures,
                          "steady_after_seconds": min(120, duration/4),
                          "steady": {key: range_stats(key) for key in ("rss_mib", "cpu_percent_of_one_core", "vram_mib", "threads", "fds")},
                          "after_stop": before, "after_idle": after}
                if overnight:
                    report["monitor"] = {"pipeline_ms": percentiles([row["pipeline_ms"] for row in video_rows]),
                                         "source_fps": {mode: percentiles([row["fps"] for row in video_rows
                                                                           if row["fps"] and row["scenario"] == mode])
                                                        for mode in ("normal", "mixed")},
                                         "preview_slots_max": max(row["preview_slots"] for row in video_rows),
                                         "explicit_stop_ms": percentiles(stops),
                                         "absent_client_release_ms": percentiles(abandoned),
                                         "absent_client_release_samples_ms": abandoned}
                    with (output / "monitor.csv").open("w", newline="") as file:
                        writer = csv.DictWriter(file, fieldnames=list(video_rows[0]), lineterminator="\n")
                        writer.writeheader()
                        writer.writerows(video_rows)
                (output / "stability.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
                if failures or counts["cycles_with_recovery"] == 0:
                    raise RuntimeError("Длительный прогон завершён с ошибками.")
                return report
            finally:
                done.set()
                if lab and lab.is_alive():
                    lab.join(timeout=15)
                if collected and collected.is_alive():
                    collected.join(timeout=6)
                if browser:
                    browser.close()
                server.terminate()
                server.wait(timeout=20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--cycle", type=float, default=45)
    parser.add_argument("--port", type=int, default=18861)
    parser.add_argument("--geckodriver", type=Path)
    parser.add_argument("--overnight", action="store_true")
    args = parser.parse_args()
    if args.seconds < 8 or args.cycle < 6:
        parser.error("Нужны минимум 8 секунд общего теста и 6 секунд на цикл.")
    print(json.dumps(run(args.output, args.seconds, args.port, args.geckodriver, args.cycle, overnight=args.overnight),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
