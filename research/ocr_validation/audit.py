"""Проверка артефактов 0.4 и отдельные замеры без изменения исходных весов."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import torch

from aerovision.config import ROOT
from research.ocr.evaluate import to_csv
from research.ocr_training.data import PROTOCOL, digest, generate, read_image, write_json
from research.ocr_training.data import protocol as training_protocol
from research.ocr_training.export import export
from research.ocr_training.network import CompactOCR
from research.ocr_training.train import Fold, load_fold, save_checkpoint, train_epoch, validate
from .corpus import HISTORY, OLD_CARDS, all_disjoint, previous_manifests, protocol


RUN = ROOT / "exports/ocr-training"


def check_state(cards: Path, run: Path, manifests: dict) -> tuple[dict, dict, dict]:
    directory = run / "full-gru"
    best_path = directory / "best.pt"
    best = torch.load(best_path, weights_only=True, map_location="cpu")
    last = torch.load(directory / "last.pt", weights_only=True, map_location="cpu")
    log = json.loads((directory / "history.json").read_bytes())
    meta = json.loads((run / "compact-ocr.json").read_bytes())
    plan = protocol()
    full = plan["training"]["full"]
    signature = {"stage": "full", "architecture": full["architecture"], "protocol_sha256": digest(PROTOCOL),
                 "manifests": {name: digest(cards / name / "manifest.json") for name in ("train", "val")},
                 "configuration": training_protocol()["full"] | {"epochs": full["epochs"]}}
    if any(item["signature"] != signature for item in (best, last, log, meta)):
        raise ValueError("Подписи конфигураций 0.4 расходятся.")
    if (log["history"] != last["history"] or best["environment"] != last["environment"]
            or log["environment"] != last["environment"] or meta["training_environment"] != last["environment"]):
        raise ValueError("Журнал и checkpoints относятся к разным прогонам.")
    history = log["history"]
    if [row["epoch"] for row in history] != list(range(1, full["epochs"] + 1)):
        raise ValueError("В журнале пропущены эпохи.")

    def ranking(row):
        scores = row["validation"]
        return scores["selection"], -scores["exact"], scores["loss"]

    selected = min(history, key=ranking)
    expected = {"epoch": selected["epoch"], "score": list(ranking(selected))}
    if (expected != last["best"] or expected != best["selection"] or expected != log["best"]
            or selected["epoch"] != meta["selected_epoch"] or selected["epoch"] != full["selected_epoch"]):
        raise ValueError("Опубликованный checkpoint не соответствует критерию выбора.")
    if (meta["checkpoint_sha256"] != digest(best_path) or meta["onnx_sha256"] != digest(run / "compact-ocr.onnx")
            or meta["onnx_sha256"] != plan["export_sha256"]):
        raise ValueError("Контрольные суммы checkpoint и ONNX расходятся.")

    examples = len(manifests["train"]["samples"])
    batch = signature["configuration"]["batch_size"]
    steps_per_epoch = math.ceil(examples / batch)
    observed = {int(parameter["step"].item()) for parameter in last["optimizer"]["state"].values()}
    expected_steps = steps_per_epoch * full["epochs"]
    if observed != {expected_steps} or last["scheduler"]["last_epoch"] != full["epochs"]:
        raise ValueError("AdamW или расписание содержат неожиданное число шагов.")
    for name, stage, plan_name in (("pilot-gru", "pilot", "pilot"), ("pilot-temporal", "pilot", "pilot"),
                                   ("pilot40-gru", "pilot", "extended_pilot"),
                                   ("pilot40-temporal", "pilot", "extended_pilot")):
        path = run / name / "history.json"
        if not path.is_file():
            raise ValueError(f"Нет журнала пилота {name}.")
        pilot = json.loads(path.read_bytes())
        target = training_protocol()[stage] | {"epochs": plan["training"][plan_name]["epochs"]}
        pilot_expected = {"stage": stage, "architecture": name.rsplit("-", 1)[1],
                          "protocol_sha256": signature["protocol_sha256"], "configuration": target,
                          "manifests": {split: digest(cards / split / "manifest.json")
                                        for split in ("pilot_train", "pilot_val")}}
        if (pilot["signature"] != pilot_expected
                or [row["epoch"] for row in pilot["history"]] != list(range(1, target["epochs"] + 1))):
            raise ValueError(f"Конфигурация пилота {name} расходится с журналом.")
    result = {"training_images": examples, "positive": sum(bool(item["text"]) for item in manifests["train"]["samples"]),
              "batch_size": batch, "steps_per_epoch": steps_per_epoch, "optimizer_steps": observed.pop(),
              "steps_at_best_inferred": selected["epoch"] * steps_per_epoch, "last_scheduler_epoch": full["epochs"],
              "checkpoints": {"best_sha256": digest(best_path), "last_sha256": digest(directory / "last.pt")},
              "signature": signature, "selected": selected, "environment": log["environment"],
              "historical_epoch_seconds_sum": sum(row["seconds"] for row in history)}
    return result, best, last


def replay(cards: Path, history: Path, run: Path, output: Path, best: dict, last: dict) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("Для раздельных измерений нужна CUDA.")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    times = {}

    def time_call(name, function, sync=False):
        if sync:
            torch.cuda.synchronize(device)
        started = perf_counter()
        result = function()
        if sync:
            torch.cuda.synchronize(device)
        times[name] = perf_counter() - started
        return result

    with TemporaryDirectory(prefix="ocr-audit-", dir=output) as scratch:
        temp = Path(scratch)
        for name in ("pilot_train", "pilot_val"):
            (temp / name).symlink_to((cards / name).resolve(), target_is_directory=True)
        time_call("render_fit_png_and_manifests", lambda: generate(temp, history, "fit", 8))
        for name in ("train", "val"):
            if digest(temp / name / "manifest.json") != digest(cards / name / "manifest.json"):
                raise ValueError("Повторный рендер не совпал.")
        host = time_call("cpu_decode_resize_and_stack",
                         lambda: [load_fold(cards, name, torch.device("cpu")) for name in ("train", "val")])
        torch.empty(1, device=device)
        training, validation = time_call("upload_train_and_val_to_vram",
                                         lambda: [Fold(fold.images.to(device), fold.targets.to(device),
                                                       fold.lengths, fold.texts) for fold in host], sync=True)

        config = last["signature"]["configuration"]
        threshold = training_protocol()["recognition_threshold"]
        model = CompactOCR("gru").to(device)
        model.load_state_dict(best["model"])
        checked = time_call("validate_best_fp32", lambda: validate(model, validation, config["batch_size"], threshold),
                            sync=True)
        model.load_state_dict(last["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                      weight_decay=config["weight_decay"], fused=True)
        optimizer.load_state_dict(last["optimizer"])
        time_call("one_scratch_train_epoch_bf16",
                  lambda: train_epoch(model, training, optimizer, config["batch_size"], config["seed"] + config["epochs"]),
                  sync=True)
        time_call("write_one_last_checkpoint",
                  lambda: save_checkpoint(temp / "last.pt", last | {"model": model.state_dict(),
                                                                   "optimizer": optimizer.state_dict()}), sync=True)

        pth = temp / "compact-ocr.onnx"
        time_call("export_and_verify_onnx",
                  lambda: export(cards, run / "full-gru/best.pt", pth, phase_seconds=times))
        meta = json.loads(pth.with_suffix(".json").read_bytes())
        return {"seconds": times, "best_validation_replay": checked, "export_replay": meta["verification"],
                "onnx_bytes_identical": meta["onnx_sha256"] == digest(run / "compact-ocr.onnx"),
                "gpu": torch.cuda.get_device_name(device)}


def run_audit(cards: Path, history: Path, run: Path, output: Path, old_digital: Path) -> None:
    manifests = previous_manifests(cards, history)
    all_disjoint(manifests, history)
    files = 0
    for name, manifest in manifests.items():
        folder = (history if name in ("dev", "final") else cards) / name
        for item in manifest["samples"]:
            read_image(folder, item)
            files += 1
    # Цифровые сцены 0.2 имеют другой формат манифеста.
    older = json.loads((old_digital / "manifest.json").read_bytes())
    old_hashes = {digest(old_digital / item["image"]) for item in older["samples"]}
    if (not older["samples"] or len(old_hashes) != len(older["samples"])
            or old_hashes != {item["sha256"] for item in older["samples"]}):
        raise ValueError("Набор цифровых сцен 0.2 неполон.")
    if old_hashes & {item["sha256"] for manifest in manifests.values() for item in manifest["samples"]}:
        raise ValueError("Найден общий PNG с цифровым набором 0.2.")

    result, best, last = check_state(cards, run, manifests)
    output.mkdir(parents=True, exist_ok=True)
    measured = replay(cards, history, run, output, best, last)
    observed = measured["best_validation_replay"]
    expected = result["selected"]["validation"]
    if any(observed[key] != expected[key] for key in ("exact", "wrong", "refused", "false_read", "raw_errors")):
        raise ValueError("Повторный инференс выбранного checkpoint расходится с журналом.")
    if not math.isclose(observed["loss"], expected["loss"], abs_tol=1e-5):
        raise ValueError("Повторный validation loss расходится с журналом.")
    result |= {"verified_image_files": files, "digital_02_images_checked_for_overlap": len(old_hashes),
               "splits": {name: len(m["samples"]) for name, m in manifests.items()}, "observed_replay": measured,
               "historical_per_phase_seconds": None}
    write_json(output / "audit.json", result)
    to_csv(output / "timings.csv", [{"phase": name, "seconds": seconds, "source": "isolated_replay"}
                                   for name, seconds in measured["seconds"].items()] +
           [{"phase": "all_64_train_and_validation_epochs", "seconds": result["historical_epoch_seconds_sum"],
             "source": "historical_0.4"}])
    print(f"{result['training_images']} обучающих PNG, {result['optimizer_steps']} шагов AdamW.")
    print(json.dumps(measured["seconds"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cards", type=Path, default=OLD_CARDS)
    parser.add_argument("--history", type=Path, default=HISTORY)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--old-digital", type=Path, default=ROOT / "exports/reliability-digital")
    args = parser.parse_args()
    run_audit(args.cards, args.history, args.run, args.output, args.old_digital)


if __name__ == "__main__":
    main()
