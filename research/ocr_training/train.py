"""Ограниченный по эпохам GPU-прогон OCR с возобновлением с checkpoint."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import math
import os
from time import perf_counter

import cv2
import numpy as np

from .data import PROTOCOL, digest, load_manifest, protocol, read_image, write_json

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn

from research.ocr.metrics import summarize
from .encoding import ENCODE, decode_probabilities, image_to_uint8
from .network import ARCHITECTURES, CompactOCR


MIB = 1024**2


@dataclass
class Fold:
    images: torch.Tensor
    targets: torch.Tensor
    lengths: torch.Tensor
    texts: list[str | None]


def load_fold(root: Path, split: str, device: torch.device) -> Fold:
    manifest = load_manifest(root, split)
    folder = root / split
    texts = []
    images = []
    targets = np.zeros((len(manifest["samples"]), 9), dtype=np.int64)
    for index, item in enumerate(manifest["samples"]):
        images.append(image_to_uint8(read_image(folder, item)))
        text = item["text"]
        texts.append(text)
        if text:
            targets[index, :len(text)] = [ENCODE[character] for character in text]
    lengths = torch.tensor([len(text) if text else 0 for text in texts], dtype=torch.long)
    return Fold(torch.from_numpy(np.stack(images)).to(device), torch.from_numpy(targets).to(device), lengths, texts)


def normalized_ctc(logits: torch.Tensor, targets: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    steps = logits.shape[1]
    inputs = torch.full((len(lengths),), steps, dtype=torch.long)
    path = logits.float().log_softmax(dim=-1).transpose(0, 1).contiguous()
    losses = nn.functional.ctc_loss(path, targets, inputs, lengths, blank=0, reduction="none")
    weights = torch.where(lengths > 0, lengths, steps).to(losses.device)
    return (losses / weights).mean()


def train_epoch(model: CompactOCR, fold: Fold, optimizer, batch_size: int, seed: int) -> float:
    model.train()
    device = fold.images.device
    loss_sum = torch.zeros((), device=device)
    order = torch.randperm(len(fold.texts), generator=torch.Generator().manual_seed(seed))
    for batch in order.split(batch_size):
        indices = batch.to(device)
        images = fold.images.index_select(0, indices).float().div_(127.5).sub_(1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(images)
        loss = normalized_ctc(logits, fold.targets.index_select(0, indices), fold.lengths[batch])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        loss_sum += loss.detach() * len(batch)
    return float(loss_sum.item() / len(fold.texts))


@torch.inference_mode()
def validate(model: CompactOCR, fold: Fold, batch_size: int, threshold: float) -> dict:
    model.eval()
    total_loss = 0.0
    predictions = []
    for left in range(0, len(fold.texts), batch_size):
        right = min(left + batch_size, len(fold.texts))
        images = fold.images[left:right].float().div_(127.5).sub_(1)
        logits = model(images)
        loss = normalized_ctc(logits, fold.targets[left:right], fold.lengths[left:right])
        total_loss += loss.item() * (right-left)
        for text, probabilities in zip(fold.texts[left:right], logits.float().softmax(dim=-1).cpu().numpy(), strict=True):
            answer = decode_probabilities(probabilities, threshold)
            predictions.append({"reference": text, "raw": answer.raw, "accepted": answer.accepted})
    scores, _ = summarize(predictions)
    selection = scores["raw_cer"] + scores["wrong_rate"] + scores["false_read_rate"]
    return {"loss": total_loss / len(fold.texts), **scores, "selection": selection}


def save_checkpoint(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def run(root: Path, output: Path, stage: str, architecture: str, until: int | None,
        resume: bool, planned_epochs: int | None = None) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Обучение требует доступной CUDA. PyTorch не видит GPU.")
    torch.manual_seed(protocol()[stage]["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = torch.device("cuda")
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "last.pt"
    if latest.exists() and not resume:
        raise ValueError(f"Найден {latest}. Укажите --resume или новый каталог.")
    if resume and not latest.exists():
        raise ValueError(f"Нет checkpoint для продолжения: {latest}.")

    settings = protocol()
    configuration = dict(settings[stage])
    if planned_epochs is not None:
        configuration["epochs"] = planned_epochs
    epochs = configuration["epochs"]
    if epochs <= 0:
        raise ValueError("Плановое число эпох должно быть положительным.")
    stop = epochs if until is None else until
    if not 1 <= stop <= epochs:
        raise ValueError(f"--until должен быть от 1 до {epochs}.")
    names = ("pilot_train", "pilot_val") if stage == "pilot" else ("train", "val")
    signature = {"stage": stage, "architecture": architecture, "protocol_sha256": digest(PROTOCOL),
                 "manifests": {name: digest(root / name / "manifest.json") for name in names},
                 "configuration": configuration}
    print(f"{stage} {architecture} · {torch.cuda.get_device_name(device)} · torch {torch.__version__}", flush=True)

    model = CompactOCR(architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=configuration["learning_rate"],
                                  weight_decay=configuration["weight_decay"], fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00015)
    history = []
    best = None
    if resume:
        state = torch.load(latest, map_location=device, weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Checkpoint, конфигурация и манифесты относятся к разным прогонам.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        history = state["history"]
        best = state["best"]
    if stop <= len(history):
        raise ValueError("Запрошенная эпоха уже обучена.")
    training, validation = (load_fold(root, name, device) for name in names)
    environment = {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                   "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(device),
                   "device": str(device), "amp": "bf16", "parameters": model.parameter_count()}

    for index in range(len(history), stop):
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        training_loss = train_epoch(model, training, optimizer, configuration["batch_size"], configuration["seed"]+index)
        scores = validate(model, validation, configuration["batch_size"], settings["recognition_threshold"])
        if not math.isfinite(training_loss) or not math.isfinite(scores["loss"]):
            raise RuntimeError("Loss перестал быть конечным. Сохранён предыдущий checkpoint.")
        entry = {"epoch": index+1, "train_loss": training_loss, "validation": scores,
                 "learning_rate": schedule.get_last_lr()[0], "seconds": perf_counter()-started,
                 "allocated_mib": torch.cuda.max_memory_allocated(device)/MIB,
                 "reserved_mib": torch.cuda.max_memory_reserved(device)/MIB}
        history.append(entry)
        schedule.step()
        ranking = (scores["selection"], -scores["exact"], scores["loss"])
        improved = best is None or ranking < tuple(best["score"])
        if improved:
            best = {"epoch": index+1, "score": list(ranking)}
            save_checkpoint(output / "best.pt", {"signature": signature, "model": model.state_dict(),
                                                 "selection": best, "environment": environment})
        state = {"signature": signature, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": schedule.state_dict(), "history": history, "best": best, "environment": environment}
        save_checkpoint(latest, state)
        write_json(output / "history.json", {"signature": signature, "history": history,
                                               "best": best, "environment": environment})
        print(f"epoch {index+1:02d}/{epochs} loss {training_loss:.4f}/{scores['loss']:.4f} "
              f"CER {scores['raw_cer']:.2%} exact {scores['exact_rate']:.2%} "
              f"FP {scores['false_read']}/{scores['negative']} "
              f"{entry['allocated_mib']:.0f} MiB {entry['seconds']:.1f} с", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cards", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("pilot", "full"), required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--epochs", type=int, help="Длина полного плана обучения и расписания LR.")
    parser.add_argument("--until", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.cards, args.output, args.stage, args.architecture, args.until, args.resume, args.epochs)


if __name__ == "__main__":
    main()
