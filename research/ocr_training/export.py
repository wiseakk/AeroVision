"""Экспорт выбранного на валидации checkpoint и проверка численного совпадения."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from .adapter import tensor
from .data import PROTOCOL, digest, load_manifest, protocol, read_image, write_json

import onnx
import onnxruntime as ort
import torch

from .encoding import ALPHABET, HEIGHT, WIDTH, decode_logits
from .network import CompactOCR


def export(cards: Path, checkpoint: Path, output: Path, *, phase_seconds: dict[str, float] | None = None) -> None:
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    settings = protocol()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    signature = state["signature"]
    if (signature["stage"] != "full" or signature["protocol_sha256"] != digest(PROTOCOL)
            or signature["manifests"]["val"] != digest(cards / "val" / "manifest.json")):
        raise ValueError("Экспорт требует лучший полный checkpoint и его исходную валидацию.")
    architecture = signature["architecture"]
    model = CompactOCR(architecture)
    model.load_state_dict(state["model"])
    model.eval()
    example = torch.zeros((2, 1, HEIGHT, WIDTH), dtype=torch.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    validation = load_manifest(cards, "val")
    threshold = settings["recognition_threshold"]

    with TemporaryDirectory(prefix="ocr-export-", dir=output.parent) as directory:
        path = Path(directory) / "candidate.onnx"
        started = perf_counter()
        if architecture == "gru":
            # Трассировка GRU как рекуррентного ONNX-оператора.
            example = example[:1]
            torch.onnx.export(model, example, path, input_names=["image"], output_names=["logits"],
                              opset_version=18, dynamo=False,
                              dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
            mode = "legacy_gru"
        else:
            torch.onnx.export(model, example, path, input_names=["image"], output_names=["logits"],
                              opset_version=18, dynamo=True, external_data=False,
                              dynamic_shapes={"image": {0: torch.export.Dim("batch", min=1, max=128)}})
            mode = "dynamo"
        if phase_seconds is not None:
            phase_seconds["onnx_graph_export"] = perf_counter() - started
        started = perf_counter()
        onnx.checker.check_model(str(path))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        runtime = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        largest = 0.0
        count = 0
        entries = validation["samples"]
        # Первый кадр отдельно проверяет обычный режим batch=1. Остальные проверяют динамический batch.
        parts = [entries[:1], *[entries[i:i+31] for i in range(1, len(entries), 31)]]
        for part in parts:
            images = np.stack([tensor(read_image(cards / "val", item)) for item in part])
            with torch.inference_mode():
                expected = model(torch.from_numpy(images)).numpy()
            actual = runtime.run(["logits"], {"image": images})[0]
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
            largest = max(largest, float(np.max(np.abs(expected-actual))))
            for old, new in zip(expected, actual, strict=True):
                left, right = decode_logits(old, threshold), decode_logits(new, threshold)
                if (left.raw, left.accepted, left.reason) != (right.raw, right.accepted, right.reason):
                    raise ValueError("Решения PyTorch и ONNX расходятся на валидации.")
                count += 1
        if phase_seconds is not None:
            phase_seconds["onnx_check_and_parity"] = perf_counter() - started
        path.replace(output)

    metadata = {"onnx_sha256": digest(output), "checkpoint_sha256": digest(checkpoint),
                "bytes": output.stat().st_size, "architecture": architecture, "opset": 18,
                "exporter": mode, "parameters": model.parameter_count(), "alphabet": ALPHABET,
                "shape": [1, HEIGHT, WIDTH], "verification": {"split": "val",
                    "manifest_sha256": signature["manifests"]["val"], "samples": count,
                    "max_abs_logit_difference": largest, "decisions_equal": count},
                "signature": signature, "selected_epoch": state["selection"]["epoch"],
                "training_environment": state["environment"]}
    write_json(output.with_suffix(".json"), metadata)
    print(f"{output} · {count} совпавших решений · max |Δ logit|={largest:.2g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cards", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".onnx":
        parser.error("Укажите расширение .onnx.")
    export(args.cards, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
