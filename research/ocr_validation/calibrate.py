"""Оценка уверенности и исследовательская калибровка принятых OCR-строк."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from aerovision.config import ROOT
from aerovision.recognition import normalized
from research.ocr.assets import validate_assets
from research.ocr.evaluate import to_csv
from research.ocr.metrics import edits, summarize
from research.ocr_training.adapter import CompactONNX
from research.ocr_training.data import digest, load_manifest, protocol as training_protocol, read_image, write_json
from research.ocr_training.evaluate import MODELS, PaddleControl, interval
from .corpus import HISTORY, OLD_CARDS, PROTOCOL, all_disjoint, previous_manifests, protocol, read_split


DEFAULT_ONNX = ROOT / "exports/ocr-training/compact-ocr.onnx"
DEFAULT_MODELS = ROOT / "models"


def frozen_engines(onnx: Path, models: Path, device: str) -> tuple[dict, dict]:
    meta = json.loads(onnx.with_suffix(".json").read_bytes())
    onnx_hash = digest(onnx)
    if onnx_hash != meta["onnx_sha256"] or onnx_hash != protocol()["export_sha256"]:
        raise ValueError("Исследование требует замороженный ONNX версии 0.4.")
    weights, dictionary = validate_assets(models, "ppocr")
    threshold = training_protocol()["recognition_threshold"]
    engines = {"ppocr": PaddleControl(models, device, threshold), "custom": CompactONNX(onnx, device, threshold)}
    if any(engine.device != device for engine in engines.values()):
        raise RuntimeError(f"Фактическое устройство инференса отличается от запрошенного {device}.")
    hashes = {"custom_onnx_sha256": onnx_hash, "ppocr_onnx_sha256": digest(weights),
              "ppocr_dictionary_sha256": digest(dictionary)}
    return engines, hashes


def collect(engines: dict, folder: Path, manifest: dict) -> dict:
    answers = {name: [] for name in engines}
    for item in manifest["samples"]:
        image = read_image(folder, item)
        for name, engine in engines.items():
            answer = asdict(engine.read(image))
            answers[name].append({"id": item["id"], "font": item["font"], "reference": item["text"], **answer})
    return answers


def accepted_values(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    accepted = [item for item in rows if item["accepted"] is not None]
    score = np.asarray([item["score"] for item in accepted], dtype=np.float64)
    correct = np.asarray([item["accepted"] == item["reference"] for item in accepted], dtype=np.float64)
    if not np.all(np.isfinite(score) & (score >= 0) & (score <= 1)):
        raise ValueError("Оценка уверенности вне [0, 1].")
    return score, correct


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0., -z))


def fit_logistic(score: np.ndarray, correct: np.ndarray, penalty: float) -> dict:
    if len(np.unique(correct)) != 2 or penalty <= 0:
        raise ValueError("Для калибровки нужны и правильные, и неправильные принятые строки.")
    mean = correct.mean()
    intercept = np.log(mean / (1 - mean))
    feature = score - .5
    if np.mean(feature * (mean - correct)) >= 0:
        return {"intercept": float(intercept), "slope": 0.0}

    def objective(weights):
        logits = design @ weights
        return float(np.mean(np.logaddexp(0., logits) - correct * logits) + penalty * weights[1] ** 2 / 2)

    design = np.column_stack((np.ones_like(feature), feature))
    weights = np.array([intercept, 0.])
    for _ in range(60):
        predictions = sigmoid(design @ weights)
        gradient = design.T @ (predictions - correct) / len(score) + [0., penalty * weights[1]]
        if np.max(np.abs(gradient)) < 1e-10:
            return {"intercept": float(weights[0]), "slope": float(weights[1])}
        curvature = predictions * (1 - predictions)
        hessian = (design.T * curvature) @ design / len(score) + np.diag([0., penalty])
        direction = np.linalg.solve(hessian, gradient)
        original = objective(weights)
        for backtrack in range(40):
            candidate = weights - direction / (2 ** backtrack)
            if candidate[1] >= 0 and objective(candidate) <= original:
                weights = candidate
                break
        else:
            break
    raise RuntimeError("Оптимизация калибровки не сошлась.")


def reliability(values: np.ndarray, correct: np.ndarray, bins: int) -> tuple[dict, list[dict]]:
    if len(values) == 0:
        return {"ece": None, "brier": None, "accepted_accuracy": None}, []
    slots = np.minimum((values * bins).astype(int), bins - 1)
    report = []
    for index in range(bins):
        selected = slots == index
        count = int(selected.sum())
        if count:
            successes = int(correct[selected].sum())
            low, high = interval(successes, count)
            report.append({"bin_low": index / bins, "bin_high": (index + 1) / bins, "count": count,
                           "mean_score": float(values[selected].mean()), "accuracy": successes / count,
                           "ci_low": low, "ci_high": high})
    ece = sum(row["count"] * abs(row["mean_score"] - row["accuracy"]) for row in report) / len(values)
    return {"ece": ece, "brier": float(np.mean((values - correct) ** 2)),
            "accepted_accuracy": float(correct.mean())}, report


def risk_coverage(score: np.ndarray, correct: np.ndarray, cards: int) -> list[dict]:
    if len(score) == 0:
        return []
    order = np.argsort(-score, kind="stable")
    ranked = score[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    errors = np.cumsum(1 - correct[order])
    return [{"threshold": float(ranked[end]), "accepted": int(end + 1), "coverage": float((end + 1) / cards),
             "risk": float(errors[end] / (end + 1))} for end in ends]


def evaluate_group(rows: list[dict], parameters: dict, plan: dict) -> dict:
    score, correct = accepted_values(rows)
    mapped = sigmoid(parameters["intercept"] + parameters["slope"] * (score - .5))
    scores = {"raw": score, "calibrated": mapped}
    base, _ = summarize(rows)
    summary, bins, distribution, high, histogram = [], [], [], [], []
    for mode, values in scores.items():
        stats, rows_bins = reliability(values, correct, plan["bins"])
        summary.append({"mode": mode, "cards": len(rows), "accepted": len(score), "coverage": len(score) / len(rows),
                        **base, **stats})
        bins.extend({"mode": mode, **row} for row in rows_bins)
        for label, outcome in (("correct", 1), ("incorrect", 0)):
            selected = values[correct == outcome]
            p10, p50, p90 = np.percentile(selected, [10, 50, 90]).tolist() if len(selected) else (None,) * 3
            distribution.append({"mode": mode, "outcome": label, "count": len(selected),
                                 "p10": p10, "p50": p50, "p90": p90})
            counts, edges = np.histogram(selected, bins=np.linspace(0, 1, 21))
            histogram.extend({"mode": mode, "outcome": label, "bin_low": left, "bin_high": right, "count": int(count)}
                             for count, left, right in zip(counts, edges[:-1], edges[1:], strict=True))
        selected = values >= plan["high_confidence_diagnostic"]
        high.append({"mode": mode, "threshold_diagnostic": plan["high_confidence_diagnostic"],
                     "count": int(selected.sum()), "incorrect": int((1 - correct[selected]).sum())})
    return {"summary": summary, "reliability": bins, "distribution": distribution, "histogram": histogram,
            "high_scores": high, "risk_coverage": risk_coverage(score, correct, len(rows))}


def recheck_04(engines: dict, cards: Path, saved: Path) -> list[dict]:
    split = "test"
    previous = json.loads(saved.read_bytes())
    if previous["manifests"][split] != digest(cards / split / "manifest.json"):
        raise ValueError("Архив результатов 0.4 относится к другому манифесту.")
    replay = collect(engines, cards / split, load_manifest(cards, split))
    rows = []
    for name in MODELS:
        expected = next(item["samples"] for item in previous["predictions"]
                        if (item["model"], item["split"], item["device"]) == (name, split, "cpu"))
        old = {item["id"]: item for item in expected}
        fields = ("raw", "accepted", "reason")
        same = sum(all(row[field] == old[row["id"]][field] for field in fields) for row in replay[name])
        diff = max(abs(row["score"] - old[row["id"]]["score"]) for row in replay[name])
        if same != len(expected) or len(expected) != len(replay[name]) or diff > 1e-6:
            raise ValueError(f"{name}: повторный CPU-инференс 0.4 расходится с архивом.")
        rows.append({"model": name, "split": split, "cpu_decisions_equal": same,
                     "samples": len(expected), "max_abs_score_difference": diff})
    return rows


def diagnostics(predictions: dict, coverage: list[dict], evaluation: list[str]) -> list[dict]:
    findings = []
    for split in evaluation:
        for model, rows in predictions[split].items():
            errors = Counter(change for row in rows if row["reference"] and row["accepted"] is not None
                             for change in edits(row["reference"], normalized(row["raw"])))
            limit = [row for row in coverage if (row["split"], row["model"], row["scope"]) == (split, model, "all")
                     and row["coverage"] <= .30]
            findings.append({"split": split, "model": model,
                             "coverage_up_to_30_percent_descriptive": limit[-1] if limit else None,
                             "top_edits_in_accepted_positive_strings": [[*edit, count]
                                                                       for edit, count in errors.most_common(5)]})
    return findings


def run(root: Path, cards: Path, history: Path, onnx: Path, models: Path, output: Path, previous: Path) -> None:
    plan = protocol()["calibration"]
    cv2.setNumThreads(2)
    manifests = {split: read_split(root, split) for split in plan["splits"]}
    all_disjoint(previous_manifests(cards, history) | manifests, history)
    engines, assets = frozen_engines(onnx, models, plan["device"])
    output.mkdir(parents=True, exist_ok=True)

    fit = plan["fit"]
    fit_rows = collect(engines, root / fit, manifests[fit])
    parameters = {name: fit_logistic(*accepted_values(fit_rows[name]), plan["regularization"]) for name in MODELS}
    write_json(output / "parameters.json", {"fit_split": fit, "fit_sha256": digest(root / fit / "manifest.json"),
                                            "parameters": parameters, "protocol_sha256": digest(PROTOCOL), **assets})

    predictions = {fit: fit_rows}
    exports = {key: [] for key in ("summary", "reliability", "distribution", "histogram", "high_scores", "risk_coverage")}
    for split in plan["evaluation"]:
        predictions[split] = collect(engines, root / split, manifests[split])
        for name, rows in predictions[split].items():
            scopes = {"all": rows}
            if split == "cal-unseen":
                scopes.update({font: [row for row in rows if row["font"] == font]
                               for font in sorted({row["font"] for row in rows})})
            for scope, subset in scopes.items():
                findings = evaluate_group(subset, parameters[name], plan)
                for key, items in findings.items():
                    exports[key].extend({"split": split, "model": name, "scope": scope, **item} for item in items)
    write_json(output / "predictions.json", predictions)
    report = {"fit_sha256": digest(root / fit / "manifest.json"), "parameters": parameters, "assets": assets,
              "environment": {"device": plan["device"], "onnxruntime": ort.__version__, "opencv": cv2.__version__},
              "archived_cpu_replay": recheck_04(engines, cards, previous),
              "manifests": {split: digest(root / split / "manifest.json") for split in manifests},
              "diagnostics": diagnostics(predictions, exports["risk_coverage"], plan["evaluation"]), **exports}
    write_json(output / "report.json", report)
    omit = {"reliability", "histogram", "risk_coverage"}
    write_json(output / "results.json", {key: value for key, value in report.items() if key not in omit})
    for name, items in exports.items():
        if items:
            to_csv(output / f"{name}.csv", items)
    for row in exports["summary"]:
        if row["scope"] == "all":
            print(row["split"], row["model"], row["mode"], f'{row["accepted"]}/{row["cards"]}',
                  f'ECE={row["ece"]:.4f} Brier={row["brier"]:.4f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cards", type=Path, default=OLD_CARDS)
    parser.add_argument("--history", type=Path, default=HISTORY)
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--previous", type=Path, default=ROOT / "exports/ocr-training/evaluation/report.json")
    args = parser.parse_args()
    run(args.corpus, args.cards, args.history, args.onnx, args.models, args.output, args.previous)


if __name__ == "__main__":
    main()
