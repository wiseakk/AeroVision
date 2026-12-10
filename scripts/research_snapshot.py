"""Публичная сводка из версионируемых отчётов AeroVision."""

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("model", "positive", "negative", "raw_cer", "accepted_cer", "raw_exact", "exact", "wrong", "refused",
          "false_read", "latency_p50_ms", "latency_p95_ms", "ram_peak_mib", "vram_peak_mib")


def records(path: Path):
    with path.open(newline="") as file:
        yield from csv.DictReader(file)


def numeric(value):
    if not value:
        return None
    return float(value) if any(character in value for character in ".eE") else int(value)


def readings(rows):
    return [{key: row.get(key) if key == "model" else numeric(row.get(key)) for key in FIELDS} |
            {"device": row.get("device", "cpu")} for row in rows]


def snapshot(root: Path = ROOT):
    docs = root / "docs"
    figures = docs / "figures"
    validity = docs / "validation"

    def read(name):
        return json.loads((validity / name).read_bytes())

    training = list(records(figures / "ocr-training-summary.csv"))
    prior = list(records(figures / "ocr-research-summary.csv"))
    descriptions = {
        "test": "0.4 · новая закрытая синтетика",
        "unseen": "0.4 · шрифты вне обучения",
        "historical_final": "0.4 · повтор Final 0.3",
    }
    original = readings(row for row in prior if row["filter"] == "raw")
    historical_custom = readings(row for row in training if row["split"] == "historical_final"
                                 and row["device"] == "cpu" and row["model"] == "custom")
    groups = [
        {"id": "final_combined", "description": "Общий Final 0.3 · готовые модели из 0.3, CNN + BiGRU из повтора 0.4",
         "source": "docs/OCR_TRAINING.md",
         "rows": [row | {"revision": "0.3"} for row in original]
         + [row | {"revision": "0.4"} for row in historical_custom]},
        {"id": "final03", "description": "0.3 · Final, 240 положительных и 96 отрицательных карточек",
         "source": "docs/OCR_RESEARCH.md", "rows": original},
    ]
    groups.extend({"id": key, "description": description, "source": "docs/OCR_TRAINING.md",
                   "rows": readings(row for row in training if row["split"] == key and row["filter"] == "raw")}
                  for key, description in descriptions.items())
    stability = [{"revision": "0.6", **read("fpv-stability.json")},
                 {"revision": "0.6.1", **read("stability-audit-061.json")}]
    if (validity / "nightly-stability.json").is_file():
        stability.append({"revision": "0.7", **read("nightly-stability.json")})
    calibration = read("calibration-results.json")
    return {"schema": 1, "physical": read("physical-status.json")["status"], "groups": groups,
            "model_artifacts": read("ocr-model-artifacts.json"),
            "epochs": [{"epoch": int(row["epoch"]), "cer": float(row["cer"]),
                        "validation_loss": float(row["validation_loss"])}
                       for row in records(figures / "ocr-training-epochs.csv")],
            "calibration": [row for row in calibration["summary"] if row["scope"] == "all"],
            "stability": stability,
            "history": [
                {"version": "0.1", "title": "Симулятор и OCR", "source": "docs/EXPERIMENTS.md"},
                {"version": "0.2", "title": "Диагностика вырезок и отказов", "source": "docs/EXPERIMENTS.md"},
                {"version": "0.3", "title": "Сравнение готовых OCR", "source": "docs/OCR_RESEARCH.md"},
                {"version": "0.4", "title": "Обучение компактной OCR", "source": "docs/OCR_TRAINING.md"},
                {"version": "0.5", "title": "Калибровка достоверности", "source": "docs/OCR_VALIDATION.md"},
                {"version": "0.6", "title": "FPV-монитор", "source": "docs/FPV_FIRST_RUN.md"},
                {"version": "0.6.1", "title": "Аудит стабильности", "source": "docs/STABILITY_AUDIT.md"},
                {"version": "0.7", "title": "Исследовательский раздел Studio", "source": "docs/NIGHTLY_PROGRESS.md"},
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "docs/validation/research-center.json")
    path = parser.parse_args().output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
