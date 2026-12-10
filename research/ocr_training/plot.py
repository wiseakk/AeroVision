"""Графики обучения и лабораторной проверки OCR 0.4."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


MODELS = {"ppocr": "PP-OCRv5 eslav", "custom": "Компактная OCR"}
COLORS = {"ppocr": "#325d9d", "custom": "#0b8076"}
SPLITS = {"test": "Новый тест", "unseen": "Новые шрифты", "historical_final": "Final 0.3"}
SIZES = {"small": "96–122", "medium": "148–184", "large": "230–287"}


def save(fig, root: Path, stem: str, pdf: Path | None) -> None:
    fig.savefig(root / f"{stem}.png", dpi=210, facecolor="white", metadata={"Title": stem})
    if pdf is not None:
        fig.savefig(pdf / f"{stem}.pdf", facecolor="white", metadata={"Title": stem})


def training(plt, record: dict, root: Path, pdf: Path | None) -> None:
    history = record["history"]
    epochs = [point["epoch"] for point in history]
    selected = record["best"]["epoch"]
    fig, grid = plt.subplots(2, 2, figsize=(11, 7.3), layout="constrained")
    fig.suptitle("Обучение компактной OCR на RTX 4070", fontsize=16, fontweight="semibold")
    ax = grid[0, 0]
    ax.plot(epochs, [point["train_loss"] for point in history], color="#325d9d", label="Обучение")
    ax.plot(epochs, [point["validation"]["loss"] for point in history], color="#d47a31", label="Валидация")
    ax.set(title="Нормированная CTC loss", ylabel="Loss", yscale="log")
    ax.legend(fontsize=9)

    ax = grid[0, 1]
    ax.plot(epochs, [100*point["validation"]["raw_cer"] for point in history],
            color="#d47a31", label="CER до валидации формата")
    ax.plot(epochs, [100*point["validation"]["exact_rate"] for point in history],
            color="#0b8076", label="Точные принятые")
    ax.set(title="Ошибки и точные чтения на валидации", ylabel="Доля, %", ylim=(-2, 105))
    ax.legend(fontsize=9)

    ax = grid[1, 0]
    ax.plot(epochs, [100*point["validation"]["wrong_rate"] for point in history],
            color="#a35635", label="Неверно принятые")
    ax.plot(epochs, [100*point["validation"]["false_read_rate"] for point in history],
            color="#325d9d", label="Ложные на отрицательных")
    ax.set(title="Ошибки принятия на валидации", ylabel="Доля, %")
    ax.set_ylim(bottom=-.35)
    ax.legend(fontsize=9)

    ax = grid[1, 1]
    ax.plot(epochs, [point["allocated_mib"] for point in history], color="#0b8076", label="Выделено")
    ax.plot(epochs, [point["reserved_mib"] for point in history], color="#325d9d", label="Зарезервировано")
    ax.set(title="Пиковая видеопамять по эпохам", ylabel="МиБ")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=9)

    for axis in grid.flat:
        axis.axvline(selected, linestyle="--", linewidth=1, color="#555a60")
        axis.set_xlabel("Эпоха")
        axis.grid(axis="y", alpha=.2)
    fig.supxlabel(f"Пунктир · выбранный checkpoint, эпоха {selected}", fontsize=9)
    save(fig, root, "ocr-training", pdf)
    plt.close(fig)


def comparison(plt, report: dict, root: Path, pdf: Path | None) -> None:
    data = {(row["split"], row["model"], row["device"]): row for row in report["summary"]}
    strata = {(row["split"], row["model"], row["bucket"]): row for row in report["strata"]
              if row["factor"] == "size" and row["device"] == "cpu"}
    keys = list(SPLITS)
    x = np.arange(len(keys))
    fig, grid = plt.subplots(2, 2, figsize=(11, 7.3), layout="constrained")
    fig.suptitle("Лабораторное сравнение AeroVision 0.4", fontsize=16, fontweight="semibold")

    exact, cer = grid[0]
    for index, name in enumerate(MODELS):
        rows = [data[key, name, "cpu"] for key in keys]
        position = x+(index-.5)*.32
        values = np.asarray([row["exact_rate"] for row in rows])
        interval = np.asarray([row["exact_ci"] for row in rows]).T
        exact.bar(position, 100*values, width=.30, color=COLORS[name], label=MODELS[name],
                  yerr=100*np.maximum(0, [values-interval[0], interval[1]-values]), capsize=3)
        cer.bar(position, [100*row["raw_cer"] for row in rows], width=.30, color=COLORS[name], label=MODELS[name])
    exact.set(title="Точное принятое чтение · 95% Wilson", ylabel="Точность, %", ylim=(0, 105))
    cer.set(title="CER по выводу OCR", ylabel="CER, %")
    for axis in (exact, cer):
        axis.set(xticks=x, xticklabels=list(SPLITS.values()))
        axis.legend(fontsize=9)
        axis.grid(axis="y", alpha=.2)

    ax = grid[1, 0]
    for scope, style in (("test", "-"), ("unseen", "--")):
        for name in MODELS:
            ax.plot(list(SIZES.values()),
                    [100*strata[scope, name, size]["exact_rate"] for size in SIZES],
                    marker="o", linestyle=style, color=COLORS[name], label=f"{MODELS[name]} · {SPLITS[scope]}")
    ax.set(title="Размер учебной карточки", xlabel="Ширина знака до перспективы, пикс.", ylabel="Точность, %",
           ylim=(0, 105))
    ax.legend(fontsize=8, loc="best")
    ax.grid(axis="y", alpha=.2)

    ax = grid[1, 1]
    for index, name in enumerate(MODELS):
        bars = [data["test", name, device]["latency_p50_ms"] for device in ("cpu", "cuda")]
        positions = np.arange(2)+(index-.5)*.30
        for offset, value in zip(positions, bars, strict=True):
            ax.text(offset, value*1.14, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
        ax.bar(positions, bars, width=.28, color=COLORS[name], label=MODELS[name])
    ax.set(title="Задержка одной карточки · p50", ylabel="Медиана, мс", xticks=[0, 1],
           xticklabels=["CPU", "CUDA"], yscale="log")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.2)
    save(fig, root, "ocr-training-comparison", pdf)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pdf", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.pdf is not None:
        args.pdf.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="ocr-training-mpl-") as directory:
        os.environ.setdefault("MPLCONFIGDIR", directory)
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                             "axes.spines.right": False, "font.size": 10})
        training(plt, json.loads(args.history.read_bytes()), args.output, args.pdf)
        comparison(plt, json.loads(args.report.read_bytes()), args.output, args.pdf)


if __name__ == "__main__":
    main()
