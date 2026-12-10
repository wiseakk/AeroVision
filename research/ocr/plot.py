"""Построение статичных графиков из JSON зафиксированного эксперимента."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


LABELS = {"ppocr": "PP-OCRv5 eslav", "cct": "CCT-XS v2", "tesseract": "Tesseract LSTM"}
COLORS = {"ppocr": "#3465a4", "cct": "#087f78", "tesseract": "#b05f24"}
FILTERS = {
    "denoise": "Шумоподавление", "clahe": "CLAHE", "sharpen": "Резкость", "stripes": "Полосы",
    "denoise_clahe": "Шум + CLAHE", "standard": "Шум + CLAHE + резкость", "all": "Все четыре",
}
SIZES = {"small": "96–122", "medium": "148–184", "large": "230–287"}


def model_comparison(plt, report: dict, directory: Path) -> None:
    raw = {row["model"]: row for row in report["summary"] if row["filter"] == "raw"}
    strata = {(row["model"], row["factor"], row["bucket"]): row for row in report["strata"]
              if row["filter"] == "raw"}
    fig, grid = plt.subplots(2, 2, figsize=(11.2, 7.3), layout="constrained")
    fig.suptitle("Распознавание исходных карточек · финальная выборка", fontsize=16, fontweight="semibold")
    ax = grid[0, 0]
    keys = list(LABELS)
    names = [LABELS[key] for key in keys]
    left = np.zeros(len(keys))
    for field, caption, color in (("exact_rate", "Точно", "#38858c"),
                                  ("wrong_rate", "Неверно принято", "#d0883d"),
                                  ("refused_rate", "Отказ", "#d6dee7")):
        values = np.array([100*raw[key][field] for key in keys])
        ax.barh(names, values, left=left, label=caption, color=color)
        for i, value in enumerate(values):
            if value >= 6:
                ax.text(left[i]+value/2, i, f"{value:.0f}%", ha="center", va="center", fontsize=9,
                        color="#10242c" if field != "exact_rate" else "white")
        left += values
    ax.set(xlim=(0, 100), xlabel="Доля положительных карточек, %", title="Результат после валидации")
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=8, borderaxespad=0.)

    ax = grid[0, 1]
    y = np.arange(len(keys))
    for i, (metric, caption, color) in enumerate((("raw_cer", "Вывод OCR", "#5e7796"),
                                                  ("accepted_cer", "После валидации", "#bcd2e4"))):
        values = [100*raw[key][metric] for key in keys]
        ax.barh(y + (i-.5)*.29, values, height=.28, color=color, label=caption)
    ax.set(yticks=y, yticklabels=names, xlabel="Ошибки на 100 эталонных символов", title="Character Error Rate")
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.08), ncol=2, fontsize=8, borderaxespad=0.)

    ax = grid[1, 0]
    for key in keys:
        values = [100*strata[key, "size", bucket]["exact_rate"] for bucket in SIZES]
        ax.plot(list(SIZES.values()), values, marker="o", color=COLORS[key], label=LABELS[key], linewidth=1.5)
    ax.set(xlabel="Ширина знака до перспективы, пикс.", ylabel="Точное чтение, %",
           ylim=(0, 100), title="Зависимость от размера")
    ax.legend(fontsize=8, loc="best")

    ax = grid[1, 1]
    fonts = sorted(bucket for model, factor, bucket in strata if model == "ppocr" and factor == "font")
    x = np.arange(len(fonts))
    for i, key in enumerate(keys):
        values = [100*strata[key, "font", bucket]["exact_rate"] for bucket in fonts]
        ax.bar(x+(i-1)*.23, values, width=.21, color=COLORS[key], label=LABELS[key])
    ax.set(xticks=x, xticklabels=fonts, ylabel="Точное чтение, %", ylim=(0, 100),
           title="Зависимость от гарнитуры")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=.22)
    fig.savefig(directory / "ocr-research-models.png", dpi=180, facecolor="white", metadata={"Title": "AeroVision OCR"})
    plt.close(fig)


def filter_comparison(plt, report: dict, directory: Path) -> None:
    effects = {(row["model"], row["filter"]): row for row in report["paired"] if row["against_filter"] == "raw"}
    interference = {(row["model"], row["filter"]): row for row in report["strata"]
                    if row["factor"] == "condition" and row["bucket"] == "interference"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 5.2), layout="constrained")
    fig.suptitle("Enhance · изолированные фильтры на тех же карточках", fontsize=16, fontweight="semibold")
    y = np.arange(len(FILTERS))
    for index, key in enumerate(LABELS):
        rows = [effects[key, mode] for mode in FILTERS]
        effects_pct = np.asarray([row["delta_exact"] for row in rows]) * 100
        limits = np.asarray([[row["ci_low"], row["ci_high"]] for row in rows]).T * 100
        left.errorbar(effects_pct, y+(index-1)*.21, xerr=[effects_pct-limits[0], limits[1]-effects_pct],
                      fmt="o", markersize=4, capsize=2, linewidth=1, color=COLORS[key], label=LABELS[key])
    left.axvline(0, color="#5e6369", linewidth=1, linestyle="--")
    left.set(yticks=y, yticklabels=list(FILTERS.values()), xlabel="Изменение точных чтений, п. п.",
             title="Все 240 карточек · парный 95% интервал")
    left.invert_yaxis()
    left.legend(fontsize=8, loc="best")

    modes = ["raw", *FILTERS]
    x = np.arange(len(modes))
    for i, key in enumerate(LABELS):
        values = [100*interference[key, mode]["raw_cer"] for mode in modes]
        right.bar(x+(i-1)*.24, values, width=.22, label=LABELS[key], color=COLORS[key])
    right.set(xticks=x, xticklabels=["Исходное", *FILTERS.values()], ylabel="CER по выводу OCR, %",
              title="60 карточек с полосами и шумом")
    right.tick_params(axis="x", labelrotation=55, labelsize=8)
    for label in right.get_xticklabels():
        label.set_horizontalalignment("right")
    right.grid(axis="y", alpha=.22)
    fig.savefig(directory / "ocr-research-enhance.png", dpi=180, facecolor="white", metadata={"Title": "AeroVision Enhance"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.report.read_bytes())
    if data["split"] != "final":
        parser.error("Графики отчёта строятся по финальному набору.")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="ocr-matplotlib-") as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                             "axes.spines.right": False, "font.size": 10})
        model_comparison(plt, data, args.output)
        filter_comparison(plt, data, args.output)


if __name__ == "__main__":
    main()
