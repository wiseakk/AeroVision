"""Печатные графики OCR-калибровки и отказов."""

import argparse
import json
from pathlib import Path


MODELS = {"ppocr": ("PP-OCRv5", "#235ab4"), "custom": ("CNN + BiGRU", "#c95c1a")}
SPLITS = {"cal-test": "Знакомые шрифты", "cal-unseen": "Незнакомые шрифты"}


def plot(report: dict, directory: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9})
    figure, axes = plt.subplots(3, 2, figsize=(11.7, 11), layout="constrained")

    def rows(kind, split, model, **filters):
        return [row for row in report[kind]
                if (row["split"], row["model"], row["scope"]) == (split, model, "all")
                and all(row[name] == value for name, value in filters.items())]

    for column, (split, title) in enumerate(SPLITS.items()):
        reliable, risk, scores = axes[:, column]
        reliable.set_title(title + " · надёжность оценок", loc="left")
        reliable.plot([0, 1], [0, 1], color="#94979b", linestyle=":", zorder=1)
        for model, (label, color) in MODELS.items():
            for mode, marker, style, note in (("raw", "o", "--", "исходная"), ("calibrated", "s", "-", "калиброванная")):
                bins = rows("reliability", split, model, mode=mode)
                x = [row["mean_score"] for row in bins]
                y = [row["accuracy"] for row in bins]
                delta = ([max(0., row["accuracy"] - row["ci_low"]) for row in bins],
                         [max(0., row["ci_high"] - row["accuracy"]) for row in bins])
                reliable.errorbar(x, y, yerr=delta, color=color, alpha=.33, linewidth=.9, capsize=2, fmt="none")
                reliable.plot(x, y, color=color, marker=marker, linestyle=style,
                              linewidth=1.35, markersize=3.3, label=f"{label}, {note}")
            coverage = rows("risk_coverage", split, model)
            risk.step([row["coverage"] for row in coverage], [row["risk"] for row in coverage],
                      where="post", label=label, color=color, linewidth=1.65)
            for outcome, style, note in (("correct", "-", "точные"), ("incorrect", "--", "неверные")):
                histogram = rows("histogram", split, model, mode="raw", outcome=outcome)
                edges = [row["bin_low"] for row in histogram] + [histogram[-1]["bin_high"]]
                counts = [row["count"] for row in histogram]
                scores.stairs([count / sum(counts) for count in counts], edges, linestyle=style,
                              color=color, linewidth=1.6, label=f"{label}, {note}")
        reliable.set(xlabel="Средняя оценка в интервале", ylabel="Доля точных строк", xlim=(0, 1.02), ylim=(0, 1.04))
        risk.set_title("Ошибка среди принятых при разном охвате", loc="left")
        risk.set(xlabel="Доля принятых карточек от всех", ylabel="Доля неверных среди принятых",
                 xlim=(0, .76), ylim=(0, .44))
        scores.set_title("Исходные оценки принятых ответов", loc="left")
        scores.set(xlabel="Оценка OCR", ylabel="Доля внутри группы", xlim=(.5, 1.01), ylim=(0, .84))
        for axis in (reliable, risk, scores):
            axis.xaxis.set_major_formatter(PercentFormatter(1))
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.grid(alpha=.21, linewidth=.7)
        reliable.legend(loc="upper left", frameon=False, fontsize=8)
        risk.legend(loc="upper left", frameon=False, fontsize=8)
        scores.legend(loc="upper left", frameon=False, fontsize=8)
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(directory / f"ocr-confidence.{extension}", dpi=190)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.report.read_bytes()), args.output)


if __name__ == "__main__":
    main()
