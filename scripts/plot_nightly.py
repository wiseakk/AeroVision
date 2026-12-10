"""Графики программного FPV-прогона по измерениям из CSV."""

import argparse
import csv
from pathlib import Path

import numpy as np


def data(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def plot(resources, monitor, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
             "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9}
    with plt.rc_context(style):
        figure, panels = plt.subplots(3, 2, figsize=(12, 9.5), layout="constrained")
        figure.suptitle("AeroVision 0.7 · программный FPV-прогон", fontsize=17, weight="bold")
        seconds = np.asarray([float(row["seconds"]) for row in resources])
        color, alternate = "#6248aa", "#22788d"
        plots = (
            (panels[0, 0], "RSS процесса, МиБ", "rss_mib"),
            (panels[0, 1], "VRAM процесса, МиБ", "vram_mib"),
            (panels[1, 0], "CPU, % одного логического ядра", "cpu_percent_of_one_core"),
        )
        for axis, title, field in plots:
            y = [float(row[field]) if row[field] else np.nan for row in resources]
            axis.plot(seconds/60, y, color=color, linewidth=1.35)
            axis.set_title(title, loc="left")
        counts = panels[1, 1]
        counts.set_title("Дескрипторы и потоки", loc="left")
        for field, label, tint in (("fds", "Дескрипторы", color), ("threads", "Потоки", alternate)):
            counts.plot(seconds/60, [int(row[field]) for row in resources], label=label, color=tint, linewidth=1.3)
        counts.legend(frameon=False, loc="upper right")

        groups = {}
        for row in monitor:
            minute = int(float(row["seconds"]) // 60)
            groups.setdefault(minute, []).append(row)
        delayed, fps = panels[2]
        delayed.set_title("Подготовка JPEG, мс · по минутам", loc="left")
        fps.set_title("Поступление кадров, FPS · медиана за минуту", loc="left")
        for q, tint, dash in ((50, color, "-"), (95, alternate, "--"), (99, "#a24a3b", ":")):
            delayed.plot(list(groups), [np.percentile([float(row["pipeline_ms"]) for row in rows], q)
                                       for rows in groups.values()], label=f"p{q}", color=tint, linestyle=dash)
        delayed.legend(frameon=False)
        for scenario, tint in (("mixed", color), ("normal", alternate)):
            items = [(minute, [float(row["fps"]) for row in rows if row["scenario"] == scenario and row["fps"]])
                     for minute, rows in groups.items()]
            points = [(minute, np.median(values)) for minute, values in items if values]
            if points:
                x, y = zip(*points, strict=True)
                fps.scatter(x, y, label=scenario, color=tint, s=22)
        fps.legend(frameon=False)
        for axis in panels.flat:
            axis.set(xlabel="Время, мин", xlim=(0, max(1., seconds[-1]/60)))
            axis.grid(alpha=.22, linewidth=.75)
        destination.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "pdf"):
            figure.savefig(destination / f"nightly-stability.{extension}", dpi=180)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(data(args.run / "resources.csv"), data(args.run / "monitor.csv"), args.destination)


if __name__ == "__main__":
    main()
