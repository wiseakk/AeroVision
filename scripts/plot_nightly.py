"""Графики программного FPV-прогона по измерениям из CSV."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def data(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def minute_series(monitor):
    groups = {}
    for row in monitor:
        minute = int(float(row["seconds"]) // 60)
        groups.setdefault(minute, []).append(row)
    series = []
    for minute, rows in groups.items():
        timings = [float(row["pipeline_ms"]) for row in rows]
        item = {"minute": minute, "previews": len(rows),
                "max_preview_slots": max(int(row["preview_slots"]) for row in rows)}
        for q in (50, 95, 99):
            item[f"pipeline_ms_p{q}"] = float(np.percentile(timings, q))
        for mode in ("mixed", "normal"):
            rates = [float(row["fps"]) for row in rows if row["scenario"] == mode and row["fps"]]
            item[f"fps_{mode}_median"] = float(np.median(rates)) if rates else None
        series.append(item)
    return series


def export_series(resources, minutes, directory):
    directory.mkdir(parents=True, exist_ok=True)
    decoded = [{name: value if name == "phase" else int(value) if name in ("threads", "fds")
                else float(value) if value else None
                for name, value in row.items()} for row in resources]
    for name, rows in (("resources", decoded), ("monitor-minute", minutes)):
        (directory / f"nightly-{name}.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    with (directory / "nightly-monitor-minute.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(minutes[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(minutes)


def plot(resources, monitor, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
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

        delayed, fps = panels[2]
        delayed.set_title("Подготовка JPEG, мс · по минутам", loc="left")
        fps.set_title("Поступление кадров, FPS · медиана за минуту", loc="left")
        for q, tint, dash in ((50, color, "-"), (95, alternate, "--"), (99, "#a24a3b", ":")):
            delayed.plot([row["minute"] for row in monitor], [row[f"pipeline_ms_p{q}"] for row in monitor],
                         label=f"p{q}", color=tint, linestyle=dash)
        delayed.legend(frameon=False)
        for scenario, tint in (("mixed", color), ("normal", alternate)):
            field = f"fps_{scenario}_median"
            points = [(row["minute"], row[field]) for row in monitor if row[field] is not None]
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
    parser.add_argument("--series", type=Path)
    args = parser.parse_args()
    resources = data(args.run / "resources.csv")
    monitor = minute_series(data(args.run / "monitor.csv"))
    plot(resources, monitor, args.destination)
    if args.series:
        export_series(resources, monitor, args.series)


if __name__ == "__main__":
    main()
