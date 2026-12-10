import argparse
import json
from pathlib import Path

import cv2
import uvicorn

from .benchmark import experiment, to_csv
from .config import BenchmarkOptions, ROOT, Settings, SimulationOptions
from .domain import AeroVisionError
from .simulator import write_fixture
from .studio import create_app


def main():
    parser = argparse.ArgumentParser(prog="aerovision")
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8765)
    simulate = commands.add_parser("simulate")
    simulate.add_argument("output", type=Path)
    simulate.add_argument("--seed", type=int, default=42)
    simulate.add_argument("--level", type=float, default=0.35)
    simulate.add_argument("--frames", type=int, default=30)
    simulate.add_argument("--video", action="store_true")
    benchmark = commands.add_parser("benchmark")
    benchmark.add_argument("output", type=Path)
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--clips", type=int, default=4)
    benchmark.add_argument("--frames", type=int, default=6)
    benchmark.add_argument("--levels", nargs="+", type=float, default=[0, .35, .7, 1])
    benchmark.add_argument("--device", choices=["auto", "cpu", "cuda"])
    benchmark.add_argument("--detector", choices=["yolox", "hybrid", "geometry"])
    args = parser.parse_args()
    cv2.setNumThreads(2)
    try:
        if args.command == "simulate":
            options = SimulationOptions(seed=args.seed, level=args.level, frames=args.frames)
            if args.output.suffix.lower() != ".zip":
                parser.error("Архиву симулятора требуется расширение .zip.")
            write_fixture(args.output, options, video=args.video)
            print(args.output)
            return
        settings = Settings.load(args.config)
        if args.command == "serve":
            uvicorn.run(create_app(settings), host="127.0.0.1", port=args.port)
            return
        overrides = {name: getattr(args, name) for name in ("device", "detector") if getattr(args, name)}
        options = BenchmarkOptions.model_validate({
            "seed": args.seed, "clips": args.clips, "frames": args.frames, "levels": args.levels,
            "processing": settings.processing.model_dump() | overrides,
        })
        if args.output.suffix.lower() != ".json":
            parser.error("Отчёту benchmark требуется расширение .json.")
        report = experiment(settings.model_dir, options)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        args.output.with_suffix(".csv").write_text(to_csv(report), encoding="utf-8")
        print(args.output, args.output.with_suffix(".csv"))
    except (AeroVisionError, OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
