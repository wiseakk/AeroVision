"""Экспорт печатного листа искусственных карточек в PDF."""

import argparse
import json
from pathlib import Path
import subprocess

from scripts.make_reliability_fixture import plate


CATALOG = Path(__file__).with_name("physical-catalog.json")


def catalog() -> dict:
    return json.loads(CATALOG.read_bytes())


def negative(kind: str) -> str:
    frame = '<rect x="2" y="2" width="436" height="90" rx="8" fill="#efefe9" stroke="#18181a" stroke-width="4"/>'
    if kind == "empty":
        return frame
    if kind == "grille":
        bars = "".join(f'<path d="M {x} 12 l 12 70"/>' for x in range(18, 425, 18))
        return frame + f'<g stroke="#32353a" stroke-width="7">{bars}</g>'
    if kind == "word":
        return frame + '<text x="220" y="65" text-anchor="middle" font-size="52">SERVICE</text>'
    if kind == "near_format":
        return plate("X936AT0Z", .75, "DejaVu Sans")
    raise ValueError(f"Неизвестный тип макета {kind}.")


def print_pdf(output: Path) -> None:
    pieces = []
    for index, item in enumerate(catalog()["samples"]):
        x = 12 + 98 * (index % 2)
        y = 44 + 34 * (index // 2)
        markup = plate(item["text"], item["divider"], item["font"]) if item["text"] else negative(item["kind"])
        pieces.append(f'<text x="{x}" y="{y - 3}" font-size="3.5">{item["id"]} · учебный макет</text>'
                      f'<g transform="translate({x},{y}) scale(.2)">{markup}</g>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">'
           '<rect width="210" height="297" fill="white"/><g font-family="DejaVu Sans" fill="#18181a">'
           '<text x="12" y="17" font-size="6" font-weight="bold">AeroVision 0.5 · карточки для испытаний</text>'
           '<text x="12" y="26" font-size="3.7">Искусственные образцы · печать A4 в масштабе 100%</text>'
           + "".join(pieces)
           + '<path d="M 12 272 V 277 M 12 275 H 62 M 62 272 V 277" fill="none" stroke="#18181a" stroke-width=".35"/>'
           '<text x="12" y="284" font-size="3.5">Контроль масштаба · отрезок 50 мм</text></g></svg>')
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsvg-convert", "--format=pdf", "--output", str(output)],
                   input=svg.encode(), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print_pdf(parser.parse_args().output)


if __name__ == "__main__":
    main()
