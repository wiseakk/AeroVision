"""Независимые цифровые сцены и печатная карточка для физических испытаний."""

import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


SEED = 4103
REFERENCES = ("A126BX00", "K572XA999", "M194XE000", "B481YO88", "H209OX999",
              "C250MP00", "P455CE999", "Y728KX00", "X181AT000", "T241PM00")
# Положение разделителя, угол, сдвиг верхних углов, ширина в кадре.
CONDITIONS = (
    (.75, 0, 0, 218), (.68, -5, 6, 233), (.81, 5, -12, 208), (.73, 8, 18, 188),
    (.78, -8, 13, 184), (.70, 3, -11, 163), (.76, -11, 19, 229), (.79, 10, -20, 169),
    (.72, -3, 5, 114), (.77, 12, 13, 151),
)
NEGATIVES = ("grille", "trim", "word", "rectangle", "empty", "double-trim", "short-code", "grille-trim")
WIDTH, HEIGHT = 760, 460


def plate(text: str, separator: float, font: str) -> str:
    split = round(440 * separator)
    main_spacing = (split - 21) / 6
    region_spacing = (427 - split) / len(text[6:])
    letters = []
    for i, char in enumerate(text[:6]):
        letters.append(f'<text x="{12 + (i+.5)*main_spacing:.1f}" y="73" font-size="63">{escape(char)}</text>')
    for i, char in enumerate(text[6:]):
        letters.append(f'<text x="{split + 5 + (i+.5)*region_spacing:.1f}" y="48" font-size="38">{escape(char)}</text>')
    return f'''
<rect x="1" y="1" width="438" height="92" rx="8" fill="#efefe9" stroke="#18181a" stroke-width="4"/>
<path d="M {split} 3 V 91" stroke="#18181a" stroke-width="3"/>
<g fill="#191b21" font-family="{font}" text-anchor="middle" font-weight="bold">
{''.join(letters)}
<text x="{split+(440-split)*.42:.1f}" y="73" font-size="14">RUS</text>
</g>
<rect x="404" y="63" width="21" height="12" fill="#fbfbfb" stroke="#999" stroke-width=".5"/>
<path d="M404 67 H425 M404 71 H425" stroke-width="3" stroke="#395c97"/>
<path d="M404 73 H425" stroke-width="3" stroke="#a43d3c"/>
'''


def rasterize(markup: str) -> np.ndarray:
    script = f'<svg xmlns="http://www.w3.org/2000/svg" width="440" height="94">{markup}</svg>'
    output = subprocess.run(["rsvg-convert"], input=script.encode(), capture_output=True, check=True).stdout
    return cv2.imdecode(np.frombuffer(output, np.uint8), cv2.IMREAD_COLOR)


def draw_scene(rng: np.random.Generator) -> np.ndarray:
    sky, road = int(rng.integers(122, 159)), int(rng.integers(43, 82))
    image = np.full((HEIGHT, WIDTH, 3), (sky + 14, sky + 8, sky), np.uint8)
    cv2.rectangle(image, (0, 155), (WIDTH, HEIGHT), (road, road+3, road+2), -1)
    for position in range(0, WIDTH, 64):
        tone = int(rng.integers(76, 119))
        cv2.rectangle(image, (position, int(rng.integers(39, 133))), (position+58, 158), (tone+12, tone, tone-7), -1)
    cv2.line(image, (96, 352), (31, 447), (148, 151, 152), 3, cv2.LINE_AA)
    cv2.line(image, (641, 352), (735, 447), (148, 151, 152), 3, cv2.LINE_AA)
    return image


def panel(image: np.ndarray, kind: str) -> None:
    body = np.array([(182, 365), (155, 275), (196, 209), (250, 169), (511, 177),
                     (561, 216), (600, 277), (576, 366)])
    cv2.fillConvexPoly(image, body, (86, 62, 42), cv2.LINE_AA)
    glass = np.array([(221, 214), (257, 180), (502, 188), (538, 220)])
    cv2.fillConvexPoly(image, glass, (91, 104, 119), cv2.LINE_AA)
    cv2.rectangle(image, (198, 250), (559, 339), (57, 48, 41), -1)
    for x in (185, 516):
        cv2.ellipse(image, (x + 29, 259), (36, 12), -4, 0, 360, (140, 153, 170), -1, cv2.LINE_AA)
    if "grille" in kind:
        cv2.ellipse(image, (375, 287), (110, 30), 0, 0, 360, (176, 184, 197), -1, cv2.LINE_AA)
        cv2.ellipse(image, (375, 287), (104, 25), 0, 0, 360, (34, 30, 30), -1, cv2.LINE_AA)
        for x in range(284, 475, 15):
            cv2.line(image, (x, 273), (x+2, 303), (120, 122, 124), 3)
    if "trim" in kind:
        cv2.rectangle(image, (277, 306), (472, 340), (229, 232, 232), -1)
        cv2.line(image, (278, 311), (470, 332), (53, 56, 61), 7, cv2.LINE_AA)
        if kind == "double-trim":
            cv2.line(image, (208, 274), (338, 254), (203, 205, 208), 8, cv2.LINE_AA)
    if kind in ("word", "rectangle", "short-code"):
        cv2.rectangle(image, (279, 277), (472, 317), (222, 222, 216), -1)
        cv2.putText(image, {"word": "SERVICE", "rectangle": "++", "short-code": "X77"}[kind],
                    (295, 308), cv2.FONT_HERSHEY_DUPLEX, .9, (26, 28, 29), 2, cv2.LINE_AA)


def overlay(image: np.ndarray, sign: np.ndarray, condition: tuple, index: int) -> list[int]:
    _, angle, skew, width = condition
    height = width * .222
    padding = np.float32([[-width/2+skew, -height/2], [width/2, -height/2 + skew*.28],
                          [width/2-skew*.35, height/2], [-width/2, height/2]])
    radians = np.deg2rad(angle)
    rotation = np.float32([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
    corners = padding @ rotation.T + np.float32([378 + (index%3-1)*23, 306 + index%2*9])
    transform = cv2.getPerspectiveTransform(np.float32([[0, 0], [439, 0], [439, 93], [0, 93]]), corners)
    warped = cv2.warpPerspective(sign, transform, (WIDTH, HEIGHT))
    mask = cv2.fillConvexPoly(np.zeros((HEIGHT, WIDTH), np.uint8), np.rint(corners).astype(np.int32), 1)
    image[mask > 0] = warped[mask > 0]
    x, y, w, h = cv2.boundingRect(corners)
    return [x, y, x+w, y+h]


def print_sheet(output: Path) -> None:
    cards = []
    for index, (text, (divider, *_)) in enumerate(zip(REFERENCES, CONDITIONS, strict=True)):
        x = 43 + index // 5 * 474
        y = 138 + index % 5 * 236
        cards.append(f'<text x="{x}" y="{y - 11}">Макет {index + 1:02d} · учебный реквизит</text>'
                     f'<g transform="translate({x},{y})">{plate(text, divider, "DejaVu Sans")}</g>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 1000 1414">'
           '<rect width="100%" height="100%" fill="white"/><g font-family="DejaVu Sans" font-size="21">'
           '<text x="43" y="58">AeroVision · лист учебных макетов</text>'
           + "".join(cards) + '</g></svg>')
    output.write_text(svg, encoding="utf-8")


def generate(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    records = []
    rng = np.random.default_rng(SEED)
    for index, (text, condition) in enumerate(zip(REFERENCES, CONDITIONS, strict=True)):
        divider = condition[0]
        font = "DejaVu Sans" if index % 2 == 0 else "DejaVu Sans Mono"
        scene = draw_scene(rng)
        panel(scene, "grille")
        sign = rasterize(plate(text, divider, font))
        box = overlay(scene, sign, condition, index)
        if index % 3 == 2:
            scene = cv2.GaussianBlur(scene, (3, 3), .66)
        if index % 4 == 1:
            noise = rng.normal(0, 3.5, (HEIGHT, WIDTH, 1))
            scene = np.uint8(np.clip(scene * .88 + noise, 0, 255))
        item = {"id": f"plate-{index+1:02d}", "text": text, "box": box, "case": "plate"}
        records.append((scene, item))
    for index, kind in enumerate(NEGATIVES):
        scene = draw_scene(rng)
        if kind != "empty":
            panel(scene, kind)
        item = {"id": f"negative-{index+1:02d}", "text": None, "box": None, "case": kind}
        records.append((scene, item))

    for scene, record in records:
        name = f"{record['id']}.png"
        success, encoded = cv2.imencode(".png", scene)
        if not success:
            raise OSError(f"Ошибка записи {name}")
        blob = encoded.tobytes()
        (output / name).write_bytes(blob)
        record.update(image=name, sha256=sha256(blob).hexdigest())
    manifest = {"kind": "digital", "seed": SEED, "samples": [record for _, record in records]}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print_sheet(output / "printable.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
