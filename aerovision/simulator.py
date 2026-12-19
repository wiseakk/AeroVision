from dataclasses import dataclass
from collections.abc import Iterator
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import zipfile

import cv2
import numpy as np

from .config import SimulationOptions
from .domain import AeroVisionError, Box, Frame, LETTERS
from .video_files import synthetic_avi_writer


WIDTH, HEIGHT, FPS = 480, 320, 25
PLATE_WIDTH, PLATE_HEIGHT = 416, 88


@dataclass(frozen=True)
class Sample:
    index: int
    original: Frame
    frame: Frame | None
    text: str | None
    box: Box | None
    state: str
    reference: str | None


def synthetic_text(rng: np.random.Generator) -> str:
    letters = rng.choice(list(LETTERS), 3)
    number = int(rng.integers(1, 1000))
    region = rng.choice(["50", "77", "147", "178", "196", "799"])
    return f"{letters[0]}{number:03d}{letters[1]}{letters[2]}{region}"


def draw_text(image: Frame, text: str, left: int, right: int,
              baseline: int, cap_height: int, font: int, stroke: int) -> None:
    size, offset = cv2.getTextSize(text, font, 2, stroke)
    letters = np.full((size[1] + offset + 5, size[0] + 4), 255, np.uint8)
    cv2.putText(letters, text, (2, size[1] + 2), font, 2, 18, stroke, cv2.LINE_AA)
    width = min(right - left, round(letters.shape[1] * cap_height / size[1]))
    glyph = cv2.resize(letters, (width, cap_height), interpolation=cv2.INTER_AREA)
    start = (left + right - width) // 2
    slot = image[baseline - cap_height:baseline, start:start + width]
    np.minimum(slot, glyph[:, :, None], out=slot)


def draw_plate(text: str, font: int, shade: int) -> Frame:
    plate = np.full((PLATE_HEIGHT, PLATE_WIDTH, 3), shade, np.uint8)
    cv2.rectangle(plate, (2, 2), (413, 85), (24, 24, 24), 4, cv2.LINE_AA)
    cv2.line(plate, (310, 3), (310, 84), (30, 30, 30), 3, cv2.LINE_AA)
    draw_text(plate, text[:6], 15, 299, 74, 61, font, 4)
    draw_text(plate, text[6:], 319, 407, 55, 45, font, 3)
    draw_text(plate, "RUS", 327, 365, 76, 15, cv2.FONT_HERSHEY_SIMPLEX, 2)
    for row, color in enumerate(((245, 245, 245), (170, 72, 30), (55, 56, 205))):
        cv2.rectangle(plate, (370, 63 + row * 4), (393, 66 + row * 4), color, -1)
    return plate


def draw_scene(rng: np.random.Generator, vehicle_x: int, vehicle_y: int) -> Frame:
    sky, road = int(rng.integers(135, 195)), int(rng.integers(62, 96))
    scene = np.full((HEIGHT, WIDTH, 3), (sky + 14, sky + 4, sky - 10), np.uint8)
    cv2.rectangle(scene, (0, 100), (479, 319), (road, road + 2, road + 3), -1)
    for side in (-1, 1):
        cv2.line(scene, (240 + 43 * side, 111), (240 + 185 * side, 319),
                 (124, 128, 132), 3, cv2.LINE_AA)
    for x in range(0, WIDTH, 27):
        height = int(rng.integers(18, 54))
        tone = int(rng.integers(64, 106))
        cv2.rectangle(scene, (x, 99 - height), (x + 23, 100), (tone, tone + 16, tone + 3), -1)
    x, y = vehicle_x, vehicle_y
    body = tuple(int(value) for value in rng.integers(45, 114, 3))
    for side in (-1, 1):
        offset = x + side * 107
        cv2.rectangle(scene, (offset - 13, y + 28), (offset + 13, y + 66), (24, 25, 27), -1)
    shell = np.array([(x-123, y+39), (x-129, y-20), (x-98, y-44), (x-67, y-84),
                      (x+67, y-84), (x+98, y-44), (x+129, y-20), (x+123, y+39)])
    cv2.fillConvexPoly(scene, shell, body, cv2.LINE_AA)
    window = np.array([(x-83, y-41), (x-60, y-75), (x+60, y-75), (x+83, y-41)])
    cv2.fillConvexPoly(scene, window, (83, 87, 91), cv2.LINE_AA)
    cv2.line(scene, (x-121, y+27), (x+121, y+27), (46, 47, 49), 5, cv2.LINE_AA)
    for side in (-1, 1):
        offset = x + side * 98
        cv2.rectangle(scene, (offset - 22, y-28), (offset + 22, y-13), (47, 51, 168), -1)
    return scene


def place_plate(scene: Frame, plate: Frame, quad: np.ndarray) -> Frame:
    source = np.float32([[0, 0], [415, 0], [415, 87], [0, 87]])
    matrix = cv2.getPerspectiveTransform(source, quad)
    warped = cv2.warpPerspective(plate, matrix, (WIDTH, HEIGHT))
    result = scene.copy()
    mask = cv2.fillConvexPoly(np.zeros(scene.shape[:2], np.uint8), np.rint(quad).astype(np.int32), 255)
    result[mask > 0] = warped[mask > 0]
    return result


def degrade(frame: Frame, settings: SimulationOptions, rng: np.random.Generator) -> Frame:
    level = settings.level
    scale = 1 - 0.69 * level * settings.downsample
    if scale < 1:
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frame = cv2.resize(small, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    motion_radius = round(5 * level * settings.motion)
    if motion_radius:
        length = 2 * motion_radius + 1
        kernel = np.zeros((length, length), np.float32)
        kernel[motion_radius] = 1 / length
        frame = cv2.filter2D(frame, -1, kernel)
    sigma = 2.4 * level * settings.defocus
    if sigma >= 0.25:
        frame = cv2.GaussianBlur(frame, (0, 0), sigma)
    if not level:
        return frame.copy()
    signal = frame.astype(np.float32)
    light = level * settings.lighting
    signal = signal * (1 + light * rng.uniform(-0.65, 0.48)) + light * rng.uniform(-36, 36)
    noise = 32 * level * settings.noise
    if noise:
        signal += rng.normal(0, noise, (HEIGHT, WIDTH, 1)).astype(np.float32)
        signal += rng.normal(0, noise * 0.22, signal.shape).astype(np.float32)
    stripes = level * settings.stripes
    if stripes:
        for _ in range(round(6 * stripes)):
            row = int(rng.integers(0, HEIGHT))
            thickness = int(rng.integers(1, 7))
            signal[row:row+thickness] = np.roll(signal[row:row+thickness], int(rng.integers(-9, 10)), axis=1)
            signal[row:row+thickness] += stripes * rng.uniform(-95, 95)
    return np.uint8(np.clip(signal, 0, 255))


def sequence(settings: SimulationOptions, *, clip: int = 0, negative: bool = False) -> Iterator[Sample]:
    rng = np.random.default_rng(np.random.SeedSequence([settings.seed, clip]))
    text = synthetic_text(rng)
    font = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX)[clip % 2]
    plate = draw_plate(text, font, int(rng.integers(222, 251)))
    cx, cy = int(rng.integers(185, 296)), int(rng.integers(178, 215))
    width = int(rng.integers(131, 197))
    base = draw_scene(rng, cx, cy)
    phase = rng.uniform(0, np.pi * 2)
    distortion = rng.uniform(-1, 1, (4, 2)).astype(np.float32)
    outage = 0
    for index in range(settings.frames):
        frame_rng = np.random.default_rng(np.random.SeedSequence([settings.seed, clip, index, 1]))
        drift = index * 0.38 + 3 * np.sin(index * 0.33 + phase)
        x, y = cx + drift, cy + 2 * np.cos(index * 0.27 + phase)
        half_width = width / 2
        half_height = width * PLATE_HEIGHT / PLATE_WIDTH / 2
        quad = np.float32([[x-half_width, y-half_height], [x+half_width, y-half_height],
                           [x+half_width, y+half_height], [x-half_width, y+half_height]])
        moved_scene = cv2.warpAffine(base, np.float32([[1, 0, x-cx], [0, 1, y-cy]]),
                                     (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
        original = moved_scene if negative else place_plate(moved_scene, plate, quad)
        perspective = settings.level * settings.perspective
        warped = quad + distortion * np.float32([19, 13]) * perspective
        scene = moved_scene if negative else place_plate(moved_scene, plate, warped)
        left, top, w, h = cv2.boundingRect(warped)
        box = None if negative else (max(0, left), max(0, top), min(WIDTH, left+w), min(HEIGHT, top+h))
        reference = None if negative else text
        if not outage and frame_rng.random() < settings.level * settings.blackout * 0.28:
            outage = int(frame_rng.integers(2, 7))
        dropped = frame_rng.random() < settings.level * settings.drop * 0.55
        blackout = outage > 0
        outage = max(0, outage - 1)
        if dropped:
            yield Sample(index, original, None, None, None, "dropped", reference)
        elif blackout:
            yield Sample(index, original, np.full_like(scene, 8), None, None, "blackout", reference)
        else:
            yield Sample(index, original, degrade(scene, settings, frame_rng),
                         reference, box, "visible", reference)


def add_png(bundle: zipfile.ZipFile, name: str, image: Frame) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise AeroVisionError("Не удалось сохранить PNG.")
    bundle.writestr(name, encoded.tobytes())


def write_fixture(path: Path, settings: SimulationOptions, *, video: bool) -> None:
    if not video:
        settings = settings.model_copy(update={"frames": 1})
    records = []
    with TemporaryDirectory(prefix=".aerovision-", dir=path.parent) as directory:
        video_path = Path(directory) / "signal.avi"
        archive = Path(directory) / "fixture.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            writer = None
            try:
                if video:
                    writer = synthetic_avi_writer(video_path, FPS, (WIDTH, HEIGHT))
                    if not writer.isOpened():
                        raise AeroVisionError("Кодировщик MJPG недоступен.")
                frame_index = 0
                for sample in sequence(settings):
                    if not video:
                        add_png(bundle, "original.png", sample.original)
                    if sample.frame is not None:
                        if writer is not None:
                            writer.write(sample.frame)
                        else:
                            add_png(bundle, "signal.png", sample.frame)
                    records.append({"index": sample.index, "video_index": frame_index if sample.frame is not None else None,
                                    "pts_ms": sample.index * 1000 // FPS, "text": sample.text,
                                    "box": sample.box, "state": sample.state})
                    frame_index += sample.frame is not None
            finally:
                if writer is not None:
                    writer.release()
            if video:
                if not frame_index:
                    raise AeroVisionError("Все кадры потеряны. Уменьшите вероятность потери.")
                bundle.write(video_path, "signal.avi")
            bundle.writestr("truth.json", json.dumps({
                "preset": "Pioneer FPV", "width": WIDTH, "height": HEIGHT, "fps": FPS,
                "reference": sample.reference, "settings": settings.model_dump(), "frames": records,
            }, ensure_ascii=False, indent=2))
        archive.replace(path)
