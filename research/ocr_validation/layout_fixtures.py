"""Small reproducible school-only plate layout benchmark, not an accuracy claim.

These are generated images, not samples from public traffic. Matching references
appear in both layouts within a split, never across splits.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from aerovision.domain import Box, Frame
from aerovision.simulator import HEIGHT, WIDTH, draw_plate, draw_scene, draw_text


Split = Literal["development", "evaluation"]
Layout = Literal["1", "1A"]
# Fixed before model measurements; never use evaluation rows for tuning.
REFERENCES: dict[Split, tuple[str, ...]] = {
    "development": ("A314BT77", "K267MX197", "P183CE50", "Y416OH799"),
    "evaluation": ("C381TA99", "E294YX178", "A438PB50", "X527YT790",
                   "M638KC77", "T729AH199", "O285XE67", "B916MP777"),
}


@dataclass(frozen=True)
class LayoutFixture:
    id: str
    layout: Layout
    split: Split
    scene: Frame
    crop: Frame | None
    box: Box | None
    text: str | None


def draw_type_1a(text: str, font: int, shade: int = 242) -> Frame:
    """Render a two-row school prop, avoiding text outside the OCR region."""
    plate = np.full((206, 318, 3), shade, np.uint8)
    cv2.rectangle(plate, (3, 3), (314, 202), (24, 24, 24), 4, cv2.LINE_AA)
    cv2.line(plate, (176, 115), (176, 201), (30, 30, 30), 3, cv2.LINE_AA)
    draw_text(plate, text[:4], 20, 298, 88, 63, font, 4)
    draw_text(plate, text[4:6], 20, 156, 176, 60, font, 4)
    draw_text(plate, text[6:], 187, 300, 174, 53, font, 3)
    return plate


def fixtures(split: Split) -> Iterator[LayoutFixture]:
    offset = 0 if split == "development" else 10_000
    fonts = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX) if not offset else (
        cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_COMPLEX)
    for index, text in enumerate(REFERENCES[split]):
        center_x, center_y = 229 + index % 4 * 6, 201 + index % 3 * 4
        base = draw_scene(np.random.default_rng(offset + index), center_x, center_y)
        for layout in ("1", "1A"):
            font = fonts[index % 2]
            crop = (draw_plate if layout == "1" else draw_type_1a)(text, font, 237 + index % 10)
            height, width = crop.shape[:2]
            target_width = 170 - index % 4 * 8 if layout == "1" else 117 - index % 4 * 6
            dx = target_width // 2
            dy = round(dx * height / width)
            skew = index % 3 * 2
            quad = np.float32([[center_x-dx, center_y-dy+skew], [center_x+dx, center_y-dy],
                               [center_x+dx-2*skew, center_y+dy], [center_x-dx, center_y+dy-skew]])
            source = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
            warped = cv2.warpPerspective(crop, cv2.getPerspectiveTransform(source, quad), (WIDTH, HEIGHT))
            mask = cv2.fillConvexPoly(np.zeros((HEIGHT, WIDTH), np.uint8), quad.astype(np.int32), 255)
            scene = base.copy()
            scene[mask != 0] = warped[mask != 0]
            box = (int(quad[:, 0].min()), int(quad[:, 1].min()),
                   int(quad[:, 0].max()) + 1, int(quad[:, 1].max()) + 1)
            yield LayoutFixture(f"{split}-{index}-{layout}", layout, split, scene, crop, box, text)
    for index, layout in enumerate(("1", "1A")):
        base = draw_scene(np.random.default_rng(offset + 100 + index), 239, 209)
        yield LayoutFixture(f"{split}-empty-{layout}", layout, split, base, None, None, None)
