import cv2
import numpy as np

from .config import EnhanceOptions
from .domain import Frame, TYPE1A_ASPECT


def order_corners(points: Frame) -> Frame:
    offsets = points - points.mean(axis=0)
    ordered = np.float32(points[np.argsort(np.arctan2(offsets[:, 1], offsets[:, 0]))])
    lengths = np.linalg.norm(np.roll(ordered, -1, axis=0) - ordered, axis=1)
    if lengths[0] + lengths[2] < lengths[1] + lengths[3]:
        ordered = np.roll(ordered, -1, axis=0)
    if ordered[:2, 1].sum() > ordered[2:, 1].sum():
        ordered = np.roll(ordered, -2, axis=0)
    return ordered if ordered[0, 0] <= ordered[1, 0] else ordered[[1, 0, 3, 2]]


def rectify(frame: Frame, corners: Frame, *, compact: bool = False) -> Frame | None:
    tl, tr, br, bl = order_corners(corners)
    width = round(max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl)))
    height = round(max(np.linalg.norm(br-tr), np.linalg.norm(bl-tl)))
    minimum, maximum = TYPE1A_ASPECT if compact else (1.8, 8)
    if height < 7 or not minimum <= width / height <= maximum or not cv2.isContourConvex(np.float32([tl, tr, br, bl])):
        return None
    target = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    transform = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), target)
    return cv2.warpPerspective(frame, transform, (width, height), borderMode=cv2.BORDER_REPLICATE)


def suppress_stripes(gray: Frame) -> Frame:
    if gray.shape[0] < 9:
        return gray
    signal = np.median(gray, axis=1)
    padded = np.pad(signal, (4, 4), mode="edge")
    baseline = np.median(np.lib.stride_tricks.sliding_window_view(padded, 9), axis=1)
    offset = signal - baseline
    offset = np.where(np.abs(offset) >= 13, np.clip(offset, -38, 38), 0)
    return np.uint8(np.clip(gray.astype(np.float32) - offset[:, None], 0, 255))


def enhance_image(image: Frame, settings: EnhanceOptions) -> Frame:
    if not settings.enabled:
        return image
    yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    gray = yuv[:, :, 0]
    if settings.stripes:
        gray = suppress_stripes(gray)
    if settings.denoise:
        gray = cv2.bilateralFilter(gray, 5, 23, 3)
    if settings.contrast:
        gray = cv2.createCLAHE(clipLimit=1.65, tileGridSize=(6, 4)).apply(gray)
    if settings.sharpen:
        smooth = cv2.GaussianBlur(gray, (0, 0), 0.9)
        gray = cv2.addWeighted(gray, 1.30, smooth, -0.30, 0)
    yuv[:, :, 0] = gray
    return cv2.cvtColor(yuv, cv2.COLOR_YCrCb2BGR)


def quality(crop: Frame) -> float:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    height = gray.shape[0]
    normalized = cv2.resize(gray, (180, 36), interpolation=cv2.INTER_AREA if height > 36 else cv2.INTER_LINEAR)
    sharpness = np.sqrt(cv2.Laplacian(normalized, cv2.CV_32F).var())
    contrast = np.percentile(normalized, 90) - np.percentile(normalized, 10)
    score = 0.4 * min(sharpness / 73, 1) + 0.35 * min(contrast / 125, 1) + 0.25 * min(height / 34, 1)
    return float(score)
