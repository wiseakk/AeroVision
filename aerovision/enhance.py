import cv2
import numpy as np

from .config import EnhanceOptions
from .domain import Frame


def order_corners(points: Frame) -> Frame:
    order = np.argsort(points[:, 1])
    top = points[order[:2]]
    bottom = points[order[2:]]
    return np.float32([top[np.argmin(top[:, 0])], top[np.argmax(top[:, 0])],
                       bottom[np.argmax(bottom[:, 0])], bottom[np.argmin(bottom[:, 0])]])


def rectify(frame: Frame, corners: Frame) -> Frame | None:
    tl, tr, br, bl = order_corners(corners)
    width = round(max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl)))
    height = round(max(np.linalg.norm(br-tr), np.linalg.norm(bl-tl)))
    if height < 7 or not 1.8 <= width / height <= 8:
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
