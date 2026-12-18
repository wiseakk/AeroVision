"""AeroVision Studio."""

import os


# ONNX Runtime считывает флаг при импорте.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
# Таймер ожидания кадра OpenCV V4L2. Native MMAP использует собственный таймер.
os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "2")
# Загруженные видео декодируются как локальные контейнеры, без демультиплексоров плейлистов.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "protocol_whitelist;file|format_whitelist;avi,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,"
    "mpeg,mpegts,ogg,flv,asf,h264,hevc,mjpeg"
)

__version__ = "1.0.0rc1"
