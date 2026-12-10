"""Локальное исследование OCR с отключённой телеметрией ONNX Runtime."""

import os

os.environ["ORT_DISABLE_TELEMETRY"] = "1"
