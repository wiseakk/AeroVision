"""AeroVision 0.1 Alpha."""

import os


# ONNX Runtime считывает флаг при импорте.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

__version__ = "0.1.0a1"
