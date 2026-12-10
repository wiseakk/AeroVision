"""AeroVision Studio."""

import os


# ONNX Runtime считывает флаг при импорте.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

__version__ = "0.6.0"
