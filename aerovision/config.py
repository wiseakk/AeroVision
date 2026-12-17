from pathlib import Path
import tomllib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


ROOT = Path(__file__).resolve().parents[1]
Device = Literal["auto", "cpu", "cuda"]
Cadence = Literal["eco", "balanced", "max"]
DetectorName = Literal["hybrid", "yolox", "geometry"]


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EnhanceOptions(Options):
    enabled: bool = True
    denoise: bool = True
    contrast: bool = True
    sharpen: bool = True
    stripes: bool = False
    perspective: bool = True


class ProcessingOptions(Options):
    device: Device = "auto"
    cadence: Cadence = "balanced"
    detector: DetectorName = "hybrid"
    detection_threshold: float = Field(0.30, ge=0.05, le=0.95)
    recognition_threshold: float = Field(0.55, ge=0, le=1)
    fusion: bool = True
    enhance: EnhanceOptions = Field(default_factory=EnhanceOptions)


class CameraOptions(Options):
    width: int = Field(480, ge=16, le=4096)
    height: int = Field(320, ge=8, le=4096)
    fps: float = Field(25, ge=1, le=240)
    fourcc: str = Field("YUYV", pattern=r"^[A-Za-z0-9 ]{4}$")


class SimulationOptions(Options):
    seed: int = Field(42, ge=0, le=2**32 - 1)
    level: float = Field(0.35, ge=0, le=1)
    downsample: float = Field(0.65, ge=0, le=1)
    noise: float = Field(0.55, ge=0, le=1)
    stripes: float = Field(0.50, ge=0, le=1)
    motion: float = Field(0.60, ge=0, le=1)
    defocus: float = Field(0.45, ge=0, le=1)
    perspective: float = Field(0.65, ge=0, le=1)
    lighting: float = Field(0.55, ge=0, le=1)
    drop: float = Field(0.0, ge=0, le=1)
    blackout: float = Field(0.0, ge=0, le=1)
    frames: int = Field(30, ge=1, le=250)


class BenchmarkOptions(Options):
    seed: int = Field(42, ge=0, le=2**32 - 1)
    clips: int = Field(4, ge=1, le=40)
    frames: int = Field(6, ge=2, le=25)
    levels: list[float] = Field(default_factory=lambda: [0, 0.35, 0.70, 1], min_length=1, max_length=10)
    processing: ProcessingOptions = Field(default_factory=ProcessingOptions)
    simulation: SimulationOptions = Field(default_factory=SimulationOptions)

    @field_validator("levels")
    @classmethod
    def validate_levels(cls, levels: list[float]) -> list[float]:
        if any(not 0 <= level <= 1 for level in levels) or len(set(levels)) != len(levels):
            raise ValueError("Уровни должны быть уникальны и находиться в диапазоне от 0 до 1.")
        return sorted(levels)


class Settings(Options):
    model_dir: Path = ROOT / "models"
    data_dir: Path = ROOT / "data"
    experimental_ocr: Path = ROOT / "exports/ocr-training/compact-ocr.onnx"
    max_upload_mib: int = Field(256, ge=1, le=2048)
    processing: ProcessingOptions = Field(default_factory=ProcessingOptions)
    camera: CameraOptions = Field(default_factory=CameraOptions)

    @classmethod
    def load(cls, path: Path = ROOT / "config.toml"):
        with path.open("rb") as source:
            data = tomllib.load(source)
        settings = cls.model_validate(data)
        settings.model_dir = path.resolve().parent / settings.model_dir
        settings.data_dir = path.resolve().parent / settings.data_dir
        settings.experimental_ocr = path.resolve().parent / settings.experimental_ocr
        return settings
