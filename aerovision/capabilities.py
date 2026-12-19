"""Platform support as exposed by this build, not a hardware probe."""

from dataclasses import dataclass
import platform as system_platform
import sys
from typing import Literal

from .native_camera import backend_available


@dataclass(frozen=True)
class StudioCapabilities:
    capture_backend: Literal["v4l2", "dshow", "avfoundation", "files-only"]
    live_preview: bool
    live_recognition: bool
    photo_upload: bool = True
    video_upload: bool = True
    file_replay: bool = True
    remote_processing: bool = False


def studio_capabilities(platform: str | None = None, *, machine: str | None = None) -> StudioCapabilities:
    name = sys.platform if platform is None else platform
    cpu = system_platform.machine() if machine is None else machine
    if name == "linux":
        return StudioCapabilities("v4l2", True, True)
    if name == "win32" and backend_available("dshow"):
        return StudioCapabilities("dshow", True, True)
    if name == "darwin" and cpu.lower() == "x86_64" and backend_available("avfoundation"):
        return StudioCapabilities("avfoundation", True, True)
    return StudioCapabilities("files-only", False, False)
