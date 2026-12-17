"""Platform support as exposed by this build, not a hardware probe."""

from dataclasses import dataclass
import sys
from typing import Literal


@dataclass(frozen=True)
class StudioCapabilities:
    capture_backend: Literal["v4l2", "dshow", "files-only"]
    live_preview: bool
    live_recognition: bool
    photo_upload: bool = True
    video_upload: bool = True
    file_replay: bool = True
    remote_processing: bool = False


def studio_capabilities(platform: str | None = None) -> StudioCapabilities:
    name = sys.platform if platform is None else platform
    if name == "linux":
        return StudioCapabilities("v4l2", True, True)
    if name == "win32":
        return StudioCapabilities("dshow", True, False)
    # Intel macOS uses the tested file-only path; AVFoundation is not enabled.
    return StudioCapabilities("files-only", False, False)
