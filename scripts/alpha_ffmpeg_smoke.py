"""Prove bundled capture support and raw conversion without opening a device."""

from pathlib import Path
import re
import subprocess
import sys


def check_runtime(runtime, backend):
    name = "ffmpeg.exe" if backend == "dshow" else "ffmpeg"
    executable = runtime / name
    assert executable.is_file(), executable
    assert (runtime / "ffmpeg-source/COPYING.LGPLv2.1").is_file()
    assert (runtime / "ffmpeg-source/ffmpeg-7.1.3.tar.xz").is_file()
    devices = subprocess.check_output(
        [executable, "-hide_banner", "-nostdin", "-devices"], text=True, timeout=15,
    )
    assert re.search(rf"^\s*D\S*\s+(?:\w+,)*{re.escape(backend)}(?:,\w+)*\s", devices, re.MULTILINE), devices
    converted = subprocess.run(
        [executable, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
         "-pixel_format", "yuyv422", "-video_size", "4x4", "-i", "pipe:0",
         "-frames:v", "1", "-vf", "scale=8:8:force_original_aspect_ratio=decrease,pad=8:8:(ow-iw)/2:(oh-ih)/2", "-pix_fmt", "bgr24",
         "-f", "rawvideo", "pipe:1"],
        input=bytes([128]) * 32, capture_output=True, check=True, timeout=15,
    ).stdout
    assert len(converted) == 8 * 8 * 3, len(converted)
    print(f"Bundled FFmpeg lists {backend}; synthetic raw conversion OK. Hardware: NOT RUN.")


if __name__ == "__main__":
    check_runtime(Path(sys.argv[1]).resolve(), sys.argv[2])
