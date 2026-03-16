# tests/conftest.py
import json
import shutil
import subprocess as sp
from pathlib import Path

import pytest

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg not installed",
)


def make_clip(path: Path, color: str, duration: int = 2, audio: bool = True) -> Path:
    """Generate a dummy clip using ffmpeg lavfi."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c={color}:s=640x480:d={duration}",
    ]
    if audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
    cmd += ["-t", str(duration), "-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac"]
    cmd.append(str(path))
    result = sp.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Failed to create dummy clip: {result.stderr}"
    return path


def ffprobe_info(path: Path) -> dict:
    """Get duration, width, height from ffprobe."""
    result = sp.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"ffprobe failed: {result.stderr}"
    return json.loads(result.stdout)
