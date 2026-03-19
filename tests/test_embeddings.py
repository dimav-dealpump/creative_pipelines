"""Tests for src/assets/embeddings.py — asset embedding service."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

# Skip all tests if ffmpeg is not installed
requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg not installed",
)


def _make_test_video(path: Path, duration: float = 3.0, color: str = "red") -> Path:
    """Create a solid-color test video using ffmpeg lavfi."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", f"color=c={color}:s=320x240:d={duration}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    return path


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------


@requires_ffmpeg
def test_extract_frames_count(tmp_path):
    """extract_frames returns the requested number of PIL images."""
    video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
    from src.assets.embeddings import extract_frames

    frames = extract_frames(video, num_frames=3)
    assert len(frames) == 3


@requires_ffmpeg
def test_extract_frames_are_pil_images(tmp_path):
    """Each extracted frame is a PIL Image."""
    from PIL import Image

    video = _make_test_video(tmp_path / "test.mp4", duration=4.0)
    from src.assets.embeddings import extract_frames

    frames = extract_frames(video, num_frames=2)
    for frame in frames:
        assert isinstance(frame, Image.Image)


@requires_ffmpeg
def test_extract_frames_single(tmp_path):
    """Extracting a single frame works."""
    video = _make_test_video(tmp_path / "test.mp4", duration=2.0)
    from src.assets.embeddings import extract_frames

    frames = extract_frames(video, num_frames=1)
    assert len(frames) == 1
