import json
import shutil
import subprocess as sp
from pathlib import Path
from unittest.mock import patch

import pytest

from src.ffmpeg.composer import VideoComposer

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg not installed",
)

composer = VideoComposer()


@requires_ffmpeg
def test_compose_empty_list(tmp_path):
    output = tmp_path / "out.mp4"
    with pytest.raises(ValueError, match="No clips provided"):
        composer.compose([], output)


@requires_ffmpeg
def test_compose_missing_clip(tmp_path):
    output = tmp_path / "out.mp4"
    missing = tmp_path / "nonexistent.mp4"
    with pytest.raises(FileNotFoundError, match="Clip not found"):
        composer.compose([missing], output)


def test_check_ffmpeg_not_found():
    with patch("src.ffmpeg.composer.shutil.which", return_value=None):
        with pytest.raises(RuntimeError, match="ffmpeg not found"):
            composer.compose([Path("/fake/clip.mp4")], Path("/fake/out.mp4"))


def _make_clip(path: Path, color: str, duration: int = 2, audio: bool = True) -> Path:
    """Generate a dummy clip using ffmpeg lavfi."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c={color}:s=640x480:d={duration}",
    ]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo"]
    cmd += ["-t", str(duration), "-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac"]
    cmd.append(str(path))
    result = sp.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Failed to create dummy clip: {result.stderr}"
    return path


@pytest.fixture
def dummy_clips(tmp_path) -> list[Path]:
    colors = ["red", "green", "blue"]
    return [_make_clip(tmp_path / f"clip_{c}.mp4", c) for c in colors]


@pytest.fixture
def dummy_clip_no_audio(tmp_path) -> Path:
    return _make_clip(tmp_path / "clip_silent.mp4", "yellow", audio=False)


def _ffprobe_info(path: Path) -> dict:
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


@requires_ffmpeg
def test_compose_merges_clips(dummy_clips, tmp_path):
    output = tmp_path / "output" / "merged.mp4"
    result = composer.compose(dummy_clips, output)

    assert result == output
    assert output.exists()

    info = _ffprobe_info(output)

    # Check duration (~6s for 3x 2s clips)
    duration = float(info["format"]["duration"])
    assert 5.5 <= duration <= 6.5, f"Expected ~6s, got {duration}s"

    # Check resolution matches target (1080x1920)
    video_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert int(video_stream["width"]) == 1080
    assert int(video_stream["height"]) == 1920


@requires_ffmpeg
def test_compose_clip_without_audio(dummy_clip_no_audio, tmp_path):
    output = tmp_path / "output" / "silent_merged.mp4"
    result = composer.compose([dummy_clip_no_audio], output)

    assert result == output
    assert output.exists()

    info = _ffprobe_info(output)
    stream_types = {s["codec_type"] for s in info["streams"]}
    assert "video" in stream_types
    assert "audio" in stream_types, "Expected silent audio track to be injected"
