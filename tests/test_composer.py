from pathlib import Path
from unittest.mock import patch

import pytest

from src.ffmpeg.composer import VideoComposer
from tests.conftest import ffprobe_info, make_clip, requires_ffmpeg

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


@pytest.fixture
def dummy_clips(tmp_path) -> list[Path]:
    colors = ["red", "green", "blue"]
    return [make_clip(tmp_path / f"clip_{c}.mp4", c) for c in colors]


@pytest.fixture
def dummy_clip_no_audio(tmp_path) -> Path:
    return make_clip(tmp_path / "clip_silent.mp4", "yellow", audio=False)


@requires_ffmpeg
def test_compose_merges_clips(dummy_clips, tmp_path):
    output = tmp_path / "output" / "merged.mp4"
    result = composer.compose(dummy_clips, output)

    assert result == output
    assert output.exists()

    info = ffprobe_info(output)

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

    info = ffprobe_info(output)
    stream_types = {s["codec_type"] for s in info["streams"]}
    assert "video" in stream_types
    assert "audio" in stream_types, "Expected silent audio track to be injected"
