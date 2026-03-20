"""Tests for src/assets/ingest.py — asset ingestor."""
from __future__ import annotations

import shutil
import subprocess
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.assets.database import SourceVideoRecord
from src.assets.ingest import IngestResult


def test_ingest_result_defaults():
    """IngestResult has expected fields."""
    sid = uuid.uuid4()
    result = IngestResult(
        source_video_id=sid,
        asset_ids=[uuid.uuid4()],
        scene_count=1,
        skipped=False,
    )
    assert result.source_video_id == sid
    assert len(result.asset_ids) == 1
    assert result.scene_count == 1
    assert result.skipped is False


def test_ingest_result_skipped():
    """IngestResult can represent a skipped ingest."""
    sid = uuid.uuid4()
    result = IngestResult(
        source_video_id=sid,
        asset_ids=[],
        scene_count=0,
        skipped=True,
    )
    assert result.skipped is True
    assert result.asset_ids == []


requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg not installed",
)


@requires_ffmpeg
def test_ffprobe_metadata(tmp_path):
    """_ffprobe_metadata extracts duration, resolution, fps, file_size."""
    from src.assets.ingest import _ffprobe_metadata

    video_path = tmp_path / "test.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "color=c=red:s=1280x720:d=2:r=30",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )

    meta = _ffprobe_metadata(video_path)
    assert abs(meta["duration_seconds"] - 2.0) < 0.5
    assert meta["resolution_w"] == 1280
    assert meta["resolution_h"] == 720
    assert abs(meta["fps"] - 30.0) < 1.0
    assert meta["file_size_bytes"] > 0


@requires_ffmpeg
def test_detect_scenes_single_scene(tmp_path):
    """A solid-color video has no scene cuts → returns one scene spanning the whole video."""
    from src.assets.ingest import _detect_scenes

    video_path = tmp_path / "solid.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "color=c=blue:s=320x240:d=3:r=30",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )

    scenes = _detect_scenes(video_path, threshold=27.0)
    assert len(scenes) == 1
    assert scenes[0][0] == pytest.approx(0.0, abs=0.1)
    assert scenes[0][1] == pytest.approx(3.0, abs=0.5)


@requires_ffmpeg
def test_split_and_reencode(tmp_path):
    """_split_and_reencode creates a re-encoded clip at the output path."""
    from src.assets.ingest import _split_and_reencode

    source = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "color=c=green:s=640x480:d=3:r=24",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(source),
        ],
        capture_output=True, text=True, check=True,
    )

    output = tmp_path / "scene_000.mp4"
    _split_and_reencode(source, output, start_sec=0.0, end_sec=2.0)

    assert output.exists()
    assert output.stat().st_size > 0
