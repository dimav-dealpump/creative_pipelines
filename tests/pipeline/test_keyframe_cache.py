"""Tests for keyframe_cache.extract_keyframe, focusing on the mtime_ns cache key."""
from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from src.pipeline.keyframe_cache import extract_keyframe


def _fake_ffmpeg_ok(out: Path) -> MagicMock:
    """Return a mock subprocess.run that creates *out* as a non-empty file."""

    def _run(cmd, **kwargs):
        out.write_bytes(b"\xff\xd8\xff" + b"\x00" * 100)  # minimal fake JPEG bytes
        m = MagicMock()
        m.returncode = 0
        return m

    return _run


def test_cache_hit_same_mtime(tmp_path: Path) -> None:
    """Calling extract_keyframe twice with the same file returns the cached path."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video-content")
    asset_id = str(uuid.uuid4())
    cache_dir = tmp_path / "cache"

    call_count = 0

    def _run(cmd, **kwargs):
        nonlocal call_count
        call_count += 1
        # Locate the output path (last positional arg)
        out = Path(cmd[-1])
        out.write_bytes(b"\xff\xd8\xff" + b"\x00" * 100)
        m = MagicMock()
        m.returncode = 0
        return m

    with patch("src.pipeline.keyframe_cache.subprocess.run", side_effect=_run):
        p1 = extract_keyframe(asset_id, video, 1.0, cache_dir=cache_dir)
        p2 = extract_keyframe(asset_id, video, 1.0, cache_dir=cache_dir)

    assert p1 is not None
    assert p2 == p1, "second call should return cached path"
    assert call_count == 1, "ffmpeg should only be invoked once when mtime is unchanged"


def test_cache_miss_after_mtime_change(tmp_path: Path) -> None:
    """After bumping mtime (simulating re-ingest), the same asset_id re-extracts."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video-content-v1")
    asset_id = str(uuid.uuid4())
    cache_dir = tmp_path / "cache"

    call_count = 0

    def _run(cmd, **kwargs):
        nonlocal call_count
        call_count += 1
        out = Path(cmd[-1])
        out.write_bytes(b"\xff\xd8\xff" + b"\x00" * 100)
        m = MagicMock()
        m.returncode = 0
        return m

    with patch("src.pipeline.keyframe_cache.subprocess.run", side_effect=_run):
        p1 = extract_keyframe(asset_id, video, 1.0, cache_dir=cache_dir)

    assert p1 is not None
    assert call_count == 1

    # Simulate re-ingest: overwrite content and bump mtime_ns
    video.write_bytes(b"fake-video-content-v2")
    # Bump mtime by at least 1 ns using os.utime with a later time
    stat = video.stat()
    new_mtime = stat.st_mtime + 1.0  # +1 second guarantees a new mtime_ns
    os.utime(video, (stat.st_atime, new_mtime))

    with patch("src.pipeline.keyframe_cache.subprocess.run", side_effect=_run):
        p2 = extract_keyframe(asset_id, video, 1.0, cache_dir=cache_dir)

    assert p2 is not None
    assert p2 != p1, "different mtime_ns should produce a different cache path"
    assert call_count == 2, "ffmpeg must be re-invoked after the source file changes"


def test_missing_video_returns_none(tmp_path: Path) -> None:
    """Missing source video returns None gracefully."""
    result = extract_keyframe(
        str(uuid.uuid4()),
        tmp_path / "nonexistent.mp4",
        0.5,
        cache_dir=tmp_path / "cache",
    )
    assert result is None


def test_cache_filename_includes_mtime_ns(tmp_path: Path) -> None:
    """The cache filename must embed the source file's st_mtime_ns."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video-content")
    mtime_ns = video.stat().st_mtime_ns
    asset_id = str(uuid.uuid4())
    cache_dir = tmp_path / "cache"

    def _run(cmd, **kwargs):
        out = Path(cmd[-1])
        out.write_bytes(b"\xff\xd8\xff" + b"\x00" * 100)
        m = MagicMock()
        m.returncode = 0
        return m

    with patch("src.pipeline.keyframe_cache.subprocess.run", side_effect=_run):
        path = extract_keyframe(asset_id, video, 2.5, cache_dir=cache_dir)

    assert path is not None
    assert str(mtime_ns) in path.name, (
        f"Expected mtime_ns {mtime_ns} in cache filename '{path.name}'"
    )
