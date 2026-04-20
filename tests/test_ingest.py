"""Tests for src/assets/ingest.py — asset ingestor."""
from __future__ import annotations

import shutil
import subprocess
import uuid
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.assets.database import SourceVideoRecord
from src.assets.ingest import IngestResult, _enforce_max_duration, _merge_short_scenes


class TestEnforceMaxDuration:
    def test_scenes_under_limit_pass_through(self):
        scenes = [(0.0, 3.0), (3.0, 5.0)]
        result = _enforce_max_duration(scenes, 5.0)
        assert result == [(0.0, 3.0), (3.0, 5.0)]

    def test_scene_over_limit_gets_split(self):
        scenes = [(0.0, 12.0)]
        result = _enforce_max_duration(scenes, 5.0)
        assert len(result) == 3  # 12/5 = 2.4, ceil = 3, each 4s
        assert abs(result[0][0] - 0.0) < 0.01
        assert abs(result[0][1] - 4.0) < 0.01
        assert abs(result[1][0] - 4.0) < 0.01
        assert abs(result[1][1] - 8.0) < 0.01
        assert abs(result[2][0] - 8.0) < 0.01
        assert abs(result[2][1] - 12.0) < 0.01

    def test_scene_exactly_at_limit(self):
        scenes = [(0.0, 5.0)]
        result = _enforce_max_duration(scenes, 5.0)
        assert result == [(0.0, 5.0)]

    def test_zero_max_disables(self):
        scenes = [(0.0, 20.0)]
        result = _enforce_max_duration(scenes, 0)
        assert result == [(0.0, 20.0)]

    def test_mixed_scenes(self):
        scenes = [(0.0, 3.0), (3.0, 15.0), (15.0, 18.0)]
        result = _enforce_max_duration(scenes, 5.0)
        # 3s passes, 12s splits into 3x4s, 3s passes
        assert len(result) == 5


class TestMergeShortScenes:
    def test_scenes_above_min_pass_through(self):
        scenes = [(0.0, 2.0), (2.0, 4.0)]
        result = _merge_short_scenes(scenes, 1.0)
        assert result == [(0.0, 2.0), (2.0, 4.0)]

    def test_short_scene_merged_into_previous(self):
        scenes = [(0.0, 3.0), (3.0, 3.5), (3.5, 6.0)]
        result = _merge_short_scenes(scenes, 1.0)
        # 0.5s scene merged into previous → (0.0, 3.5)
        assert result == [(0.0, 3.5), (3.5, 6.0)]

    def test_first_scene_short_kept(self):
        """First scene can't merge backward, so it stays."""
        scenes = [(0.0, 0.3), (0.3, 3.0)]
        result = _merge_short_scenes(scenes, 1.0)
        assert result == [(0.0, 0.3), (0.3, 3.0)]

    def test_consecutive_short_scenes_merged(self):
        scenes = [(0.0, 3.0), (3.0, 3.4), (3.4, 3.7), (3.7, 6.0)]
        result = _merge_short_scenes(scenes, 1.0)
        # Both short scenes merge into (0.0, 3.7)
        assert result == [(0.0, 3.7), (3.7, 6.0)]

    def test_zero_min_disables(self):
        scenes = [(0.0, 0.1), (0.1, 0.2)]
        result = _merge_short_scenes(scenes, 0)
        assert result == [(0.0, 0.1), (0.1, 0.2)]

    def test_empty_scenes(self):
        result = _merge_short_scenes([], 1.0)
        assert result == []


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


def test_auto_tag_returns_top_tags():
    """auto_tag returns top-3 matching tags based on similarity."""
    from src.assets.ingest import AssetIngestor, AUTO_TAG_DESCRIPTIONS

    mock_db = MagicMock()
    mock_embed = MagicMock()

    ingestor = AssetIngestor(mock_db, mock_embed, "/tmp/test_assets")

    # Mock extract_frames to return 3 dummy frames
    dummy_frame = MagicMock()

    # Mock embed_image: return a vector that's similar to first 3 descriptions
    frame_vec = np.zeros(1152, dtype=np.float32)
    frame_vec[0] = 1.0
    frame_vec = frame_vec / np.linalg.norm(frame_vec)
    mock_embed.embed_image.return_value = frame_vec

    # Mock embed_text: first 3 descriptions get high similarity, rest get low
    def fake_embed_text(text):
        vec = np.zeros(1152, dtype=np.float32)
        idx = AUTO_TAG_DESCRIPTIONS.index(text) if text in AUTO_TAG_DESCRIPTIONS else -1
        if idx < 3:
            vec[0] = 1.0  # high similarity with frame_vec
            vec[1] = 0.1 * idx  # slight variation
        else:
            vec[1] = 1.0  # orthogonal to frame_vec
        return vec / np.linalg.norm(vec)

    mock_embed.embed_text.side_effect = fake_embed_text

    with patch("src.assets.embeddings.extract_frames", return_value=[dummy_frame] * 3):
        tags = ingestor.auto_tag(Path("/fake/video.mp4"))

    assert isinstance(tags, list)
    assert len(tags) <= 3
    assert all(t in AUTO_TAG_DESCRIPTIONS for t in tags)


def test_ingest_file_single_scene(tmp_path):
    """ingest_file with a single-scene video produces one asset."""
    from src.assets.ingest import AssetIngestor, IngestResult

    mock_db = MagicMock()
    mock_embed = MagicMock()

    source_id = uuid.uuid4()
    asset_id = uuid.uuid4()
    mock_db.insert_source_video.return_value = source_id
    mock_db.insert_asset.return_value = asset_id

    # Mock embeddings
    content_emb = np.random.randn(1152).astype(np.float32)
    content_emb /= np.linalg.norm(content_emb)
    style_emb = np.random.randn(149).astype(np.float32)
    style_emb /= np.linalg.norm(style_emb)
    mock_embed.embed_video_representative.return_value = content_emb
    mock_embed.compute_style_vector.return_value = style_emb

    assets_dir = tmp_path / "assets"
    ingestor = AssetIngestor(mock_db, mock_embed, assets_dir)

    # Create a fake video
    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"fake video content")

    # Ensure duplicate check finds nothing
    mock_db.find_source_by_hash.return_value = None

    with (
        patch("src.assets.ingest._ffprobe_metadata") as mock_probe,
        patch("src.assets.ingest._detect_scenes") as mock_scenes,
        patch("src.assets.ingest._split_and_reencode"),
        patch.object(ingestor, "auto_tag", return_value=["urban", "lifestyle_outdoor"]),
    ):
        mock_probe.return_value = {
            "duration_seconds": 5.0,
            "resolution_w": 1920,
            "resolution_h": 1080,
            "fps": 30.0,
            "file_size_bytes": 1000000,
        }
        mock_scenes.return_value = [(0.0, 5.0)]

        result = ingestor.ingest_file(video_path)

    assert isinstance(result, IngestResult)
    assert result.source_video_id == source_id
    assert result.scene_count == 1
    assert len(result.asset_ids) == 1
    assert result.asset_ids[0] == asset_id
    assert result.skipped is False

    # Verify original was copied
    assert (assets_dir / "originals").exists()

    # Verify DB calls
    mock_db.insert_source_video.assert_called_once()
    mock_db.insert_asset.assert_called_once()


def test_ingest_file_multi_scene(tmp_path):
    """ingest_file with multiple scenes produces correct number of assets."""
    from src.assets.ingest import AssetIngestor

    mock_db = MagicMock()
    mock_embed = MagicMock()

    source_id = uuid.uuid4()
    asset_ids = [uuid.uuid4() for _ in range(3)]
    mock_db.insert_source_video.return_value = source_id
    mock_db.insert_asset.side_effect = asset_ids

    content_emb = np.random.randn(1152).astype(np.float32)
    content_emb /= np.linalg.norm(content_emb)
    style_emb = np.random.randn(149).astype(np.float32)
    style_emb /= np.linalg.norm(style_emb)
    mock_embed.embed_video_representative.return_value = content_emb
    mock_embed.compute_style_vector.return_value = style_emb

    assets_dir = tmp_path / "assets"
    ingestor = AssetIngestor(mock_db, mock_embed, assets_dir)

    video_path = tmp_path / "multi.mp4"
    video_path.write_bytes(b"fake video content")

    # Ensure duplicate check finds nothing
    mock_db.find_source_by_hash.return_value = None

    with (
        patch("src.assets.ingest._ffprobe_metadata") as mock_probe,
        patch("src.assets.ingest._detect_scenes") as mock_scenes,
        patch("src.assets.ingest._split_and_reencode"),
        patch.object(ingestor, "auto_tag", return_value=["urban"]),
    ):
        mock_probe.return_value = {
            "duration_seconds": 15.0,
            "resolution_w": 1920,
            "resolution_h": 1080,
            "fps": 30.0,
            "file_size_bytes": 5000000,
        }
        mock_scenes.return_value = [(0.0, 5.0), (5.0, 10.0), (10.0, 15.0)]

        result = ingestor.ingest_file(video_path)

    assert result.scene_count == 3
    assert len(result.asset_ids) == 3
    assert result.asset_ids == asset_ids

    # Each scene should have its own insert_asset call
    assert mock_db.insert_asset.call_count == 3

    # Verify scene start/end times in the asset records
    calls = mock_db.insert_asset.call_args_list
    assert calls[0][0][0].start_sec == pytest.approx(0.0)
    assert calls[0][0][0].end_sec == pytest.approx(5.0)
    assert calls[1][0][0].start_sec == pytest.approx(5.0)
    assert calls[1][0][0].end_sec == pytest.approx(10.0)
    assert calls[2][0][0].start_sec == pytest.approx(10.0)
    assert calls[2][0][0].end_sec == pytest.approx(15.0)

    # Verify scene_index
    assert calls[0][0][0].scene_index == 0
    assert calls[1][0][0].scene_index == 1
    assert calls[2][0][0].scene_index == 2


def test_reingest_source_cleans_up_old_scenes(tmp_path):
    """reingest_source deletes old assets before re-creating, preserving metadata."""
    from src.assets.database import AssetRecord
    from src.assets.ingest import AssetIngestor

    mock_db = MagicMock()
    mock_embed = MagicMock()

    source_id = uuid.uuid4()
    new_asset_id = uuid.uuid4()

    # Setup: source video exists with one old scene that has metadata
    old_source = SourceVideoRecord(
        file_path=str(tmp_path / "assets" / "originals" / f"{source_id}_old.mp4"),
        filename="old.mp4",
        duration_seconds=10.0,
    )
    old_source.id = source_id
    mock_db.get_source_video.return_value = old_source

    # Old asset with scene_type/tags/source metadata to preserve
    old_asset = AssetRecord(
        file_path="/old/scene.mp4",
        filename="scene.mp4",
        scene_type="lifestyle_outdoor",
        tags=["urban", "nature"],
        source="stock_lib",
    )
    mock_db.get_scenes_for_source.return_value = [old_asset]

    mock_db.delete_source_video.return_value = None
    mock_db.insert_source_video.return_value = source_id
    mock_db.insert_asset.return_value = new_asset_id

    content_emb = np.random.randn(1152).astype(np.float32)
    content_emb /= np.linalg.norm(content_emb)
    style_emb = np.random.randn(149).astype(np.float32)
    style_emb /= np.linalg.norm(style_emb)
    mock_embed.embed_video_representative.return_value = content_emb
    mock_embed.compute_style_vector.return_value = style_emb

    assets_dir = tmp_path / "assets"
    ingestor = AssetIngestor(mock_db, mock_embed, assets_dir)

    # Create the original file on disk so reingest can find it
    originals_dir = assets_dir / "originals"
    original_file = originals_dir / f"{source_id}_old.mp4"
    original_file.write_bytes(b"fake video content")

    # Ensure duplicate check finds nothing (reingest always re-creates)
    mock_db.find_source_by_hash.return_value = None

    with (
        patch("src.assets.ingest._ffprobe_metadata") as mock_probe,
        patch("src.assets.ingest._detect_scenes") as mock_scenes,
        patch("src.assets.ingest._split_and_reencode"),
        patch.object(ingestor, "auto_tag", return_value=[]),
    ):
        mock_probe.return_value = {
            "duration_seconds": 10.0,
            "resolution_w": 1920,
            "resolution_h": 1080,
            "fps": 30.0,
            "file_size_bytes": 5000000,
        }
        mock_scenes.return_value = [(0.0, 5.0), (5.0, 10.0)]

        result = ingestor.reingest_source(source_id, scene_threshold=20.0)

    # Should have called cascade delete on old assets
    mock_db.delete_source_video.assert_called_once_with(source_id, cascade=True)
    # Should have re-inserted source and new scenes
    assert result.scene_count == 2
    assert len(result.asset_ids) == 2

    # Verify metadata was preserved from old assets
    insert_calls = mock_db.insert_asset.call_args_list
    assert insert_calls[0][0][0].scene_type == "lifestyle_outdoor"
    assert insert_calls[0][0][0].source == "stock_lib"
    # Tags should include the old tags (urban, nature)
    assert "urban" in insert_calls[0][0][0].tags
    assert "nature" in insert_calls[0][0][0].tags


def test_ingest_directory_finds_videos(tmp_path):
    """ingest_directory walks directory and ingests video files."""
    from src.assets.ingest import AssetIngestor, IngestResult

    mock_db = MagicMock()
    mock_embed = MagicMock()

    assets_dir = tmp_path / "assets"
    ingestor = AssetIngestor(mock_db, mock_embed, assets_dir)

    # Create fake video files
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    (video_dir / "clip1.mp4").write_bytes(b"video1")
    (video_dir / "clip2.mov").write_bytes(b"video2")
    (video_dir / "readme.txt").write_bytes(b"not a video")
    sub_dir = video_dir / "subdir"
    sub_dir.mkdir()
    (sub_dir / "clip3.webm").write_bytes(b"video3")

    fake_result = IngestResult(
        source_video_id=uuid.uuid4(),
        asset_ids=[uuid.uuid4()],
        scene_count=1,
    )

    with patch.object(ingestor, "ingest_file", return_value=fake_result) as mock_ingest:
        results = ingestor.ingest_directory(video_dir, recursive=True)

    # Should have found 3 video files (mp4, mov, webm)
    assert len(results) == 3
    assert mock_ingest.call_count == 3

    # Non-recursive should find only 2
    with patch.object(ingestor, "ingest_file", return_value=fake_result) as mock_ingest:
        results = ingestor.ingest_directory(video_dir, recursive=False)

    assert len(results) == 2


def test_ingest_precut_clips_skips_scene_detection(tmp_path):
    """ingest_precut_clips treats each file as one asset, no scene detection."""
    from src.assets.ingest import AssetIngestor

    mock_db = MagicMock()
    mock_embed = MagicMock()

    source_id = uuid.uuid4()
    asset_id = uuid.uuid4()
    mock_db.insert_source_video.return_value = source_id
    mock_db.insert_asset.return_value = asset_id
    mock_db.find_source_by_hash.return_value = None

    content_emb = np.random.randn(1152).astype(np.float32)
    content_emb /= np.linalg.norm(content_emb)
    style_emb = np.random.randn(149).astype(np.float32)
    style_emb /= np.linalg.norm(style_emb)
    mock_embed.embed_video_representative.return_value = content_emb
    mock_embed.compute_style_vector.return_value = style_emb

    assets_dir = tmp_path / "assets"
    ingestor = AssetIngestor(mock_db, mock_embed, assets_dir)

    # Create fake pre-cut clips
    clips_dir = tmp_path / "precut"
    clips_dir.mkdir()
    (clips_dir / "clip_a.mp4").write_bytes(b"clip a")
    (clips_dir / "clip_b.mp4").write_bytes(b"clip b")

    with (
        patch("src.assets.ingest._ffprobe_metadata") as mock_probe,
        patch("src.assets.ingest._detect_scenes") as mock_scenes,
        patch("src.assets.ingest._split_and_reencode"),
        patch.object(ingestor, "auto_tag", return_value=["product_closeup"]),
    ):
        mock_probe.return_value = {
            "duration_seconds": 3.0,
            "resolution_w": 1080,
            "resolution_h": 1920,
            "fps": 30.0,
            "file_size_bytes": 500000,
        }

        result_ids = ingestor.ingest_precut_clips(
            clips_dir, source="stock_footage", tags=["broll"],
        )

    # Should NOT have called scene detection
    mock_scenes.assert_not_called()

    # Should have created 2 assets (one per clip)
    assert len(result_ids) == 2


def test_get_storage_stats(tmp_path):
    """get_storage_stats returns correct counts and sizes."""
    from src.assets.ingest import AssetIngestor

    mock_db = MagicMock()
    mock_embed = MagicMock()

    assets_dir = tmp_path / "assets"
    ingestor = AssetIngestor(mock_db, mock_embed, assets_dir)

    # Create some fake files
    originals = assets_dir / "originals"
    scenes = assets_dir / "scenes"
    (originals / "vid1.mp4").write_bytes(b"x" * 1000)
    (originals / "vid2.mp4").write_bytes(b"x" * 2000)
    (scenes / "scene1.mp4").write_bytes(b"x" * 500)
    (scenes / "scene2.mp4").write_bytes(b"x" * 500)
    (scenes / "scene3.mp4").write_bytes(b"x" * 500)

    stats = ingestor.get_storage_stats()

    assert stats["originals_count"] == 2
    assert stats["originals_size_gb"] == pytest.approx(3000 / (1024**3), abs=1e-9)
    assert stats["scenes_count"] == 3
    assert stats["scenes_size_gb"] == pytest.approx(1500 / (1024**3), abs=1e-9)
    assert stats["total_size_gb"] == pytest.approx(4500 / (1024**3), abs=1e-9)
    assert stats["avg_scenes_per_source"] == pytest.approx(1.5)


@requires_ffmpeg
def test_split_and_reencode_no_audio(tmp_path):
    """_split_and_reencode handles videos without an audio stream."""
    from src.assets.ingest import _split_and_reencode

    # Create a video WITHOUT audio
    source = tmp_path / "silent.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "color=c=red:s=320x240:d=2:r=30",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-an",  # no audio
            str(source),
        ],
        capture_output=True, text=True, check=True,
    )

    output = tmp_path / "scene_no_audio.mp4"
    _split_and_reencode(source, output, start_sec=0.0, end_sec=1.5)

    assert output.exists()
    assert output.stat().st_size > 0


def test_ingest_file_skips_duplicate(tmp_path):
    """ingest_file returns skipped=True if file hash already exists in source_videos."""
    from src.assets.ingest import AssetIngestor

    mock_db = MagicMock()
    mock_embed = MagicMock()

    existing_id = uuid.uuid4()
    existing_source = SourceVideoRecord(
        file_path="/old/path.mp4",
        filename="path.mp4",
    )
    existing_source.id = existing_id

    # find_source_by_hash returns a match → duplicate
    mock_db.find_source_by_hash.return_value = existing_source

    assets_dir = tmp_path / "assets"
    ingestor = AssetIngestor(mock_db, mock_embed, assets_dir)

    video_path = tmp_path / "already_ingested.mp4"
    video_path.write_bytes(b"duplicate content")

    result = ingestor.ingest_file(video_path)

    assert result.skipped is True
    assert result.source_video_id == existing_id
    assert result.asset_ids == []
    assert result.scene_count == 0

    # Should NOT have tried to insert anything
    mock_db.insert_source_video.assert_not_called()
    mock_db.insert_asset.assert_not_called()


def test_ingest_precut_clips_skips_duplicates(tmp_path):
    """ingest_precut_clips skips clips that are already ingested (by hash)."""
    from src.assets.ingest import AssetIngestor

    mock_db = MagicMock()
    mock_embed = MagicMock()

    source_id = uuid.uuid4()
    asset_id = uuid.uuid4()
    mock_db.insert_source_video.return_value = source_id
    mock_db.insert_asset.return_value = asset_id

    content_emb = np.random.randn(1152).astype(np.float32)
    content_emb /= np.linalg.norm(content_emb)
    style_emb = np.random.randn(149).astype(np.float32)
    style_emb /= np.linalg.norm(style_emb)
    mock_embed.embed_video_representative.return_value = content_emb
    mock_embed.compute_style_vector.return_value = style_emb

    assets_dir = tmp_path / "assets"
    ingestor = AssetIngestor(mock_db, mock_embed, assets_dir)

    clips_dir = tmp_path / "precut"
    clips_dir.mkdir()
    (clips_dir / "new_clip.mp4").write_bytes(b"new content")
    (clips_dir / "old_clip.mp4").write_bytes(b"already ingested")

    # First clip: not found → ingest. Second clip: found → skip.
    existing_source = SourceVideoRecord(file_path="/old.mp4", filename="old.mp4")
    existing_source.id = uuid.uuid4()
    mock_db.find_source_by_hash.side_effect = [None, existing_source]

    with (
        patch("src.assets.ingest._ffprobe_metadata") as mock_probe,
        patch("src.assets.ingest._split_and_reencode"),
        patch.object(ingestor, "auto_tag", return_value=[]),
    ):
        mock_probe.return_value = {
            "duration_seconds": 3.0,
            "resolution_w": 1080,
            "resolution_h": 1920,
            "fps": 30.0,
            "file_size_bytes": 500000,
        }

        result_ids = ingestor.ingest_precut_clips(clips_dir, tags=["broll"])

    # Only 1 new asset (the other was skipped)
    assert len(result_ids) == 1
    assert mock_db.insert_source_video.call_count == 1


class TestDriveIngestion:
    """Tests for Drive-specific ingestion methods."""

    def _make_ingestor(self, tmp_path, drive_connector=None):
        db = MagicMock()
        db.get_source_by_drive_id.return_value = None
        db.insert_source_video.return_value = uuid.uuid4()
        db.insert_asset.return_value = uuid.uuid4()

        embedding = MagicMock()
        embedding.embed_video_representative.return_value = np.zeros(1152, dtype=np.float32)
        embedding.compute_style_vector.return_value = np.zeros(149, dtype=np.float32)
        embedding.embed_text.return_value = np.zeros(1152, dtype=np.float32)
        embedding.embed_image.return_value = np.zeros(1152, dtype=np.float32)

        from src.assets.ingest import AssetIngestor
        return AssetIngestor(
            db=db, embedding_service=embedding,
            assets_dir=tmp_path / "assets", drive_connector=drive_connector,
        )

    def test_ingest_from_drive_raises_without_connector(self, tmp_path):
        ingestor = self._make_ingestor(tmp_path, drive_connector=None)
        with pytest.raises(ValueError, match="DriveConnector"):
            ingestor.ingest_from_drive("file123")

    def test_ingest_from_drive_skips_existing(self, tmp_path):
        drive = MagicMock()
        ingestor = self._make_ingestor(tmp_path, drive_connector=drive)
        existing = MagicMock()
        existing.id = uuid.uuid4()
        ingestor.db.get_source_by_drive_id.return_value = existing
        result = ingestor.ingest_from_drive("file123")
        assert result.skipped is True
        assert result.source_video_id == existing.id
        drive.download_to_temp.assert_not_called()

    @requires_ffmpeg
    def test_ingest_from_drive_full_flow(self, tmp_path):
        from src.assets.drive import DriveVideoInfo
        video_path = tmp_path / "temp_download" / "test.mp4"
        video_path.parent.mkdir(parents=True)
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "color=c=red:s=1080x1920:d=2:r=30",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video_path),
        ], capture_output=True, text=True, check=True)

        drive = MagicMock()
        drive.get_file_info.return_value = DriveVideoInfo(
            file_id="drive_abc", name="test.mp4", mime_type="video/mp4",
            size_bytes=video_path.stat().st_size, folder_id="folder1",
            folder_path="Assets/Raw", modified_time=datetime(2026, 1, 1),
            already_ingested=False,
        )
        drive.download_to_temp.return_value = video_path

        ingestor = self._make_ingestor(tmp_path, drive_connector=drive)
        ingestor.auto_tag = MagicMock(return_value=["test_tag"])

        result = ingestor.ingest_from_drive("drive_abc", tags=["test"], source="Google Drive")
        assert result.skipped is False
        assert result.scene_count >= 1
        insert_call = ingestor.db.insert_source_video.call_args[0][0]
        assert insert_call.file_path == "drive://drive_abc"
        assert insert_call.drive_file_id == "drive_abc"
        assert insert_call.drive_folder_id == "folder1"
        assert insert_call.metadata.get("file_hash") is not None

    @requires_ffmpeg
    def test_ingest_from_drive_cleans_temp_on_error(self, tmp_path):
        from src.assets.drive import DriveVideoInfo
        video_path = tmp_path / "temp_download" / "test.mp4"
        video_path.parent.mkdir(parents=True)
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", "color=c=red:s=1080x1920:d=1:r=30",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video_path),
        ], capture_output=True, text=True, check=True)

        drive = MagicMock()
        drive.get_file_info.return_value = DriveVideoInfo(
            file_id="drive_err", name="test.mp4", mime_type="video/mp4",
            size_bytes=1000, folder_id="f1", folder_path="Assets",
            modified_time=datetime(2026, 1, 1), already_ingested=False,
        )
        drive.download_to_temp.return_value = video_path

        ingestor = self._make_ingestor(tmp_path, drive_connector=drive)
        ingestor.db.insert_source_video.side_effect = RuntimeError("DB error")

        with pytest.raises(RuntimeError, match="DB error"):
            ingestor.ingest_from_drive("drive_err")
        assert not video_path.parent.exists()

    def test_ingest_from_drive_with_force_deletes_existing(self, tmp_path):
        from src.assets.drive import DriveVideoInfo
        drive = MagicMock()
        existing = MagicMock()
        existing.id = uuid.uuid4()

        ingestor = self._make_ingestor(tmp_path, drive_connector=drive)
        ingestor.db.get_source_by_drive_id.return_value = existing

        video_path = tmp_path / "temp" / "test.mp4"
        video_path.parent.mkdir(parents=True)
        video_path.write_bytes(b"fake video data")

        drive.get_file_info.return_value = DriveVideoInfo(
            file_id="drive_force", name="test.mp4", mime_type="video/mp4",
            size_bytes=100, folder_id="f1", folder_path="Assets",
            modified_time=datetime(2026, 1, 1), already_ingested=True,
        )
        drive.download_to_temp.return_value = video_path

        try:
            ingestor.ingest_from_drive("drive_force", force=True)
        except Exception:
            pass
        ingestor.db.delete_source_video.assert_called_once_with(existing.id, cascade=True)

    def test_ingest_drive_folder_partial_failure(self, tmp_path):
        from src.assets.drive import DriveVideoInfo
        drive = MagicMock()
        drive.list_videos.return_value = [
            DriveVideoInfo(
                file_id=f"v{i}", name=f"v{i}.mp4", mime_type="video/mp4",
                size_bytes=1000, folder_id="f1", folder_path="Assets",
                modified_time=datetime(2026, 1, 1), already_ingested=False,
            )
            for i in range(3)
        ]

        ingestor = self._make_ingestor(tmp_path, drive_connector=drive)

        call_log = []
        def tracked_ingest(file_id, **kwargs):
            call_log.append(file_id)
            if file_id == "v1":
                raise RuntimeError("v1 failed")
            return IngestResult(source_video_id=uuid.uuid4(), scene_count=1)
        ingestor.ingest_from_drive = tracked_ingest

        results = ingestor.ingest_drive_folder(folder_id="f1", recursive=False)
        assert len(results) == 2
        assert len(call_log) == 3


# ---------------------------------------------------------------------------
# Task 7: captioner splice tests
# ---------------------------------------------------------------------------

def _make_stub_embeddings():
    """Return a MagicMock embedding service whose embed_asset_full returns a
    well-formed AssetEmbeddings (prevents AttributeError in the scene loop)."""
    from src.assets.embeddings import AssetEmbeddings

    mock_embed = MagicMock()
    content_emb = np.zeros(1152, dtype=np.float32)
    content_emb[0] = 1.0
    style_emb = np.zeros(149, dtype=np.float32)
    style_emb[0] = 1.0
    kf_emb = np.zeros(1152, dtype=np.float32)
    kf_emb[0] = 1.0
    kf_style = np.zeros(149, dtype=np.float32)
    kf_style[0] = 1.0
    mock_embed.embed_asset_full.return_value = AssetEmbeddings(
        content_embedding=content_emb,
        style_embedding=style_emb,
        keyframe_embeddings=[kf_emb, kf_emb, kf_emb],
        keyframe_style_embeddings=[kf_style, kf_style, kf_style],
        keyframe_timestamps=[0.5, 1.5, 2.5],
    )
    # embed_text is called by _caption_and_embed to embed the caption string
    caption_emb = np.zeros(1152, dtype=np.float32)
    caption_emb[1] = 1.0
    mock_embed.embed_text.return_value = caption_emb
    return mock_embed


def _run_ingest_file_with_captioner(tmp_path, captioner):
    """Helper: run ingest_file with a given captioner and return (ingestor, mock_db, result)."""
    from src.assets.ingest import AssetIngestor
    from unittest.mock import patch

    mock_db = MagicMock()
    source_id = uuid.uuid4()
    asset_id = uuid.uuid4()
    mock_db.insert_source_video.return_value = source_id
    mock_db.insert_asset.return_value = asset_id
    mock_db.find_source_by_hash.return_value = None
    mock_db.list_characters.return_value = []

    mock_embed = _make_stub_embeddings()

    # Stub PIL frames returned by extract_frames inside the captioner splice
    fake_pil_frames = [MagicMock(), MagicMock(), MagicMock()]

    assets_dir = tmp_path / "assets"
    ingestor = AssetIngestor(
        db=mock_db,
        embedding_service=mock_embed,
        assets_dir=assets_dir,
        captioner=captioner,
    )

    video = tmp_path / "t.mp4"
    video.write_bytes(b"fake")

    with (
        patch("src.assets.ingest._ffprobe_metadata") as mock_probe,
        patch("src.assets.ingest._detect_scenes") as mock_scenes,
        patch("src.assets.ingest._split_and_reencode"),
        patch("src.assets.embeddings.extract_frames", return_value=fake_pil_frames),
        patch.object(ingestor, "auto_tag", return_value=[]),
    ):
        mock_probe.return_value = {
            "duration_seconds": 5.0,
            "resolution_w": 1920,
            "resolution_h": 1080,
            "fps": 30.0,
            "file_size_bytes": 1000000,
        }
        mock_scenes.return_value = [(0.0, 5.0)]
        result = ingestor.ingest_file(video)

    return ingestor, mock_db, mock_embed, result


def test_ingest_file_calls_captioner_for_each_scene(tmp_path):
    """When a captioner is injected, each scene's AssetRecord carries
    caption_text + caption_embedding."""
    captioner = MagicMock()
    captioner.caption_asset.return_value = "a person walks in a park"
    captioner.total_cost_usd = 0.0

    _, mock_db, mock_embed, result = _run_ingest_file_with_captioner(tmp_path, captioner)

    # Captioner called once per scene
    assert captioner.caption_asset.call_count == len(result.asset_ids)

    # The AssetRecord passed to insert_asset must carry caption fields
    calls = mock_db.insert_asset.call_args_list
    assert len(calls) == len(result.asset_ids)
    for call in calls:
        record = call[0][0]
        assert record.caption_text == "a person walks in a park"
        assert record.caption_embedding is not None
        # embed_text must have been called to produce the caption embedding
    assert mock_embed.embed_text.call_count == len(result.asset_ids)


def test_ingest_file_leaves_captions_null_when_no_captioner(tmp_path):
    """Invariant #2: missing captioner is graceful; assets insert with NULL captions."""
    _, mock_db, _, result = _run_ingest_file_with_captioner(tmp_path, captioner=None)

    assert len(result.asset_ids) > 0
    for call in mock_db.insert_asset.call_args_list:
        record = call[0][0]
        assert record.caption_text is None
        assert record.caption_embedding is None


def test_ingest_file_continues_when_captioner_raises(tmp_path, caplog):
    """Invariant #2: a captioner failure does NOT abort ingest; row inserts with
    NULL captions and the failure is logged."""
    import logging

    captioner = MagicMock()
    captioner.caption_asset.side_effect = RuntimeError("gemini down")
    captioner.total_cost_usd = 0.0

    with caplog.at_level(logging.ERROR, logger="src.assets.ingest"):
        _, mock_db, _, result = _run_ingest_file_with_captioner(tmp_path, captioner)

    assert len(result.asset_ids) > 0
    for call in mock_db.insert_asset.call_args_list:
        record = call[0][0]
        assert record.caption_text is None

    # The failure must be logged (ERROR level, containing "captioner failed")
    matching = [r for r in caplog.records if "captioner failed" in r.message.lower()]
    assert matching, f"Expected 'captioner failed' log; got: {[r.message for r in caplog.records]}"
