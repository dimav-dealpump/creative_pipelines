"""Tests for Stage2Pipeline and related dataclasses."""
import tempfile
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline.asset_selector import SegmentAssets
from src.pipeline.brief_processor import ScriptSegment
from src.pipeline.stage2 import (
    SegmentBreakdown,
    SelectedAssetInfo,
    Stage2Pipeline,
    Stage2RenderResult,
)


class TestSelectedAssetInfo:
    def test_fields(self):
        info = SelectedAssetInfo(
            asset_id="abc-123",
            source_video_id="def-456",
            filename="clip_001.mp4",
        )
        assert info.asset_id == "abc-123"
        assert info.source_video_id == "def-456"
        assert info.filename == "clip_001.mp4"


class TestSegmentBreakdown:
    def test_fields(self):
        bd = SegmentBreakdown(
            segment_type="hook",
            duration=3.2,
            asset_count=1,
            avg_content_score=0.82,
            avg_style_score=0.75,
        )
        assert bd.segment_type == "hook"
        assert bd.duration == 3.2
        assert bd.asset_count == 1


class TestStage2RenderResult:
    def test_fields(self):
        result = Stage2RenderResult(
            output_path=Path("output/test.mp4"),
            duration=29.8,
            render_time_seconds=45.0,
            brief_processing_cost=0.002,
            voiceover_cost=0.018,
            total_cost=0.020,
            selected_assets=[
                SelectedAssetInfo("a", "b", "c.mp4"),
            ],
            style_coherence_score=0.74,
            segment_breakdown=[
                SegmentBreakdown("hook", 3.2, 1, 0.82, 0.75),
            ],
        )
        assert result.total_cost == 0.020
        assert len(result.selected_assets) == 1
        assert len(result.segment_breakdown) == 1


def _make_segment(seg_type="body", target_duration=10.0):
    return ScriptSegment(
        segment_text="test",
        segment_type=seg_type,
        target_duration=target_duration,
        visual_search_queries=["q1", "q2"],
        visual_style_hint="bright",
    )


def _make_asset_record(filename="clip.mp4", duration=5.0, file_path="/assets/scenes/clip.mp4"):
    """Create a minimal AssetRecord-like mock."""
    asset = MagicMock()
    asset.id = uuid.uuid4()
    asset.source_video_id = uuid.uuid4()
    asset.filename = filename
    asset.file_path = file_path
    asset.duration_seconds = duration
    return asset


class TestPrepareClips:
    def test_no_trimming_needed(self):
        """When total_duration <= target, clips pass through unchanged."""
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        asset = _make_asset_record("a.mp4", 5.0, "/scenes/a.mp4")
        sa = SegmentAssets(
            segment=_make_segment(target_duration=10.0),
            assets=[asset],
            total_duration=5.0,
            needs_trimming=False,
            avg_content_score=0.8, avg_style_score=0.7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            # Mock exists() to return True for the asset path
            with patch("src.pipeline.stage2.Path.exists", return_value=True):
                clips = pipeline._prepare_clips([sa], Path(tmp))
        assert len(clips) == 1
        assert clips[0] == Path("/scenes/a.mp4")

    @patch("src.pipeline.stage2.subprocess.run")
    def test_trim_last_clip(self, mock_run):
        """When needs_trimming, last clip is trimmed to fit."""
        mock_run.return_value = MagicMock(returncode=0)
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        a1 = _make_asset_record("a.mp4", 5.0, "/scenes/a.mp4")
        a2 = _make_asset_record("b.mp4", 8.0, "/scenes/b.mp4")
        sa = SegmentAssets(
            segment=_make_segment(target_duration=10.0),
            assets=[a1, a2],
            total_duration=13.0,
            needs_trimming=True,
            avg_content_score=0.8, avg_style_score=0.7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.pipeline.stage2.Path.exists", return_value=True):
                clips = pipeline._prepare_clips([sa], Path(tmp))
        assert len(clips) == 2
        assert clips[0] == Path("/scenes/a.mp4")  # untrimmed
        assert clips[1] != Path("/scenes/b.mp4")  # new trimmed path
        # Verify ffmpeg called with -t 5.0 (8.0 - 3.0 overshoot)
        call_args = mock_run.call_args[0][0]
        assert "-t" in call_args
        t_idx = call_args.index("-t")
        assert call_args[t_idx + 1] == "5.000"

    @patch("src.pipeline.stage2.subprocess.run")
    def test_drop_last_clip_if_overshoot_exceeds(self, mock_run):
        """If overshoot >= last clip duration, drop it and trim the new last."""
        mock_run.return_value = MagicMock(returncode=0)
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        a1 = _make_asset_record("a.mp4", 8.0, "/scenes/a.mp4")
        a2 = _make_asset_record("b.mp4", 2.0, "/scenes/b.mp4")
        # total=10, target=5 → overshoot=5 >= b.mp4 (2s) → drop b, overshoot=3, trim a to 5s
        sa = SegmentAssets(
            segment=_make_segment(target_duration=5.0),
            assets=[a1, a2],
            total_duration=10.0,
            needs_trimming=True,
            avg_content_score=0.8, avg_style_score=0.7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.pipeline.stage2.Path.exists", return_value=True):
                clips = pipeline._prepare_clips([sa], Path(tmp))
        assert len(clips) == 1
        call_args = mock_run.call_args[0][0]
        t_idx = call_args.index("-t")
        assert call_args[t_idx + 1] == "5.000"

    def test_multiple_segments_ordered(self):
        """Clips from multiple segments are flattened in order."""
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        a1 = _make_asset_record("hook.mp4", 3.0, "/scenes/hook.mp4")
        a2 = _make_asset_record("body.mp4", 5.0, "/scenes/body.mp4")
        a3 = _make_asset_record("cta.mp4", 4.0, "/scenes/cta.mp4")
        segments = [
            SegmentAssets(segment=_make_segment("hook", 3.0), assets=[a1],
                         total_duration=3.0, needs_trimming=False,
                         avg_content_score=0.8, avg_style_score=0.7),
            SegmentAssets(segment=_make_segment("body", 5.0), assets=[a2],
                         total_duration=5.0, needs_trimming=False,
                         avg_content_score=0.8, avg_style_score=0.7),
            SegmentAssets(segment=_make_segment("cta", 4.0), assets=[a3],
                         total_duration=4.0, needs_trimming=False,
                         avg_content_score=0.8, avg_style_score=0.7),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.pipeline.stage2.Path.exists", return_value=True):
                clips = pipeline._prepare_clips(segments, Path(tmp))
        assert [c.name for c in clips] == ["hook.mp4", "body.mp4", "cta.mp4"]

    def test_missing_clip_raises_file_not_found(self):
        """FileNotFoundError raised when clip file doesn't exist on disk."""
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        asset = _make_asset_record("missing.mp4", 5.0, "/nonexistent/missing.mp4")
        sa = SegmentAssets(
            segment=_make_segment(target_duration=10.0),
            assets=[asset],
            total_duration=5.0,
            needs_trimming=False,
            avg_content_score=0.8, avg_style_score=0.7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(FileNotFoundError, match="Clip missing"):
                pipeline._prepare_clips([sa], Path(tmp))

    @patch("src.pipeline.stage2.subprocess.run")
    def test_ffmpeg_trim_failure_raises(self, mock_run):
        """RuntimeError raised when ffmpeg trim returns non-zero exit code."""
        mock_run.return_value = MagicMock(returncode=1, stderr="ffmpeg error details")
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        asset = _make_asset_record("a.mp4", 8.0, "/scenes/a.mp4")
        sa = SegmentAssets(
            segment=_make_segment(target_duration=5.0),
            assets=[asset],
            total_duration=8.0,
            needs_trimming=True,
            avg_content_score=0.8, avg_style_score=0.7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.pipeline.stage2.Path.exists", return_value=True):
                with pytest.raises(RuntimeError, match="ffmpeg trim failed"):
                    pipeline._prepare_clips([sa], Path(tmp))


class TestStage2PipelineInit:
    def test_injected_deps(self):
        mock_db = MagicMock()
        mock_emb = MagicMock()
        mock_bp = MagicMock()
        mock_as = MagicMock()

        pipeline = Stage2Pipeline(
            database=mock_db,
            embedding_service=mock_emb,
            brief_processor=mock_bp,
            asset_selector=mock_as,
        )
        assert pipeline.database is mock_db
        assert pipeline.embedding_service is mock_emb
        assert pipeline.brief_processor is mock_bp
        assert pipeline.asset_selector is mock_as
        assert pipeline.stage1 is not None

    @patch("src.pipeline.stage2.AssetDatabase")
    @patch("src.pipeline.stage2.EmbeddingService")
    @patch("src.pipeline.stage2.BriefProcessor")
    @patch("src.pipeline.stage2.AssetSelector")
    def test_default_deps_created(self, mock_as_cls, mock_bp_cls, mock_emb_cls, mock_db_cls):
        pipeline = Stage2Pipeline()
        mock_db_cls.assert_called_once()
        mock_emb_cls.assert_called_once()
        mock_bp_cls.assert_called_once()
        mock_as_cls.assert_called_once()
