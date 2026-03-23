"""Tests for Stage2Pipeline and related dataclasses."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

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
