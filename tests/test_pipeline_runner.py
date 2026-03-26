"""Tests for src/ui/pipeline_runner.py."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def _make_runner():
    """Create PipelineRunner with all heavy dependencies mocked."""
    with patch("src.ui.pipeline_runner.AssetDatabase") as MockDB, \
         patch("src.ui.pipeline_runner.EmbeddingService") as MockEmb, \
         patch("src.ui.pipeline_runner.BriefProcessor") as MockBP, \
         patch("src.ui.pipeline_runner.AssetSelector") as MockAS, \
         patch("src.ui.pipeline_runner.Stage1Pipeline") as MockS1, \
         patch("src.ui.pipeline_runner.AssetIngestor") as MockIngestor:
        from src.ui.pipeline_runner import PipelineRunner
        runner = PipelineRunner()
        return runner, {
            "db": MockDB.return_value,
            "emb": MockEmb.return_value,
            "bp": MockBP.return_value,
            "selector": MockAS.return_value,
            "stage1": MockS1.return_value,
            "ingestor": MockIngestor.return_value,
        }


# ------------------------------------------------------------------
# Init / close
# ------------------------------------------------------------------

class TestInit:
    def test_creates_without_error(self):
        runner, _ = _make_runner()
        assert runner is not None

    def test_close_calls_db_close(self):
        runner, mocks = _make_runner()
        runner.close()
        mocks["db"].close.assert_called_once()

    def test_close_swallows_exception(self):
        runner, mocks = _make_runner()
        mocks["db"].close.side_effect = RuntimeError("boom")
        runner.close()  # should not raise


# ------------------------------------------------------------------
# Option accessors
# ------------------------------------------------------------------

class TestOptionAccessors:
    def test_get_caption_presets(self):
        runner, _ = _make_runner()
        presets = runner.get_caption_presets()
        assert "bold_white" in presets
        assert "yellow_highlight" in presets
        assert "minimal_clean" in presets
        assert "word_highlight" in presets

    def test_get_transition_types(self):
        runner, _ = _make_runner()
        types = runner.get_transition_types()
        assert "dissolve" in types
        assert "fade" in types

    def test_get_voice_options(self):
        runner, _ = _make_runner()
        voices = runner.get_voice_options()
        assert "Test Voice" in voices
        assert voices["Test Voice"] == "8PPRuSWFeWFHOif8A4dJ"

    def test_voice_options_returns_copy(self):
        runner, _ = _make_runner()
        v1 = runner.get_voice_options()
        v1["New Voice"] = "xxx"
        v2 = runner.get_voice_options()
        assert "New Voice" not in v2

    def test_asset_count_delegates(self):
        runner, mocks = _make_runner()
        mocks["db"].count.return_value = 42
        assert runner.asset_count() == 42


# ------------------------------------------------------------------
# Delegation methods
# ------------------------------------------------------------------

class TestDelegation:
    def test_process_brief_delegates(self):
        runner, mocks = _make_runner()
        brief = MagicMock()
        runner.process_brief(brief)
        mocks["bp"].process.assert_called_once_with(brief)

    def test_select_assets_delegates(self):
        runner, mocks = _make_runner()
        segments = MagicMock()
        style = MagicMock()
        runner.select_assets(segments, style)
        mocks["selector"].select.assert_called_once_with(
            segments, style, runner.database, runner.embedding_service,
        )

    def test_list_assets_delegates(self):
        runner, mocks = _make_runner()
        runner.list_assets(page=2, page_size=10)
        mocks["db"].list_assets.assert_called_once_with(page=2, page_size=10)

    def test_list_source_videos_delegates(self):
        runner, mocks = _make_runner()
        runner.list_source_videos()
        mocks["db"].list_source_videos.assert_called_once()

    def test_get_scenes_for_source_delegates(self):
        runner, mocks = _make_runner()
        from uuid import uuid4
        sid = uuid4()
        runner.get_scenes_for_source(sid)
        mocks["db"].get_scenes_for_source.assert_called_once_with(sid)

    def test_search_assets_delegates(self):
        runner, mocks = _make_runner()
        import numpy as np
        fake_emb = np.zeros(512)
        mocks["emb"].embed_text.return_value = fake_emb
        runner.search_assets("cool sunset", tags=["nature"], limit=5)
        mocks["emb"].embed_text.assert_called_once_with("cool sunset")
        mocks["db"].search_by_content.assert_called_once_with(
            fake_emb, limit=5, filters={"tags": ["nature"]},
        )

    def test_search_assets_no_tags(self):
        runner, mocks = _make_runner()
        import numpy as np
        mocks["emb"].embed_text.return_value = np.zeros(512)
        runner.search_assets("query")
        mocks["db"].search_by_content.assert_called_once_with(
            mocks["emb"].embed_text.return_value, limit=20, filters=None,
        )

    def test_ingest_file_delegates(self):
        runner, mocks = _make_runner()
        runner.ingest_file(Path("test.mp4"), scene_type="test", tags=["a"], threshold=30.0)
        mocks["ingestor"].ingest_file.assert_called_once_with(
            Path("test.mp4"),
            scene_type="test",
            tags=["a"],
            source=None,
            scene_threshold=30.0,
        )

    def test_ingest_directory_delegates(self):
        runner, mocks = _make_runner()
        runner.ingest_directory(Path("/videos"), source="campaign")
        mocks["ingestor"].ingest_directory.assert_called_once_with(
            Path("/videos"),
            recursive=False,
            scene_type=None,
            tags=None,
            source="campaign",
            scene_threshold=27.0,
        )

    def test_ingest_precut_clips_delegates(self):
        runner, mocks = _make_runner()
        runner.ingest_precut_clips(Path("/clips"), tags=["b"])
        mocks["ingestor"].ingest_precut_clips.assert_called_once_with(
            Path("/clips"), tags=["b"], source=None,
        )

    def test_reingest_source_delegates(self):
        runner, mocks = _make_runner()
        from uuid import uuid4
        sid = uuid4()
        runner.reingest_source(sid, threshold=20.0)
        mocks["ingestor"].reingest_source.assert_called_once_with(
            sid, scene_threshold=20.0,
        )

    def test_get_storage_stats_delegates(self):
        runner, mocks = _make_runner()
        mocks["ingestor"].get_storage_stats.return_value = {"total_bytes": 100}
        assert runner.get_storage_stats() == {"total_bytes": 100}


# ------------------------------------------------------------------
# _prepare_clips
# ------------------------------------------------------------------

def _make_asset(file_path: str, duration: float = 5.0, filename: str = "clip.mp4"):
    """Create a mock AssetRecord."""
    asset = MagicMock()
    asset.file_path = file_path
    asset.duration_seconds = duration
    asset.filename = filename
    asset.id = "fake-id"
    return asset


def _make_segment_assets(
    assets: list,
    total_duration: float,
    target_duration: float,
    needs_trimming: bool = False,
):
    """Create a mock SegmentAssets."""
    sa = MagicMock()
    sa.assets = assets
    sa.total_duration = total_duration
    sa.needs_trimming = needs_trimming
    sa.segment = MagicMock()
    sa.segment.target_duration = target_duration
    return sa


class TestPrepareClips:
    def test_no_trimming_returns_paths(self, tmp_path):
        runner, _ = _make_runner()
        clip_file = tmp_path / "clip.mp4"
        clip_file.write_text("fake")

        asset = _make_asset(str(clip_file))
        sa = _make_segment_assets([asset], total_duration=5.0, target_duration=5.0)

        result = runner._prepare_clips([sa], tmp_path)
        assert result == [clip_file]

    def test_empty_assets_raises(self, tmp_path):
        runner, _ = _make_runner()
        sa = _make_segment_assets([], total_duration=0, target_duration=5.0)

        with pytest.raises(ValueError, match="Segment 0 has no assets"):
            runner._prepare_clips([sa], tmp_path)

    def test_missing_clip_raises(self, tmp_path):
        runner, _ = _make_runner()
        asset = _make_asset("/nonexistent/clip.mp4")
        sa = _make_segment_assets([asset], total_duration=5.0, target_duration=5.0)

        with pytest.raises(FileNotFoundError, match="Clip missing"):
            runner._prepare_clips([sa], tmp_path)

    def test_trimming_drops_excess_clips(self, tmp_path):
        runner, _ = _make_runner()
        c1 = tmp_path / "c1.mp4"
        c1.write_text("fake")
        c2 = tmp_path / "c2.mp4"
        c2.write_text("fake")

        a1 = _make_asset(str(c1), duration=5.0, filename="c1.mp4")
        a2 = _make_asset(str(c2), duration=3.0, filename="c2.mp4")

        # total=8, target=5 => overshoot=3, drop a2 (3.0 >= 3.0)
        sa = _make_segment_assets(
            [a1, a2], total_duration=8.0, target_duration=5.0, needs_trimming=True,
        )

        result = runner._prepare_clips([sa], tmp_path)
        assert result == [c1]

    @patch("src.ui.pipeline_runner.subprocess.run")
    def test_trimming_trims_last_clip(self, mock_run, tmp_path):
        runner, _ = _make_runner()
        c1 = tmp_path / "c1.mp4"
        c1.write_text("fake")

        a1 = _make_asset(str(c1), duration=5.0, filename="c1.mp4")

        # total=5, target=3 => overshoot=2, trim last clip to 3.0s
        sa = _make_segment_assets(
            [a1], total_duration=5.0, target_duration=3.0, needs_trimming=True,
        )

        mock_run.return_value = MagicMock(returncode=0)

        result = runner._prepare_clips([sa], tmp_path)
        assert len(result) == 1
        assert "trimmed" in str(result[0])

        # Verify ffmpeg was called with correct duration
        call_args = mock_run.call_args[0][0]
        t_idx = call_args.index("-t")
        assert call_args[t_idx + 1] == "3.000"

    @patch("src.ui.pipeline_runner.subprocess.run")
    def test_ffmpeg_failure_raises(self, mock_run, tmp_path):
        runner, _ = _make_runner()
        c1 = tmp_path / "c1.mp4"
        c1.write_text("fake")

        a1 = _make_asset(str(c1), duration=5.0, filename="c1.mp4")
        sa = _make_segment_assets(
            [a1], total_duration=5.0, target_duration=3.0, needs_trimming=True,
        )

        mock_run.return_value = MagicMock(returncode=1, stderr="error details")

        with pytest.raises(RuntimeError, match="ffmpeg trim failed"):
            runner._prepare_clips([sa], tmp_path)

    def test_no_duration_raises_on_trim(self, tmp_path):
        runner, _ = _make_runner()
        asset = _make_asset(str(tmp_path / "x.mp4"), duration=None, filename="x.mp4")
        sa = _make_segment_assets(
            [asset], total_duration=5.0, target_duration=3.0, needs_trimming=True,
        )

        with pytest.raises(ValueError, match="no duration_seconds"):
            runner._prepare_clips([sa], tmp_path)
