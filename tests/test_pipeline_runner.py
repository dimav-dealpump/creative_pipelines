"""Tests for src/ui/pipeline_runner.py."""
from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ffmpeg.transitions import TransitionEffect, TransitionType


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

    def test_get_voice_options_loads_from_json(self):
        runner, _ = _make_runner()
        voices = runner.get_voice_options()
        # Should have many voices, not just 1
        assert len(voices) > 1
        # Each value is a voice_id string
        for name, vid in voices.items():
            assert isinstance(name, str) and name
            assert isinstance(vid, str) and vid

    def test_voice_options_returns_copy(self):
        runner, _ = _make_runner()
        v1 = runner.get_voice_options()
        v1["Fake"] = "xxx"
        v2 = runner.get_voice_options()
        assert "Fake" not in v2

    def test_get_voice_meta_returns_metadata(self):
        runner, _ = _make_runner()
        from src.ui.pipeline_runner import get_voice_meta
        voices = runner.get_voice_options()
        first_name = next(iter(voices))
        meta = get_voice_meta(first_name)
        assert meta is not None
        assert "voice_id" in meta
        assert "description" in meta
        assert "preview_url" in meta

    def test_get_voice_meta_unknown_returns_none(self):
        from src.ui.pipeline_runner import get_voice_meta
        assert get_voice_meta("Nonexistent Voice 999") is None

    def test_asset_count_delegates(self):
        runner, mocks = _make_runner()
        mocks["db"].count.return_value = 42
        assert runner.asset_count() == 42

    def test_get_voice_style_options(self):
        runner, _ = _make_runner()
        styles = runner.get_voice_style_options()
        assert isinstance(styles, dict)
        assert len(styles) >= 10
        assert "Auto (LLM decides)" in styles
        assert styles["Auto (LLM decides)"] == "auto"
        assert "Energetic & Upbeat" in styles
        assert styles["Energetic & Upbeat"] == "energetic"

    def test_voice_style_options_returns_copy(self):
        runner, _ = _make_runner()
        s1 = runner.get_voice_style_options()
        s1["Fake"] = "xxx"
        s2 = runner.get_voice_style_options()
        assert "Fake" not in s2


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
            shot_plan=None,
            character_id=None,
        )

    def test_select_assets_forwards_shot_plan(self):
        runner, mocks = _make_runner()
        from src.pipeline.shot_planner import ShotPlan
        segments = MagicMock()
        style = MagicMock()
        plan = ShotPlan()
        runner.select_assets(segments, style, shot_plan=plan)
        mocks["selector"].select.assert_called_once_with(
            segments, style, runner.database, runner.embedding_service,
            shot_plan=plan,
            character_id=None,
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


# ------------------------------------------------------------------
# build_tracking_record
# ------------------------------------------------------------------

class TestBuildTrackingRecord:
    """Tests for PipelineRunner.build_tracking_record()."""

    def _make_brief(self):
        from src.ui.pipeline_runner import CreativeBrief
        return CreativeBrief(
            hook_text="Stop scrolling!",
            body_text="Our app saves time",
            cta_text="Download now",
            platform="meta",
            duration_target=30,
            style_consistency=0.4,
            style_anchor_mode="first_clip",
            caption_style="bold_white",
            voice_id="test_voice",
            default_transition="dissolve",
            default_transition_duration=0.5,
            tags=["fitness", "urban"],
        )

    def _make_selection(self):
        from src.ui.pipeline_runner import SelectionResult
        from src.pipeline.asset_selector import SegmentAssets
        from src.pipeline.brief_processor import ScriptSegment

        hook_asset = MagicMock()
        hook_asset.id = uuid.uuid4()
        hook_asset.source_video_id = uuid.uuid4()
        hook_asset.scene_index = 0
        hook_asset.duration_seconds = 5.0
        hook_asset.tags = ["fitness"]
        hook_asset.drive_file_id = None

        body_asset = MagicMock()
        body_asset.id = uuid.uuid4()
        body_asset.source_video_id = uuid.uuid4()
        body_asset.scene_index = 1
        body_asset.duration_seconds = 15.0
        body_asset.tags = ["urban"]
        body_asset.drive_file_id = None

        hook_seg = SegmentAssets(
            segment=ScriptSegment(
                segment_text="Stop scrolling!", segment_type="hook",
                target_duration=5.0,
                visual_search_queries=["energetic opener", "bright"],
                visual_style_hint="fast cuts",
            ),
            assets=[hook_asset],
            total_duration=5.0,
            needs_trimming=False,
            avg_content_score=0.8,
            avg_style_score=0.7,
            per_asset_content_scores=[0.8],
            per_asset_style_scores=[0.7],
        )
        body_seg = SegmentAssets(
            segment=ScriptSegment(
                segment_text="Our app saves time", segment_type="body",
                target_duration=20.0,
                visual_search_queries=["productivity app"],
                visual_style_hint="clean",
            ),
            assets=[body_asset],
            total_duration=15.0,
            needs_trimming=False,
            avg_content_score=0.6,
            avg_style_score=0.5,
            per_asset_content_scores=[0.6],
            per_asset_style_scores=[0.5],
        )

        return SelectionResult(
            segment_assets=[hook_seg, body_seg],
            style_anchor_asset_id=hook_asset.id,
            style_coherence_score=0.75,
            anchor_mode="first_clip",
        )

    def _make_render_result(self):
        from src.ui.pipeline_runner import RenderResult
        return RenderResult(
            output_path=Path("output/ad_test.mp4"),
            duration=29.5,
            voiceover_cost=0.015,
            render_time_seconds=8.1,
        )

    def test_build_tracking_record_fields(self):
        runner, _ = _make_runner()
        brief = self._make_brief()
        selection = self._make_selection()
        render_result = self._make_render_result()

        record = runner.build_tracking_record(brief, selection, render_result)

        assert record.platform == "meta"
        assert record.status == "draft"
        assert record.output_path == "output/ad_test.mp4"
        assert record.actual_duration == 29.5
        assert record.style_coherence == 0.75
        assert record.total_cost == 0.015
        assert record.settings["caption_style"] == "bold_white"
        assert record.settings["duration_target"] == 30
        assert record.settings["tags"] == ["fitness", "urban"]

    def test_hook_asset_ids_extracted(self):
        runner, _ = _make_runner()
        brief = self._make_brief()
        selection = self._make_selection()
        render_result = self._make_render_result()

        record = runner.build_tracking_record(brief, selection, render_result)

        assert len(record.hook_asset_ids) == 1
        hook_seg = [s for s in record.segments if s["type"] == "hook"][0]
        assert hook_seg["asset_count"] == 1
        assert len(hook_seg["assets"]) == 1

    def test_segments_structure(self):
        runner, _ = _make_runner()
        brief = self._make_brief()
        selection = self._make_selection()
        render_result = self._make_render_result()

        record = runner.build_tracking_record(brief, selection, render_result)

        assert len(record.segments) == 2
        hook = record.segments[0]
        assert hook["type"] == "hook"
        assert hook["search_queries"] == ["energetic opener", "bright"]
        assert hook["style_hint"] == "fast cuts"
        assert hook["avg_content_score"] == 0.8
        body = record.segments[1]
        assert body["type"] == "body"

    def test_costs_structure(self):
        runner, _ = _make_runner()
        brief = self._make_brief()
        selection = self._make_selection()
        render_result = self._make_render_result()

        record = runner.build_tracking_record(brief, selection, render_result)

        assert record.costs["voiceover"] == 0.015
        assert record.costs["render_time_seconds"] == 8.1


# ------------------------------------------------------------------
# transition_utils (shared helpers)
# ------------------------------------------------------------------

from src.pipeline.transition_utils import (
    build_transitions_list,
    calculate_transition_overlap,
)


class TestBuildTransitionsList:
    def test_no_transition_returns_none(self):
        result = build_transitions_list(
            None, 0.3, None, total_clips=5, segment_clip_counts=[2, 3],
        )
        assert result is None

    def test_uniform_default(self):
        result = build_transitions_list(
            "dissolve", 0.3, None, total_clips=4, segment_clip_counts=[2, 2],
        )
        assert len(result) == 3
        assert all(t.name == TransitionType.DISSOLVE for t in result)
        assert all(t.duration == 0.3 for t in result)

    def test_override_at_segment_boundary(self):
        result = build_transitions_list(
            "dissolve", 0.3,
            [{"index": 0, "transition": "fade"}],
            total_clips=5, segment_clip_counts=[2, 3],
        )
        assert len(result) == 4
        assert result[0].name == TransitionType.DISSOLVE  # within seg0
        assert result[1].name == TransitionType.FADE       # seg boundary 0
        assert result[2].name == TransitionType.DISSOLVE  # within seg1
        assert result[3].name == TransitionType.DISSOLVE  # within seg1

    def test_override_none_at_boundary(self):
        result = build_transitions_list(
            "dissolve", 0.3,
            [{"index": 0, "transition": "none"}],
            total_clips=4, segment_clip_counts=[2, 2],
        )
        assert result[1].name == TransitionType.NONE

    def test_single_clip_returns_none(self):
        result = build_transitions_list(
            "dissolve", 0.3, None, total_clips=1, segment_clip_counts=[1],
        )
        assert result is None

    def test_clip_transition_overrides(self):
        """clip_transition_overrides apply directly to clip boundaries."""
        result = build_transitions_list(
            "dissolve", 0.3, None, total_clips=5, segment_clip_counts=[2, 3],
            clip_transition_overrides=[{"clip_index": 0, "transition": "wipeleft"}],
        )
        assert len(result) == 4
        assert result[0].name == TransitionType.WIPELEFT
        assert result[1].name == TransitionType.DISSOLVE
        assert result[2].name == TransitionType.DISSOLVE
        assert result[3].name == TransitionType.DISSOLVE

    def test_clip_overrides_after_segment_overrides(self):
        """clip_transition_overrides take precedence over segment overrides."""
        result = build_transitions_list(
            "dissolve", 0.3,
            [{"index": 0, "transition": "fade"}],
            total_clips=5, segment_clip_counts=[2, 3],
            clip_transition_overrides=[{"clip_index": 1, "transition": "wipeleft"}],
        )
        assert result[1].name == TransitionType.WIPELEFT


class TestCalculateTransitionOverlap:
    def test_mixed_types(self):
        transitions = [
            TransitionEffect(name=TransitionType.DISSOLVE, duration=0.3),
            TransitionEffect(name=TransitionType.NONE, duration=0.3),
            TransitionEffect(name=TransitionType.FADE, duration=0.3),
        ]
        overlap = calculate_transition_overlap(transitions)
        assert overlap == pytest.approx(0.6)

    def test_none_returns_zero(self):
        assert calculate_transition_overlap(None) == 0.0

    def test_all_none_returns_zero(self):
        transitions = [
            TransitionEffect(name=TransitionType.NONE, duration=0.3),
            TransitionEffect(name=TransitionType.NONE, duration=0.3),
        ]
        assert calculate_transition_overlap(transitions) == 0.0


# ------------------------------------------------------------------
# Music passthrough
# ------------------------------------------------------------------

import shutil as _shutil


def _probe_duration(path) -> float:
    import subprocess
    import json
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(probe.stdout)["format"]["duration"])


def _make_test_clips(tmp_path, n: int, duration: int = 3):
    import subprocess
    paths = []
    for i in range(n):
        p = tmp_path / f"clip{i}.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi",
             "-i", f"testsrc=duration={duration}:size=320x240:rate=25",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p)],
            capture_output=True, check=True,
        )
        paths.append(p)
    return paths


def _make_assets(paths, dur: float = 3.0):
    from unittest.mock import MagicMock
    assets = []
    for i, p in enumerate(paths):
        a = MagicMock()
        a.id = f"uuid-{i}"
        a.file_path = str(p)
        a.filename = p.name
        a.duration_seconds = dur
        assets.append(a)
    return assets


class TestPrepareClipsWithDurationOverrides:
    """Verify per-clip duration overrides trigger ffmpeg trimming."""

    pytestmark = pytest.mark.skipif(
        _shutil.which("ffmpeg") is None or _shutil.which("ffprobe") is None,
        reason="ffmpeg/ffprobe not available",
    )

    def test_middle_clip_override_triggers_trim(self, tmp_path):
        """A middle clip with duration_override is trimmed via ffmpeg."""
        from unittest.mock import MagicMock
        from src.ui.pipeline_runner import PipelineRunner
        from src.pipeline.asset_selector import SegmentAssets

        clip_paths = _make_test_clips(tmp_path, 3)
        assets = _make_assets(clip_paths)

        segment = MagicMock()
        segment.target_duration = 9.0

        sa = SegmentAssets(
            segment=segment,
            assets=assets,
            total_duration=9.0,
            needs_trimming=False,
            avg_content_score=0.0,
            avg_style_score=0.0,
            clip_duration_overrides=[None, 1.5, None],
        )

        runner = PipelineRunner.__new__(PipelineRunner)
        result = runner._prepare_clips([sa], tmp_path, transition_overlap=0.0)

        assert len(result) == 3
        assert str(result[0]) == str(clip_paths[0])
        assert str(result[2]) == str(clip_paths[2])
        assert str(result[1]) != str(clip_paths[1])

        # Re-encode is frame-accurate — tolerance ±0.1s
        duration = _probe_duration(result[1])
        assert 1.4 < duration < 1.6

    def test_last_clip_override(self, tmp_path):
        """An override on the last clip takes precedence over segment-level trim."""
        from unittest.mock import MagicMock
        from src.ui.pipeline_runner import PipelineRunner
        from src.pipeline.asset_selector import SegmentAssets

        clip_paths = _make_test_clips(tmp_path, 2)
        assets = _make_assets(clip_paths)

        segment = MagicMock()
        segment.target_duration = 6.0

        sa = SegmentAssets(
            segment=segment,
            assets=assets,
            total_duration=6.0,
            needs_trimming=False,
            avg_content_score=0.0,
            avg_style_score=0.0,
            clip_duration_overrides=[None, 2.0],
        )

        runner = PipelineRunner.__new__(PipelineRunner)
        result = runner._prepare_clips([sa], tmp_path, transition_overlap=0.0)

        assert len(result) == 2
        assert str(result[0]) == str(clip_paths[0])
        assert str(result[1]) != str(clip_paths[1])
        duration = _probe_duration(result[1])
        assert 1.9 < duration < 2.1

    def test_override_with_needs_trimming(self, tmp_path):
        """Per-clip override plus segment-level trimming work together."""
        from unittest.mock import MagicMock
        from src.ui.pipeline_runner import PipelineRunner
        from src.pipeline.asset_selector import SegmentAssets

        # Three 3s clips, override clip 0 to 1s, segment target 5s
        # Effective total = 1 + 3 + 3 = 7, overshoot = 2, trim last clip to 1s
        clip_paths = _make_test_clips(tmp_path, 3)
        assets = _make_assets(clip_paths)

        segment = MagicMock()
        segment.target_duration = 5.0

        sa = SegmentAssets(
            segment=segment,
            assets=assets,
            total_duration=9.0,
            needs_trimming=True,
            avg_content_score=0.0,
            avg_style_score=0.0,
            clip_duration_overrides=[1.0, None, None],
        )

        runner = PipelineRunner.__new__(PipelineRunner)
        result = runner._prepare_clips([sa], tmp_path, transition_overlap=0.0)

        # Three clips: first trimmed to 1s (override), second full 3s, third segment-trimmed to 1s
        assert len(result) == 3
        duration_first = _probe_duration(result[0])
        assert 0.9 < duration_first < 1.1
        duration_last = _probe_duration(result[2])
        assert 0.9 < duration_last < 1.1

    def test_override_larger_than_natural_is_clamped_by_replace(self):
        """replace_clip_in_selection clamps override to natural duration."""
        from unittest.mock import MagicMock
        from src.ui.pipeline_runner import PipelineRunner
        from src.pipeline.asset_selector import SegmentAssets, SelectionResult
        import numpy as np

        asset_old = MagicMock()
        asset_old.id = "old"
        asset_old.duration_seconds = 3.0
        asset_old.content_embedding = np.zeros(1152, dtype=np.float32)
        asset_old.style_embedding = np.zeros(149, dtype=np.float32)

        asset_new = MagicMock()
        asset_new.id = "new"
        asset_new.duration_seconds = 2.0  # shorter than 3s override request
        asset_new.content_embedding = np.zeros(1152, dtype=np.float32)
        asset_new.style_embedding = np.zeros(149, dtype=np.float32)

        segment = MagicMock()
        segment.target_duration = 3.0

        sa = SegmentAssets(
            segment=segment,
            assets=[asset_old],
            total_duration=3.0,
            needs_trimming=False,
            avg_content_score=0.5,
            avg_style_score=0.5,
            per_asset_content_scores=[0.5],
            per_asset_style_scores=[0.5],
        )
        selection = SelectionResult(
            segment_assets=[sa],
            style_anchor_asset_id=None,
            style_coherence_score=0.7,
            anchor_mode="average",
        )

        runner = PipelineRunner.__new__(PipelineRunner)
        runner.database = MagicMock()
        runner.database.get_keyframes_for_assets.return_value = {}
        runner.asset_selector = MagicMock()
        runner.asset_selector._compute_coherence.return_value = 0.7

        runner.replace_clip_in_selection(
            selection,
            segment_index=0,
            clip_index=0,
            new_asset=asset_new,
            query_embeddings=[],
            style_anchor=None,
            duration_override=3.0,  # larger than natural 2.0
        )

        # Override must be clamped to natural duration
        assert sa.clip_duration_overrides[0] == 2.0


class TestPipelineRunnerMusicPassthrough:
    """Verify music fields are forwarded from CreativeBrief to RenderBrief."""

    def _make_brief_with_music(self):
        from src.ui.pipeline_runner import CreativeBrief
        return CreativeBrief(
            hook_text="Buy now",
            background_music_path=Path("/music/track.mp3"),
            music_volume=0.4,
            music_fade_in=1.5,
            music_fade_out=2.5,
            music_loop=False,
            music_duck=False,
        )

    def test_prepare_and_render_passes_music_fields(self, tmp_path):
        from unittest.mock import call, patch, MagicMock
        from pathlib import Path

        runner, mocks = _make_runner()

        # Stub process_brief
        from src.pipeline.brief_processor import ProcessedBrief, PlatformSpecs, ScriptSegment, StyleConfig
        processed = ProcessedBrief(
            segments=[ScriptSegment(
                segment_text="Buy now",
                segment_type="hook",
                target_duration=5.0,
                visual_search_queries=["buy now"],
                visual_style_hint="energetic",
            )],
            full_script="Buy now",
            platform_specs=PlatformSpecs.for_platform("meta"),
            style_config=StyleConfig(consistency=0.5, anchor_mode="first_clip", reference_path=None),
            processing_cost=0.01,
        )
        mocks["bp"].process.return_value = processed

        # Stub select_assets
        from src.pipeline.asset_selector import SegmentAssets, SelectionResult
        clip_file = tmp_path / "clip.mp4"
        clip_file.write_text("fake")

        asset = MagicMock()
        asset.file_path = str(clip_file)
        asset.duration_seconds = 5.0
        asset.filename = "clip.mp4"
        asset.id = "fake-id"
        asset.source_video_id = "fake-src-id"

        seg_assets = SegmentAssets(
            segment=processed.segments[0],  # already has visual_style_hint via ProcessedBrief
            assets=[asset],
            total_duration=5.0,
            needs_trimming=False,
            avg_content_score=0.8,
            avg_style_score=0.7,
            per_asset_content_scores=[0.8],
            per_asset_style_scores=[0.7],
        )
        selection = SelectionResult(
            segment_assets=[seg_assets],
            style_anchor_asset_id=None,
            style_coherence_score=0.8,
            anchor_mode="first_clip",
        )
        mocks["selector"].select.return_value = selection

        # Stub voiceover (no voiceover)
        runner.voiceover = None

        # Capture the RenderBrief passed to stage1.render
        captured_brief = {}

        def capture_render(render_brief):
            captured_brief["value"] = render_brief
            from src.pipeline.stage1 import RenderResult
            return RenderResult(
                output_path=Path("out.mp4"),
                duration=5.0,
                voiceover_cost=0.0,
                render_time_seconds=1.0,
            )

        mocks["stage1"].render.side_effect = capture_render

        brief = self._make_brief_with_music()
        runner.prepare_and_render(processed, selection, brief)

        rb = captured_brief["value"]
        assert rb.background_music_path == Path("/music/track.mp3")
        assert rb.music_volume == 0.4
        assert rb.music_fade_in == 1.5
        assert rb.music_fade_out == 2.5
        assert rb.music_loop is False
        assert rb.music_duck is False


# ------------------------------------------------------------------
# plan_shots integration
# ------------------------------------------------------------------

class TestPlanShots:
    """Integration test for PipelineRunner.plan_shots().

    Monkeypatches GeminiProvider.call so no network call is made.
    Covers the full wiring: map_words_to_segments → ShotPlanner → ShotPlan.
    """

    def _make_processed(self):
        from src.pipeline.brief_processor import (
            ProcessedBrief, PlatformSpecs, ScriptSegment, StyleConfig,
        )
        return ProcessedBrief(
            full_script="Stop scrolling. Our app saves time.",
            segments=[
                ScriptSegment(
                    segment_text="Stop scrolling",
                    segment_type="hook",
                    target_duration=3.0,
                    visual_search_queries=["stop scrolling", "attention-grabbing"],
                    visual_style_hint="fast cuts",
                ),
                ScriptSegment(
                    segment_text="Our app saves time",
                    segment_type="body",
                    target_duration=4.0,
                    visual_search_queries=["productivity app", "time saving"],
                    visual_style_hint="clean professional",
                ),
            ],
            platform_specs=PlatformSpecs.for_platform("meta"),
            style_config=StyleConfig(
                consistency=0.5, anchor_mode="first_clip", reference_path=None,
            ),
            processing_cost=0.0,
        )

    def _make_voiceover_result(self):
        from src.voiceover.elevenlabs_tts import VoiceoverResult, WordTimestamp
        # Word timestamps that cleanly map to the two segment texts:
        # "Stop scrolling" → 0–2000 ms, "Our app saves time" → 2000–5500 ms
        word_timestamps = [
            WordTimestamp(word="Stop", start_ms=0, end_ms=500),
            WordTimestamp(word="scrolling", start_ms=500, end_ms=2000),
            WordTimestamp(word="Our", start_ms=2000, end_ms=2500),
            WordTimestamp(word="app", start_ms=2500, end_ms=3000),
            WordTimestamp(word="saves", start_ms=3000, end_ms=4000),
            WordTimestamp(word="time", start_ms=4000, end_ms=5500),
        ]
        return VoiceoverResult(
            audio_path=Path("output/voiceover.mp3"),
            duration_seconds=5.5,
            word_timestamps=word_timestamps,
        )

    def _fake_gemini_call(self, system_prompt: str, user_prompt: str):
        """Return a canned shot plan for either segment."""
        import json
        payload = json.loads(user_prompt)
        duration = payload["segment_duration"]
        # One shot covering the full segment duration (target_cut >= duration triggers early return,
        # but we return a valid dict anyway to exercise the LLM path for shorter segments)
        return {
            "shots": [
                {
                    "start_sec": 0.0,
                    "end_sec": round(duration, 3),
                    "narration_excerpt": payload["segment_text"],
                    "visual_queries": ["visual query"],
                }
            ]
        }, 0.0

    def test_plan_shots_returns_shot_plan_wired_to_segments(self, monkeypatch):
        """plan_shots wires map_words_to_segments → ShotPlanner → ShotPlan correctly."""
        monkeypatch.setattr(
            "src.pipeline.llm_provider.GeminiProvider.call",
            self._fake_gemini_call,
        )

        runner, _ = _make_runner()
        processed = self._make_processed()
        vo_result = self._make_voiceover_result()

        shot_plan = runner.plan_shots(processed, vo_result)

        # Two segments → at least one shot per segment
        assert shot_plan.total_shots() >= 2
        assert len(shot_plan.shots_by_segment) == 2

        # Segment 0 ("Stop scrolling"): duration ~2.0s, target_cut_seconds=1.5 → may be split
        # Segment 1 ("Our app saves time"): duration ~3.5s, target_cut_seconds=1.5 → may be split
        # At minimum, each segment must have shots covering its full duration
        seg_durations = [(2000 - 0) / 1000.0, (5500 - 2000) / 1000.0]
        for seg_idx, seg in enumerate(processed.segments):
            shots = shot_plan.shots_for_segment(seg.segment_id)
            assert len(shots) >= 1, f"Segment {seg_idx} has no shots"
            assert shots[0].start_sec == pytest.approx(0.0, abs=0.1)
            # Last shot ends at segment duration (within tolerance)
            assert shots[-1].end_sec == pytest.approx(seg_durations[seg_idx], abs=0.1)
