"""Tests for Stage2Pipeline and related dataclasses."""
import tempfile
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline.asset_selector import SegmentAssets, SelectionResult
from src.pipeline.brief_processor import (
    CreativeBrief,
    PlatformSpecs,
    ProcessedBrief,
    ScriptSegment,
    StyleConfig,
)
from src.pipeline.stage1 import RenderResult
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

    def test_empty_assets_raises(self):
        """ValueError raised when segment has no assets."""
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        sa = SegmentAssets(
            segment=_make_segment(target_duration=5.0),
            assets=[],
            total_duration=0.0,
            needs_trimming=False,
            avg_content_score=0.0, avg_style_score=0.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(ValueError, match="has no assets"):
                pipeline._prepare_clips([sa], Path(tmp))

    def test_negative_trimmed_duration_raises(self):
        """ValueError when overshoot exceeds all remaining clip duration."""
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        # Single clip of 3s, but target is 1s → overshoot 2s, trimmed_dur = 3-2 = 1s (ok)
        # Single clip of 3s, but total_duration claimed as 10s, target 1s → overshoot 9s > 3s
        asset = _make_asset_record("a.mp4", 3.0, "/scenes/a.mp4")
        sa = SegmentAssets(
            segment=_make_segment(target_duration=1.0),
            assets=[asset],
            total_duration=10.0,
            needs_trimming=True,
            avg_content_score=0.8, avg_style_score=0.7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch("src.pipeline.stage2.Path.exists", return_value=True):
                with pytest.raises(ValueError, match="Cannot trim segment"):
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


def _make_processed_brief(cost=0.001):
    return ProcessedBrief(
        full_script="Test voiceover script.",
        segments=[_make_segment("hook", 3.0), _make_segment("body", 7.0)],
        platform_specs=PlatformSpecs.for_platform("meta"),
        style_config=StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None),
        processing_cost=cost,
    )


class TestBuildRenderBrief:
    def test_basic_construction(self):
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        processed = _make_processed_brief()
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
        )
        clips = [Path("/scenes/a.mp4"), Path("/scenes/b.mp4")]

        rb = pipeline._build_render_brief(processed, clips, brief, transitions=None)
        assert rb.script_text == "Test voiceover script."
        assert rb.clip_paths == clips
        assert rb.voice_id == "default"
        assert rb.resolution == (1080, 1920)
        assert rb.transitions is None
        assert rb.output_path == Path("output/final.mp4")

    def test_with_transition(self):
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        processed = _make_processed_brief()
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d", default_transition="dissolve",
            default_transition_duration=0.8,
        )
        clips = [Path("/scenes/a.mp4")]

        from src.ffmpeg.transitions import TransitionEffect, TransitionType
        transitions = [TransitionEffect(name=TransitionType.DISSOLVE, duration=0.8)]
        rb = pipeline._build_render_brief(processed, clips, brief, transitions=transitions)
        assert rb.transitions is not None
        assert len(rb.transitions) == 1
        assert rb.transitions[0].name.value == "dissolve"
        assert rb.transitions[0].duration == 0.8

    def test_invalid_transition_raises(self):
        from src.pipeline.transition_utils import build_transitions_list
        with pytest.raises(ValueError):
            build_transitions_list(
                "nonexistent_transition", 0.3, None,
                total_clips=3, segment_clip_counts=[2, 1],
            )

    def test_random_transition_expands_to_curated_per_slot(self):
        from src.ffmpeg.transitions import CURATED_TRANSITIONS
        from src.pipeline.transition_utils import build_transitions_list
        transitions = build_transitions_list(
            "random", 0.4, None,
            total_clips=6, segment_clip_counts=[3, 2, 1],
        )
        assert transitions is not None
        assert len(transitions) == 5
        for t in transitions:
            assert t.name.value in CURATED_TRANSITIONS
            assert t.duration == 0.4

    def test_random_transition_case_insensitive(self):
        from src.pipeline.transition_utils import build_transitions_list
        transitions = build_transitions_list(
            "Random", 0.3, None,
            total_clips=2, segment_clip_counts=[2],
        )
        assert transitions is not None and len(transitions) == 1


class TestBuildResult:
    def test_assembles_correctly(self):
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        render_result = RenderResult(
            output_path=Path("output/test.mp4"),
            duration=29.8,
            voiceover_cost=0.018,
            render_time_seconds=40.0,
        )
        processed = _make_processed_brief(cost=0.002)

        a1 = _make_asset_record("hook.mp4", 3.0)
        a2 = _make_asset_record("body.mp4", 7.0)
        sa1 = SegmentAssets(
            segment=_make_segment("hook", 3.0), assets=[a1],
            total_duration=3.0, needs_trimming=False,
            avg_content_score=0.82, avg_style_score=0.75,
        )
        sa2 = SegmentAssets(
            segment=_make_segment("body", 7.0), assets=[a2],
            total_duration=7.0, needs_trimming=False,
            avg_content_score=0.78, avg_style_score=0.71,
        )
        selection = SelectionResult(
            segment_assets=[sa1, sa2],
            style_anchor_asset_id=a1.id,
            style_coherence_score=0.74,
            anchor_mode="first_clip",
        )

        result = pipeline._build_result(render_result, processed, selection, elapsed=45.0)

        assert result.output_path == Path("output/test.mp4")
        assert result.duration == 29.8
        assert result.render_time_seconds == 45.0
        assert result.brief_processing_cost == 0.002
        assert result.voiceover_cost == 0.018
        assert abs(result.total_cost - 0.020) < 1e-9
        assert result.style_coherence_score == 0.74
        assert len(result.selected_assets) == 2
        assert result.selected_assets[0].filename == "hook.mp4"
        assert len(result.segment_breakdown) == 2
        assert result.segment_breakdown[0].segment_type == "hook"
        assert result.segment_breakdown[1].segment_type == "body"

    def test_none_source_video_id_produces_empty_string(self):
        """Assets with None source_video_id should produce empty string, not 'None'."""
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        render_result = RenderResult(
            output_path=Path("output/test.mp4"),
            duration=10.0, voiceover_cost=0.01, render_time_seconds=5.0,
        )
        processed = _make_processed_brief(cost=0.0)

        asset = _make_asset_record("orphan.mp4", 5.0)
        asset.source_video_id = None  # orphaned asset
        sa = SegmentAssets(
            segment=_make_segment("hook", 5.0), assets=[asset],
            total_duration=5.0, needs_trimming=False,
            avg_content_score=0.8, avg_style_score=0.7,
        )
        selection = SelectionResult(
            segment_assets=[sa], style_anchor_asset_id=None,
            style_coherence_score=1.0, anchor_mode="first_clip",
        )

        result = pipeline._build_result(render_result, processed, selection, elapsed=5.0)
        assert result.selected_assets[0].source_video_id == ""
        assert result.selected_assets[0].source_video_id != "None"


def _make_selection_result():
    """Create a minimal mocked SelectionResult."""
    a1 = _make_asset_record("hook.mp4", 3.0, "/scenes/hook.mp4")
    a2 = _make_asset_record("body.mp4", 7.0, "/scenes/body.mp4")
    sa1 = SegmentAssets(
        segment=_make_segment("hook", 3.0), assets=[a1],
        total_duration=3.0, needs_trimming=False,
        avg_content_score=0.82, avg_style_score=0.75,
    )
    sa2 = SegmentAssets(
        segment=_make_segment("body", 7.0), assets=[a2],
        total_duration=7.0, needs_trimming=False,
        avg_content_score=0.78, avg_style_score=0.71,
    )
    return SelectionResult(
        segment_assets=[sa1, sa2],
        style_anchor_asset_id=a1.id,
        style_coherence_score=0.74,
        anchor_mode="first_clip",
    )


@patch("src.pipeline.stage2.map_words_to_segments")
class TestRender:
    def _make_pipeline(self, mock_map_words=None):
        mock_db = MagicMock()
        mock_db.count.return_value = 10  # non-empty

        mock_bp = MagicMock()
        mock_bp.process.return_value = _make_processed_brief()

        mock_as = MagicMock()
        mock_as.select.return_value = _make_selection_result()

        pipeline = Stage2Pipeline(
            database=mock_db,
            embedding_service=MagicMock(),
            brief_processor=mock_bp,
            asset_selector=mock_as,
        )
        # Mock stage1.render and stage1.voiceover.generate
        pipeline.stage1 = MagicMock()
        pipeline.stage1.render.return_value = RenderResult(
            output_path=Path("output/test.mp4"),
            duration=29.8,
            voiceover_cost=0.018,
            render_time_seconds=40.0,
        )
        # Mock _prepare_clips to avoid ffmpeg/filesystem
        pipeline._prepare_clips = MagicMock(
            return_value=[Path("/scenes/hook.mp4"), Path("/scenes/body.mp4")]
        )

        # Configure map_words_to_segments mock to return segment voiceovers
        # matching the 2 segments in _make_processed_brief
        if mock_map_words is not None:
            sv1 = MagicMock()
            sv1.duration_seconds = 3.0
            sv2 = MagicMock()
            sv2.duration_seconds = 7.0
            mock_map_words.return_value = [sv1, sv2]

        return pipeline

    def test_happy_path(self, mock_map_words):
        pipeline = self._make_pipeline(mock_map_words)
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
        )
        result = pipeline.render(brief)

        assert isinstance(result, Stage2RenderResult)
        assert result.output_path == Path("output/test.mp4")
        assert result.duration == 29.8
        assert result.brief_processing_cost == 0.001
        assert result.voiceover_cost == 0.018
        assert abs(result.total_cost - 0.019) < 1e-9
        assert result.style_coherence_score == 0.74
        assert len(result.selected_assets) == 2
        assert len(result.segment_breakdown) == 2

    def test_empty_database_raises(self, mock_map_words):
        pipeline = self._make_pipeline(mock_map_words)
        pipeline.database.count.return_value = 0
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
        )
        with pytest.raises(ValueError, match="No assets in database"):
            pipeline.render(brief)
        # BriefProcessor should NOT have been called
        pipeline.brief_processor.process.assert_not_called()

    def test_calls_pipeline_steps_in_order(self, mock_map_words):
        pipeline = self._make_pipeline(mock_map_words)
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
        )
        pipeline.render(brief)

        pipeline.database.count.assert_called_once()
        pipeline.brief_processor.process.assert_called_once_with(brief)
        pipeline.asset_selector.select.assert_called_once()
        pipeline._prepare_clips.assert_called_once()
        pipeline.stage1.render.assert_called_once()

    @patch("src.pipeline.stage2.shutil.rmtree")
    @patch("src.pipeline.stage2.tempfile.mkdtemp", return_value="/tmp/stage2_test")
    def test_temp_cleanup_on_success(self, mock_mkdtemp, mock_rmtree, mock_map_words):
        pipeline = self._make_pipeline(mock_map_words)
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
        )
        pipeline.render(brief)
        mock_rmtree.assert_called_once_with(Path("/tmp/stage2_test"), ignore_errors=True)

    @patch("src.pipeline.stage2.shutil.rmtree")
    @patch("src.pipeline.stage2.tempfile.mkdtemp", return_value="/tmp/stage2_test")
    def test_temp_retained_on_failure(self, mock_mkdtemp, mock_rmtree, mock_map_words):
        pipeline = self._make_pipeline(mock_map_words)
        pipeline.stage1.render.side_effect = RuntimeError("render failed")
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d",
        )
        with pytest.raises(RuntimeError, match="render failed"):
            pipeline.render(brief)
        mock_rmtree.assert_not_called()


from src.cli import build_parser


class TestCLIGenerate:
    def test_parser_accepts_generate(self):
        parser = build_parser()
        args = parser.parse_args([
            "generate",
            "--hook", "Stop scrolling!",
            "--body", "Our app saves you 2 hours",
            "--cta", "Download now",
            "--direction", "energetic",
        ])
        assert args.command == "generate"
        assert args.hook == "Stop scrolling!"
        assert args.body == "Our app saves you 2 hours"
        assert args.cta == "Download now"
        assert args.direction == "energetic"
        assert args.platform == "meta"  # default
        assert args.style_consistency == 0.05  # default
        assert args.duration == 30  # default

    def test_parser_accepts_all_options(self):
        parser = build_parser()
        args = parser.parse_args([
            "generate",
            "--hook", "h", "--body", "b", "--cta", "c",
            "--direction", "d",
            "--platform", "tiktok",
            "--style-consistency", "0.7",
            "--anchor-mode", "average",
            "--transition", "dissolve",
            "--transition-duration", "0.8",
            "--duration", "15",
            "--caption-style", "minimal_clean",
            "--voice-id", "test_voice",
            "--output", "out/ad.mp4",
        ])
        assert args.platform == "tiktok"
        assert args.style_consistency == 0.7
        assert args.anchor_mode == "average"
        assert args.transition == "dissolve"
        assert args.transition_duration == 0.8
        assert args.duration == 15
        assert args.caption_style == "minimal_clean"
        assert args.voice_id == "test_voice"
        assert args.output == "out/ad.mp4"


class TestCLIAssetsStats:
    def test_parser_accepts_assets_stats(self):
        parser = build_parser()
        args = parser.parse_args(["assets", "stats"])
        assert args.command == "assets"
        assert args.assets_command == "stats"


class TestCmdGenerate:
    def test_prints_summary(self, capsys):
        """cmd_generate prints structured summary with all fields."""
        from src.cli import cmd_generate

        mock_result = MagicMock()
        mock_result.output_path = Path("output/test.mp4")
        mock_result.duration = 29.8
        mock_result.selected_assets = [
            MagicMock(source_video_id="sv1", filename="hook.mp4"),
            MagicMock(source_video_id="sv2", filename="body.mp4"),
        ]
        mock_result.style_coherence_score = 0.74
        mock_result.segment_breakdown = [
            MagicMock(segment_type="hook", duration=3.2, asset_count=1,
                      avg_content_score=0.82, avg_style_score=0.75),
            MagicMock(segment_type="body", duration=7.0, asset_count=1,
                      avg_content_score=0.78, avg_style_score=0.71),
        ]
        mock_result.brief_processing_cost = 0.002
        mock_result.voiceover_cost = 0.018
        mock_result.total_cost = 0.020
        mock_result.render_time_seconds = 45.0

        mock_pipeline = MagicMock()
        mock_pipeline.render.return_value = mock_result

        args = MagicMock()
        args.brief = None
        args.hook = "h"
        args.body = "b"
        args.cta = "c"
        args.direction = "d"
        args.platform = "meta"
        args.duration = 30
        args.style_consistency = 0.4
        args.anchor_mode = "first_clip"
        args.transition = None
        args.transition_duration = 0.5
        args.voice_id = "default"
        args.caption_style = "bold_white"
        args.output = "output/test.mp4"
        args.tags = None
        args.background_music = None
        args.music_volume = 0.2
        args.music_no_duck = False
        args.music_no_loop = False
        args.music_fade = 2.0
        args.music_trim_start = 0.0
        args.music_trim_end = None
        args.tts_model = "eleven_v3"
        args.cut_rhythm = None

        with patch("src.pipeline.stage2.Stage2Pipeline", return_value=mock_pipeline):
            cmd_generate(args)

        output = capsys.readouterr().out
        assert "Generated Ad" in output
        assert "output/test.mp4" in output
        assert "29.8s" in output
        assert "2 source videos" in output
        assert "0.74" in output
        assert "good" in output
        assert "hook" in output
        assert "$0.002" in output
        assert "$0.018" in output
        assert "$0.020" in output
        # Verify pipeline closed (I2/I3 regression guard)
        mock_pipeline.close.assert_called_once()

    def test_cut_rhythm_out_of_range_prints_clean_error(self, capsys):
        """I4: --cut-rhythm 7.0 exits cleanly with 'Error: ...', not a Python traceback."""
        from src.cli import cmd_generate

        args = MagicMock()
        args.brief = None
        args.hook = "h"
        args.body = "b"
        args.cta = "c"
        args.direction = "d"
        args.platform = "meta"
        args.duration = 30
        args.style_consistency = 0.4
        args.anchor_mode = "first_clip"
        args.transition = None
        args.transition_duration = 0.5
        args.voice_id = "default"
        args.caption_style = "bold_white"
        args.output = "output/test.mp4"
        args.tags = None
        args.background_music = None
        args.music_volume = 0.2
        args.music_no_duck = False
        args.music_no_loop = False
        args.music_fade = 2.0
        args.music_trim_start = 0.0
        args.music_trim_end = None
        args.tts_model = "eleven_v3"
        args.cut_rhythm = 7.0  # out of range [0.3, 5.0]

        with pytest.raises(SystemExit) as exc_info:
            cmd_generate(args)
        assert exc_info.value.code == 1
        err = capsys.readouterr().err
        assert "Error:" in err
        assert "target_cut_duration" in err


class TestCmdAssetsStats:
    @patch("src.assets.ingest.AssetIngestor")
    @patch("src.assets.embeddings.EmbeddingService")
    @patch("src.assets.database.AssetDatabase")
    def test_prints_stats(self, mock_db_cls, mock_emb_cls, mock_ingestor_cls, capsys):
        """cmd_assets_stats prints formatted stats."""
        from src.cli import cmd_assets_stats

        mock_db = MagicMock()
        mock_db.count_source_videos.return_value = 24
        mock_db.count.return_value = 187
        mock_db.list_tags_with_counts.return_value = [
            ("lifestyle", 42), ("product", 38), ("nature", 29),
        ]
        mock_db_cls.return_value = mock_db

        mock_ingestor = MagicMock()
        mock_ingestor.get_storage_stats.return_value = {
            "originals_count": 24,
            "originals_size_gb": 1.8,
            "scenes_count": 187,
            "scenes_size_gb": 0.5,
            "total_size_gb": 2.3,
            "avg_scenes_per_source": 7.8,
        }
        mock_ingestor_cls.return_value = mock_ingestor

        cmd_assets_stats()

        output = capsys.readouterr().out
        assert "Asset Library Stats" in output
        assert "Source videos: 24" in output
        assert "Scene clips: 187" in output
        assert "7.8" in output
        assert "2.3 GB" in output
        assert "lifestyle (42)" in output
        assert "product (38)" in output
        mock_db.close.assert_called_once()


class TestRenderEarlyValidation:
    def test_invalid_caption_style_fails_before_llm(self):
        """Invalid caption_style raises before BriefProcessor is called."""
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d", caption_style="nonexistent",
        )
        with pytest.raises(ValueError, match="Unknown caption_style"):
            pipeline.render(brief)
        pipeline.brief_processor.process.assert_not_called()

    def test_invalid_transition_fails_before_llm(self):
        """Invalid transition raises before BriefProcessor is called."""
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d", default_transition="bogus_transition",
        )
        with pytest.raises(ValueError, match="Unknown transition"):
            pipeline.render(brief)
        pipeline.brief_processor.process.assert_not_called()


class TestPrepareClipsNoneDuration:
    def test_none_duration_raises_during_trimming(self):
        """ValueError raised when asset has None duration_seconds during trimming."""
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        asset = _make_asset_record("nodur.mp4", None, "/scenes/nodur.mp4")
        sa = SegmentAssets(
            segment=_make_segment(target_duration=5.0),
            assets=[asset],
            total_duration=8.0,
            needs_trimming=True,
            avg_content_score=0.8, avg_style_score=0.7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(ValueError, match="has no duration_seconds"):
                pipeline._prepare_clips([sa], Path(tmp))


class TestStage2PipelineClose:
    def test_close_when_owns_database(self):
        """close() calls database.close() when database was self-created."""
        with patch("src.pipeline.stage2.AssetDatabase") as mock_db_cls:
            with patch("src.pipeline.stage2.EmbeddingService"):
                with patch("src.pipeline.stage2.BriefProcessor"):
                    with patch("src.pipeline.stage2.AssetSelector"):
                        pipeline = Stage2Pipeline()
            pipeline.close()
            mock_db_cls.return_value.close.assert_called_once()

    def test_close_when_injected_database(self):
        """close() does NOT close injected database."""
        mock_db = MagicMock()
        pipeline = Stage2Pipeline(
            database=mock_db, embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        pipeline.close()
        mock_db.close.assert_not_called()


class TestBuildRenderBriefCaptionStyle:
    def test_invalid_caption_style_raises(self):
        pipeline = Stage2Pipeline(
            database=MagicMock(), embedding_service=MagicMock(),
            brief_processor=MagicMock(), asset_selector=MagicMock(),
        )
        processed = _make_processed_brief()
        brief = CreativeBrief(
            hook_text="h", body_text="b", cta_text="c",
            creative_direction="d", caption_style="nonexistent_style",
        )
        with pytest.raises(ValueError, match="Unknown caption_style"):
            pipeline._build_render_brief(processed, [Path("a.mp4")], brief, transitions=None)


class TestPipelineExports:
    def test_stage2_exports(self):
        from src.pipeline import (
            SegmentBreakdown,
            SelectedAssetInfo,
            Stage2Pipeline,
            Stage2RenderResult,
        )
        assert Stage2Pipeline is not None
        assert Stage2RenderResult is not None
        assert SegmentBreakdown is not None


class TestStage2MusicPassthrough:
    def test_build_render_brief_passes_music_fields(self):
        from src.pipeline.stage2 import Stage2Pipeline
        from src.pipeline.brief_processor import CreativeBrief, ProcessedBrief, PlatformSpecs, ScriptSegment, StyleConfig

        brief = CreativeBrief(
            hook_text="Buy now",
            background_music_path=Path("/music/track.mp3"),
            music_volume=0.4,
            music_fade_in=1.5,
            music_fade_out=2.5,
            music_loop=False,
            music_duck=False,
        )

        processed = ProcessedBrief(
            segments=[ScriptSegment(
                segment_text="test",
                segment_type="hook",
                target_duration=5.0,
                visual_search_queries=["test"],
                visual_style_hint="energetic",
            )],
            full_script="test",
            platform_specs=PlatformSpecs.for_platform("meta"),
            style_config=StyleConfig(consistency=0.5, anchor_mode="first_clip", reference_path=None),
            processing_cost=0.01,
        )

        pipeline = Stage2Pipeline.__new__(Stage2Pipeline)
        render_brief = pipeline._build_render_brief(
            processed, [Path("clip.mp4")], brief, None,
        )

        assert render_brief.background_music_path == Path("/music/track.mp3")
        assert render_brief.music_volume == 0.4
        assert render_brief.music_fade_in == 1.5
        assert render_brief.music_fade_out == 2.5
        assert render_brief.music_loop is False
        assert render_brief.music_duck is False
        assert SelectedAssetInfo is not None


class TestStage2PrepareClipsTrimSpecs:
    def test_prepare_clips_honors_clip_trim_specs(self, tmp_path):
        """When clip_trim_specs is populated, ffmpeg is called with -ss and -t per clip."""
        from src.pipeline.asset_selector import TrimSpec
        from src.pipeline.stage2 import Stage2Pipeline
        from src.assets.database import AssetRecord
        import numpy as np

        clip1 = tmp_path / "clip1.mp4"
        clip2 = tmp_path / "clip2.mp4"
        clip1.write_bytes(b"fake mp4 data")
        clip2.write_bytes(b"fake mp4 data")

        a1 = AssetRecord(
            id=uuid.uuid4(),
            file_path=str(clip1),
            filename="clip1.mp4",
            duration_seconds=3.0,
            content_embedding=np.random.randn(1152).astype(np.float32),
            style_embedding=np.random.randn(149).astype(np.float32),
        )
        a2 = AssetRecord(
            id=uuid.uuid4(),
            file_path=str(clip2),
            filename="clip2.mp4",
            duration_seconds=3.0,
            content_embedding=np.random.randn(1152).astype(np.float32),
            style_embedding=np.random.randn(149).astype(np.float32),
        )

        segment = ScriptSegment(
            segment_text="test", segment_type="body", target_duration=2.0,
            visual_search_queries=["q"], visual_style_hint="s",
        )
        sa = SegmentAssets(
            segment=segment,
            assets=[a1, a2],
            total_duration=2.0,
            needs_trimming=False,
            avg_content_score=0.9,
            avg_style_score=0.9,
            clip_trim_specs=[
                TrimSpec(start_sec=1.5, duration_sec=1.0, anchor_keyframe_ts=2.0),
                TrimSpec(start_sec=0.5, duration_sec=1.0, anchor_keyframe_ts=1.0),
            ],
        )

        captured_calls = []
        def fake_run(cmd, **kwargs):
            captured_calls.append(cmd)
            output_path = cmd[-1]
            Path(output_path).write_bytes(b"fake trimmed")
            result = MagicMock()
            result.returncode = 0
            result.stderr = ""
            return result

        with patch("src.pipeline.stage2.subprocess.run", side_effect=fake_run):
            pipeline = Stage2Pipeline.__new__(Stage2Pipeline)
            clips = pipeline._prepare_clips([sa], tmp_path, transition_overlap=0.0)

        assert len(clips) == 2
        assert len(captured_calls) == 2
        # First ffmpeg call: -ss 1.500 -t 1.000
        assert "-ss" in captured_calls[0]
        ss_idx = captured_calls[0].index("-ss")
        assert captured_calls[0][ss_idx + 1] == "1.500"
        assert "-t" in captured_calls[0]
        t_idx = captured_calls[0].index("-t")
        assert captured_calls[0][t_idx + 1] == "1.000"
        # Second call: -ss 0.500
        ss_idx = captured_calls[1].index("-ss")
        assert captured_calls[1][ss_idx + 1] == "0.500"

    def test_prepare_clips_cut_rhythm_absorbs_transition_overlap(self, tmp_path):
        """Cut-rhythm trim specs are extended by their share of the transition overlap budget.

        Regression guard for I1: without the fix, the composed video would fall
        short of segment.target_duration when xfade transitions consume overlap.
        """
        from src.pipeline.asset_selector import TrimSpec
        from src.pipeline.stage2 import Stage2Pipeline
        from src.assets.database import AssetRecord
        import numpy as np

        clip1 = tmp_path / "c1.mp4"
        clip2 = tmp_path / "c2.mp4"
        clip1.write_bytes(b"x")
        clip2.write_bytes(b"x")

        a1 = AssetRecord(
            id=uuid.uuid4(), file_path=str(clip1), filename="c1.mp4",
            duration_seconds=5.0,
            content_embedding=np.random.randn(1152).astype(np.float32),
            style_embedding=np.random.randn(149).astype(np.float32),
        )
        a2 = AssetRecord(
            id=uuid.uuid4(), file_path=str(clip2), filename="c2.mp4",
            duration_seconds=5.0,
            content_embedding=np.random.randn(1152).astype(np.float32),
            style_embedding=np.random.randn(149).astype(np.float32),
        )

        segment = ScriptSegment(
            segment_text="t", segment_type="body", target_duration=2.0,
            visual_search_queries=["q"], visual_style_hint="s",
        )
        sa = SegmentAssets(
            segment=segment, assets=[a1, a2],
            total_duration=2.0, needs_trimming=False,
            avg_content_score=0.9, avg_style_score=0.9,
            clip_trim_specs=[
                TrimSpec(start_sec=2.0, duration_sec=1.0, anchor_keyframe_ts=2.5),
                TrimSpec(start_sec=2.0, duration_sec=1.0, anchor_keyframe_ts=2.5),
            ],
        )

        captured_calls = []
        def fake_run(cmd, **kwargs):
            captured_calls.append(cmd)
            Path(cmd[-1]).write_bytes(b"x")
            r = MagicMock()
            r.returncode = 0
            r.stderr = ""
            return r

        # One segment, 0.6s total overlap, 2 cuts → 0.3s extra per cut → each
        # trim should become 1.3s (centered on the original anchor).
        with patch("src.pipeline.stage2.subprocess.run", side_effect=fake_run):
            pipeline = Stage2Pipeline.__new__(Stage2Pipeline)
            pipeline._prepare_clips([sa], tmp_path, transition_overlap=0.6)

        assert len(captured_calls) == 2
        for cmd in captured_calls:
            t_idx = cmd.index("-t")
            assert cmd[t_idx + 1] == "1.300", (
                f"expected -t 1.300, got {cmd[t_idx + 1]} — overlap budget not absorbed"
            )
