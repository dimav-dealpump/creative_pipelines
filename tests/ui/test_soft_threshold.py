"""Soft-threshold rewrite gate — enabled only when settings.rewrite_soft_threshold is set."""
from __future__ import annotations
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from src.ui.pipeline_runner import PipelineRunner, MAX_REWRITE_ATTEMPTS
from src.pipeline.brief_processor import ProcessedBrief, PlatformSpecs, ScriptSegment, StyleConfig


def _make_processed(segments):
    """Build a real ProcessedBrief so _replace_segment_text can call dataclasses.replace on it."""
    style = StyleConfig(consistency=0.5, anchor_mode="first_clip", reference_path=None)
    specs = PlatformSpecs.for_platform("meta")
    full_script = " ".join(s.segment_text for s in segments)
    return ProcessedBrief(
        full_script=full_script,
        segments=segments,
        platform_specs=specs,
        style_config=style,
    )


def _make_runner():
    from src.config import PipelineTier
    runner = PipelineRunner.__new__(PipelineRunner)
    runner.tier = PipelineTier.ALIGNED
    runner.total_rewrite_cost_usd = 0.0
    runner._rewrite_segment = MagicMock(return_value="Better text")
    runner._regenerate_voiceover = MagicMock(return_value=MagicMock())
    runner.plan_shots = MagicMock(return_value=MagicMock())
    return runner


def _selection_with_scores(scores_per_seg: list[list[float]]):
    sel = MagicMock()
    sel.segment_assets = []
    for i, scores in enumerate(scores_per_seg):
        sa = MagicMock()
        sa.per_asset_judge_scores = scores
        sa.segment_id = f"seg-{i}"
        sa.segment = MagicMock(segment_id=f"seg-{i}")
        sel.segment_assets.append(sa)
    return sel


class TestSoftThreshold:
    def test_disabled_by_default_no_rewrite(self):
        """With threshold=None, no soft rewrite fires even for low scores."""
        runner = _make_runner()
        sel = _selection_with_scores([[0.3]])  # below any threshold
        runner.select_assets = MagicMock(return_value=sel)
        with patch("src.ui.pipeline_runner.settings") as mock_settings:
            mock_settings.rewrite_soft_threshold = None
            processed = MagicMock()
            processed.segments = []
            processed.style_config = MagicMock()
            result, _, _, _ = runner._attempt_aligned_selection(
                processed, MagicMock(), MagicMock()
            )
        assert result is sel
        runner._rewrite_segment.assert_not_called()

    def test_fires_below_threshold(self):
        """With threshold=0.5 and min_score=0.3, rewrite fires once."""
        runner = _make_runner()
        low_sel = _selection_with_scores([[0.3]])
        high_sel = _selection_with_scores([[0.8]])
        runner.select_assets = MagicMock(side_effect=[low_sel, high_sel])
        seg = ScriptSegment(
            segment_id="seg-0",
            segment_text="x",
            segment_type="body",
            target_duration=3.0,
            visual_search_queries=[],
            visual_style_hint="",
        )
        processed = _make_processed([seg])
        with patch("src.ui.pipeline_runner.settings") as mock_settings:
            mock_settings.rewrite_soft_threshold = 0.5
            result, _, _, _ = runner._attempt_aligned_selection(
                processed, MagicMock(), MagicMock()
            )
        runner._rewrite_segment.assert_called_once()
        assert result is high_sel

    def test_skips_when_all_above_threshold(self):
        """Segments all >= threshold trigger no rewrite."""
        runner = _make_runner()
        sel = _selection_with_scores([[0.9], [0.85]])
        runner.select_assets = MagicMock(return_value=sel)
        with patch("src.ui.pipeline_runner.settings") as mock_settings:
            mock_settings.rewrite_soft_threshold = 0.5
            processed = MagicMock()
            processed.segments = []
            processed.style_config = MagicMock()
            result, _, _, _ = runner._attempt_aligned_selection(
                processed, MagicMock(), MagicMock()
            )
        assert result is sel
        runner._rewrite_segment.assert_not_called()

    def test_respects_max_rewrite_attempts(self):
        """Soft rewrites count toward MAX_REWRITE_ATTEMPTS cap."""
        runner = _make_runner()
        low_sel = _selection_with_scores([[0.3]])
        # Always returns low-score selection, so soft path would loop forever without cap
        runner.select_assets = MagicMock(return_value=low_sel)
        seg = ScriptSegment(
            segment_id="seg-0",
            segment_text="x",
            segment_type="body",
            target_duration=3.0,
            visual_search_queries=[],
            visual_style_hint="",
        )
        processed = _make_processed([seg])
        with patch("src.ui.pipeline_runner.settings") as mock_settings:
            mock_settings.rewrite_soft_threshold = 0.5
            runner._attempt_aligned_selection(processed, MagicMock(), MagicMock())
        # Should stop after MAX_REWRITE_ATTEMPTS rewrites, not infinite loop
        assert runner._rewrite_segment.call_count <= MAX_REWRITE_ATTEMPTS
