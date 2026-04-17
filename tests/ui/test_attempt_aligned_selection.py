"""Orchestration loop tests for PipelineRunner._attempt_aligned_selection.

All I/O mocked — these tests exercise the rewrite-loop control flow only.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.pipeline.asset_selector import ZeroClipsError
from src.pipeline.brief_processor import (
    PlatformSpecs,
    ProcessedBrief,
    ScriptSegment,
    StyleConfig,
)
from src.ui.pipeline_runner import MAX_REWRITE_ATTEMPTS, PipelineRunner


def _make_runner():
    """Minimal PipelineRunner with mocked dependencies, bypassing __init__."""
    runner = PipelineRunner.__new__(PipelineRunner)
    runner.tier = "aligned"
    runner.total_rewrite_cost_usd = 0.0
    runner._rewrite_segment = MagicMock(return_value="New text")
    runner._regenerate_voiceover = MagicMock(return_value=MagicMock())
    runner.plan_shots = MagicMock(return_value=MagicMock())
    return runner


def _make_processed(segment_id: str = "seg-1"):
    """Build a real ProcessedBrief with one body segment so dataclasses.replace works."""
    seg = ScriptSegment(
        segment_text="original narration text",
        segment_type="body",
        target_duration=3.0,
        visual_search_queries=["query one", "query two"],
        visual_style_hint="",
        segment_id=segment_id,
    )
    return ProcessedBrief(
        full_script="original narration text",
        segments=[seg],
        platform_specs=PlatformSpecs.for_platform("meta"),
        style_config=StyleConfig(
            consistency=0.5,
            anchor_mode="auto",
            reference_path=None,
        ),
    )


class TestAttemptAlignedSelection:
    def test_success_path_no_rewrite(self):
        runner = _make_runner()
        expected = MagicMock()
        expected.segment_assets = []
        runner.select_assets = MagicMock(return_value=expected)

        processed = _make_processed()
        result, vo, proc, sp = runner._attempt_aligned_selection(
            processed, MagicMock(), MagicMock()
        )

        assert result is expected
        runner._rewrite_segment.assert_not_called()
        runner._regenerate_voiceover.assert_not_called()

    def test_rewrite_then_success(self):
        runner = _make_runner()
        err = ZeroClipsError("seg-1", "some narration")
        success = MagicMock()
        success.segment_assets = []
        runner.select_assets = MagicMock(side_effect=[err, success])

        processed = _make_processed()
        result, vo, proc, sp = runner._attempt_aligned_selection(
            processed, MagicMock(), MagicMock()
        )

        assert result is success
        runner._rewrite_segment.assert_called_once()
        runner._regenerate_voiceover.assert_called_once()

    def test_max_attempts_guard(self):
        runner = _make_runner()
        err = ZeroClipsError("seg-1", "narration")
        fallback = MagicMock()
        fallback.segment_assets = []
        # MAX_REWRITE_ATTEMPTS rewrites consumed, next shot-plan call errs,
        # then fallback (shot_plan=None) succeeds.
        runner.select_assets = MagicMock(
            side_effect=[err] * (MAX_REWRITE_ATTEMPTS + 1) + [fallback],
        )

        processed = _make_processed()
        runner._attempt_aligned_selection(
            processed, MagicMock(), MagicMock()
        )

        assert runner._rewrite_segment.call_count <= MAX_REWRITE_ATTEMPTS

    def test_rewriter_none_falls_back_immediately(self):
        runner = _make_runner()
        runner._rewrite_segment = MagicMock(return_value=None)
        err = ZeroClipsError("seg-2", "body text")
        fallback = MagicMock()
        fallback.segment_assets = []
        runner.select_assets = MagicMock(side_effect=[err, fallback])

        processed = _make_processed()
        runner._attempt_aligned_selection(
            processed, MagicMock(), MagicMock()
        )

        runner._rewrite_segment.assert_called_once()
        runner._regenerate_voiceover.assert_not_called()

    def test_hook_segment_not_rewritten(self):
        # _rewrite_segment itself enforces "body only"; this test mirrors it by
        # returning None (what _rewrite_segment would do for a hook/CTA).
        runner = _make_runner()
        runner._rewrite_segment = MagicMock(return_value=None)
        err = ZeroClipsError("hook-seg", "Buy now!")
        fallback = MagicMock()
        fallback.segment_assets = []
        runner.select_assets = MagicMock(side_effect=[err, fallback])

        processed = _make_processed()
        runner._attempt_aligned_selection(
            processed, MagicMock(), MagicMock()
        )

        runner._rewrite_segment.assert_called_once()


class TestRunAlignedSelectionWiring:
    def test_aligned_tier_delegates_to_attempt(self):
        """run_aligned_selection routes ALIGNED tier to _attempt_aligned_selection."""
        from src.config import PipelineTier
        runner = PipelineRunner.__new__(PipelineRunner)
        runner.tier = PipelineTier.ALIGNED
        runner._attempt_aligned_selection = MagicMock(
            return_value=("sel", "vo", "proc", "sp")
        )
        result = runner.run_aligned_selection("p", "v", "b")
        runner._attempt_aligned_selection.assert_called_once_with("p", "v", "b", progress_callback=None)
        assert result == ("sel", "vo", "proc", "sp")

    def test_fast_tier_skips_attempt(self):
        """run_aligned_selection in FAST tier does NOT call _attempt_aligned_selection."""
        from src.config import PipelineTier
        runner = PipelineRunner.__new__(PipelineRunner)
        runner.tier = PipelineTier.FAST
        runner._attempt_aligned_selection = MagicMock()
        runner.select_assets = MagicMock(return_value="fast_sel")

        processed = MagicMock()
        processed.segments = []
        processed.style_config = MagicMock()

        brief = MagicMock()
        brief.character_id = None
        brief.character_consistency = False
        selection, vo, proc, shot_plan = runner.run_aligned_selection(processed, "vo_in", brief)
        runner._attempt_aligned_selection.assert_not_called()
        runner.select_assets.assert_called_once()
        assert selection == "fast_sel"
        assert vo == "vo_in"
        assert proc is processed
        assert shot_plan is None
