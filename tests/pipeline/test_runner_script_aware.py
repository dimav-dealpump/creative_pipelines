"""Tests for PipelineRunner script-aware rewrite integration (Task 8)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.config import PipelineTier
from src.pipeline.brief_processor import (
    CreativeBrief,
    ProcessedBrief,
    ScriptSegment,
    StyleConfig,
    PlatformSpecs,
)
from src.pipeline.script_aware_rewrite import (
    ScriptAwareRewriteResult,
    RewriteDecision,
    RewriterOutput,
)


@pytest.fixture
def minimal_brief():
    return CreativeBrief(
        hook_text="hook",
        body_text="body",
        cta_text="cta",
        duration_target=15,
    )


@pytest.fixture
def minimal_processed():
    seg = ScriptSegment(
        segment_text="body line",
        segment_type="body",
        target_duration=5.0,
        visual_search_queries=["q1"],
        visual_style_hint="",
    )
    return ProcessedBrief(
        full_script="body line",
        segments=[seg],
        platform_specs=PlatformSpecs.for_platform("meta"),
        style_config=StyleConfig(
            consistency=0.5,
            anchor_mode="first_clip",
            reference_path=None,
        ),
    )


def _build_patched_runner(tier=PipelineTier.FAST):
    """Construct a PipelineRunner with heavy deps mocked out."""
    from src.ui.pipeline_runner import PipelineRunner
    with patch("src.ui.pipeline_runner.AssetDatabase"), \
         patch("src.ui.pipeline_runner.EmbeddingService"), \
         patch("src.ui.pipeline_runner.BriefProcessor"), \
         patch("src.ui.pipeline_runner.AssetSelector"), \
         patch("src.ui.pipeline_runner.AssetIngestor"), \
         patch("src.ui.pipeline_runner.Stage1Pipeline"):
        runner = PipelineRunner(tier=tier)
    return runner


def test_runner_script_aware_disabled_when_flag_off(minimal_brief, minimal_processed):
    minimal_brief.script_aware_rewrite = False
    runner = _build_patched_runner()
    runner.asset_selector = MagicMock()

    result = runner.run_script_aware_rewrite(minimal_processed, minimal_brief)
    assert result.total_rewrites == 0
    runner.asset_selector.select.assert_not_called()


def test_runner_script_aware_runs_when_flag_on(minimal_brief, minimal_processed):
    minimal_brief.script_aware_rewrite = True
    runner = _build_patched_runner()

    weak_sa = MagicMock()
    weak_sa.segment = minimal_processed.segments[0]
    weak_sa.per_asset_content_scores = [0.10]  # below default threshold 0.18
    weak_sa.assets = [MagicMock(caption_text="close-but-no")]
    sel_result = MagicMock(
        segment_assets=[weak_sa],
        style_anchor_embedding=None,
    )
    runner.asset_selector = MagicMock()
    runner.asset_selector.select.return_value = sel_result
    runner.asset_selector.candidates_per_query = 10

    new_sa = MagicMock()
    new_sa.per_asset_content_scores = [0.80]
    runner.asset_selector._select_for_segment.return_value = new_sa

    with patch("src.ui.pipeline_runner._build_script_aware_rewriter") as mk_rw:
        rw = MagicMock()
        rw.rewrite.return_value = RewriterOutput(
            new_text="new body",
            new_queries=["new-q"],
            cost_usd=0.001,
        )
        mk_rw.return_value = rw

        result = runner.run_script_aware_rewrite(minimal_processed, minimal_brief)

    assert result.total_rewrites == 1
    assert minimal_processed.segments[0].segment_text == "new body"


def test_apply_flagged_review_sets_needs_review():
    from src.ui.pipeline_runner import _apply_flagged_review

    sa = MagicMock()
    sa.segment = MagicMock(segment_id="seg-X")
    sa.needs_review = False
    selection = MagicMock(segment_assets=[sa])

    _apply_flagged_review(selection, {"seg-X"})
    assert sa.needs_review is True


def test_apply_flagged_review_noop_on_empty_set():
    from src.ui.pipeline_runner import _apply_flagged_review

    sa = MagicMock()
    sa.segment = MagicMock(segment_id="seg-X")
    sa.needs_review = False
    selection = MagicMock(segment_assets=[sa])

    _apply_flagged_review(selection, set())
    assert sa.needs_review is False


def test_runner_script_aware_degrades_on_selector_exception(
    minimal_brief, minimal_processed,
):
    """If pre-TTS retrieval raises, return empty result rather than crash."""
    minimal_brief.script_aware_rewrite = True
    runner = _build_patched_runner()
    runner.asset_selector = MagicMock()
    runner.asset_selector.select.side_effect = RuntimeError("DB down")
    runner.asset_selector.candidates_per_query = 10

    with patch("src.ui.pipeline_runner._build_script_aware_rewriter") as mk_rw:
        result = runner.run_script_aware_rewrite(minimal_processed, minimal_brief)

    assert result.total_rewrites == 0
    assert result.decisions == []
    # Rewriter should NOT have been built (we bailed before that)
    mk_rw.assert_not_called()


def test_flag_off_pipeline_invokes_no_script_aware_calls(minimal_brief, minimal_processed):
    """With flag off, run_script_aware_rewrite short-circuits before building
    the rewriter AND before any pre-TTS retrieval call."""
    minimal_brief.script_aware_rewrite = False
    runner = _build_patched_runner()
    runner.asset_selector = MagicMock()

    with patch("src.ui.pipeline_runner._build_script_aware_rewriter") as mk_rw:
        result = runner.run_script_aware_rewrite(minimal_processed, minimal_brief)

    assert result.total_rewrites == 0
    assert result.decisions == []
    assert result.flagged_segment_ids == set()
    runner.asset_selector.select.assert_not_called()
    runner.asset_selector._select_for_segment.assert_not_called()
    mk_rw.assert_not_called()
