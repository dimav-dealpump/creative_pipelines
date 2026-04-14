"""Tests for judge re-score on clip replacement (Phase 2c)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest

from src.config import PipelineTier
from src.pipeline.asset_selector import SegmentAssets, SelectionResult, TrimSpec
from src.pipeline.brief_processor import ScriptSegment
from src.pipeline.shot_planner import Shot
from src.assets.database import AssetRecord


def _mk_asset(duration: float = 3.0) -> AssetRecord:
    return AssetRecord(
        id=uuid4(),
        file_path="clip.mp4",
        filename="clip.mp4",
        duration_seconds=duration,
        content_embedding=np.ones(1152, dtype=np.float32),
        style_embedding=np.ones(1152, dtype=np.float32),
    )


def _mk_runner(tier: PipelineTier, mock_vision_judge=None):
    """Build a PipelineRunner without __init__ and inject deps manually."""
    from src.ui.pipeline_runner import PipelineRunner
    runner = PipelineRunner.__new__(PipelineRunner)
    runner.tier = tier
    runner._vision_judge = mock_vision_judge

    fake_db = MagicMock()
    fake_db.get_keyframes_for_assets.return_value = {}
    runner.database = fake_db

    fake_selector = MagicMock()
    fake_selector._compute_coherence.return_value = 0.9
    runner.asset_selector = fake_selector
    return runner


def _mk_selection(sa: SegmentAssets) -> SelectionResult:
    return SelectionResult(
        segment_assets=[sa],
        style_anchor_asset_id=None,
        style_coherence_score=0.9,
        anchor_mode="none",
    )


def _mk_sa(shots, judge_scores) -> SegmentAssets:
    seg = ScriptSegment(
        segment_text="Hook text.",
        segment_type="hook",
        target_duration=2.0,
        visual_search_queries=["action shot"],
        visual_style_hint="",
    )
    old_asset = _mk_asset(4.0)
    return SegmentAssets(
        segment=seg,
        assets=[old_asset],
        total_duration=4.0,
        needs_trimming=False,
        avg_content_score=0.6,
        avg_style_score=0.6,
        per_asset_content_scores=[0.6],
        per_asset_style_scores=[0.6],
        alternatives=[[]],
        per_alternative_content_scores=[[]],
        per_alternative_style_scores=[[]],
        shots=shots,
        per_asset_judge_scores=judge_scores,
        clip_trim_specs=(
            [TrimSpec(start_sec=0.0, duration_sec=2.0, anchor_keyframe_ts=1.0)]
            if shots is not None else []
        ),
    )


class TestJudgeRescoreOnReplacement:
    def test_aligned_tier_reruns_judge_and_updates_score(self):
        """On Aligned tier, replacing a shot-plan clip calls score_single and updates per_asset_judge_scores."""
        mock_vj = MagicMock()
        mock_vj.score_single.return_value = 0.88

        shot = Shot(
            index=0, start_sec=0.0, end_sec=2.0,
            narration_excerpt="Buy now.", visual_queries=["product"],
        )
        sa = _mk_sa(shots=[shot], judge_scores=[0.52])
        runner = _mk_runner(tier=PipelineTier.ALIGNED, mock_vision_judge=mock_vj)
        selection = _mk_selection(sa)

        new_asset = _mk_asset(3.0)
        runner.replace_clip_in_selection(
            selection=selection,
            segment_index=0,
            clip_index=0,
            new_asset=new_asset,
            query_embeddings=[np.ones(1152, dtype=np.float32)],
            style_anchor=None,
        )

        mock_vj.score_single.assert_called_once()
        assert abs(sa.per_asset_judge_scores[0] - 0.88) < 1e-6

    def test_fast_tier_does_not_call_score_single(self):
        """On Fast tier, score_single is never called even when shots are set."""
        mock_vj = MagicMock()
        shot = Shot(
            index=0, start_sec=0.0, end_sec=2.0,
            narration_excerpt="Buy now.", visual_queries=["product"],
        )
        sa = _mk_sa(shots=[shot], judge_scores=[0.52])
        runner = _mk_runner(tier=PipelineTier.FAST, mock_vision_judge=mock_vj)
        selection = _mk_selection(sa)

        new_asset = _mk_asset(3.0)
        runner.replace_clip_in_selection(
            selection=selection,
            segment_index=0,
            clip_index=0,
            new_asset=new_asset,
            query_embeddings=[np.ones(1152, dtype=np.float32)],
            style_anchor=None,
        )

        mock_vj.score_single.assert_not_called()
        # Original score unchanged
        assert abs(sa.per_asset_judge_scores[0] - 0.52) < 1e-6

    def test_aligned_tier_skips_rescore_when_shots_is_none(self):
        """Non-shot-plan assets (sa.shots=None) skip re-score on Aligned tier."""
        mock_vj = MagicMock()
        sa = _mk_sa(shots=None, judge_scores=[])
        runner = _mk_runner(tier=PipelineTier.ALIGNED, mock_vision_judge=mock_vj)
        selection = _mk_selection(sa)

        new_asset = _mk_asset(3.0)
        runner.replace_clip_in_selection(
            selection=selection,
            segment_index=0,
            clip_index=0,
            new_asset=new_asset,
            query_embeddings=[np.ones(1152, dtype=np.float32)],
            style_anchor=None,
        )

        mock_vj.score_single.assert_not_called()
