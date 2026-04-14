"""Tests for PipelineRunner.replace_clip_in_selection shot-plan handling."""
from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

import numpy as np

from src.pipeline.asset_selector import SegmentAssets, SelectionResult, TrimSpec
from src.pipeline.brief_processor import ScriptSegment
from src.pipeline.shot_planner import Shot
from src.assets.database import AssetRecord


def _mk_asset(duration_sec: float) -> AssetRecord:
    return AssetRecord(
        id=uuid4(),
        file_path="x.mp4",
        filename="x.mp4",
        duration_seconds=duration_sec,
        content_embedding=np.ones(1152, dtype=np.float32),
        style_embedding=np.ones(1152, dtype=np.float32),
    )


def _mk_runner():
    from src.ui.pipeline_runner import PipelineRunner
    runner = PipelineRunner.__new__(PipelineRunner)  # bypass __init__
    fake_db = MagicMock()
    fake_db.get_keyframes_for_assets.return_value = {}
    runner.database = fake_db
    fake_selector = MagicMock()
    fake_selector._compute_coherence.return_value = 0.9
    runner.asset_selector = fake_selector
    return runner


def test_replace_clip_shot_plan_recomputes_trim_clamped_to_short_asset():
    """Replacing a shot-plan clip with a shorter asset clamps trim to the new asset."""
    runner = _mk_runner()
    seg = ScriptSegment(
        segment_text="x", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    shot = Shot(index=0, start_sec=0.0, end_sec=1.5, narration_excerpt="x", visual_queries=["q"])
    old_asset = _mk_asset(5.0)
    sa = SegmentAssets(
        segment=seg,
        assets=[old_asset],
        total_duration=1.5,
        needs_trimming=False,
        avg_content_score=0.5,
        avg_style_score=0.5,
        per_asset_content_scores=[0.5],
        per_asset_style_scores=[0.5],
        alternatives=[[]],
        per_alternative_content_scores=[[]],
        per_alternative_style_scores=[[]],
        clip_trim_specs=[TrimSpec(start_sec=1.0, duration_sec=1.5, anchor_keyframe_ts=1.75)],
        shots=[shot],
    )
    selection = SelectionResult(
        segment_assets=[sa], style_anchor_asset_id=None,
        style_coherence_score=0.9, anchor_mode="none",
    )

    new_asset = _mk_asset(1.0)  # shorter than shot.duration (1.5)
    updated = runner.replace_clip_in_selection(
        selection=selection,
        segment_index=0,
        clip_index=0,
        new_asset=new_asset,
        query_embeddings=[np.ones(1152, dtype=np.float32)],
        style_anchor=None,
    )
    sa2 = updated.segment_assets[0]
    assert sa2.assets[0] is new_asset
    assert len(sa2.clip_trim_specs) == 1
    # Clamped to the new asset's natural duration (1.0 < 1.5)
    assert sa2.clip_trim_specs[0].duration_sec == 1.0
    # Start must fit: natural_dur - trim_dur = 0.0
    assert sa2.clip_trim_specs[0].start_sec == 0.0


def test_replace_clip_shot_plan_preserves_shot_duration_when_asset_longer():
    """Replacing with a long-enough asset preserves the original shot duration."""
    runner = _mk_runner()
    seg = ScriptSegment(
        segment_text="x", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    shot = Shot(index=0, start_sec=0.0, end_sec=1.5, narration_excerpt="x", visual_queries=["q"])
    old_asset = _mk_asset(5.0)
    sa = SegmentAssets(
        segment=seg,
        assets=[old_asset],
        total_duration=1.5,
        needs_trimming=False,
        avg_content_score=0.5,
        avg_style_score=0.5,
        per_asset_content_scores=[0.5],
        per_asset_style_scores=[0.5],
        alternatives=[[]],
        per_alternative_content_scores=[[]],
        per_alternative_style_scores=[[]],
        clip_trim_specs=[TrimSpec(start_sec=1.0, duration_sec=1.5, anchor_keyframe_ts=1.75)],
        shots=[shot],
    )
    selection = SelectionResult(
        segment_assets=[sa], style_anchor_asset_id=None,
        style_coherence_score=0.9, anchor_mode="none",
    )

    new_asset = _mk_asset(4.0)  # longer than shot.duration
    updated = runner.replace_clip_in_selection(
        selection=selection,
        segment_index=0,
        clip_index=0,
        new_asset=new_asset,
        query_embeddings=[np.ones(1152, dtype=np.float32)],
        style_anchor=None,
    )
    sa2 = updated.segment_assets[0]
    assert sa2.clip_trim_specs[0].duration_sec == 1.5  # matches shot.duration
    assert 0.0 <= sa2.clip_trim_specs[0].start_sec <= 2.5  # fits inside 4.0s asset


def test_replace_clip_non_shot_plan_uses_legacy_path():
    """sa.shots=None should route through the existing duration-override path."""
    runner = _mk_runner()
    seg = ScriptSegment(
        segment_text="x", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    old_asset = _mk_asset(3.0)
    sa = SegmentAssets(
        segment=seg,
        assets=[old_asset],
        total_duration=3.0,
        needs_trimming=False,
        avg_content_score=0.5,
        avg_style_score=0.5,
        per_asset_content_scores=[0.5],
        per_asset_style_scores=[0.5],
        alternatives=[[]],
        per_alternative_content_scores=[[]],
        per_alternative_style_scores=[[]],
        shots=None,
    )
    selection = SelectionResult(
        segment_assets=[sa], style_anchor_asset_id=None,
        style_coherence_score=0.9, anchor_mode="none",
    )

    new_asset = _mk_asset(2.5)
    updated = runner.replace_clip_in_selection(
        selection=selection,
        segment_index=0,
        clip_index=0,
        new_asset=new_asset,
        query_embeddings=[np.ones(1152, dtype=np.float32)],
        style_anchor=None,
    )
    sa2 = updated.segment_assets[0]
    assert sa2.assets[0] is new_asset
    # legacy path: total_duration recomputed from natural durations
    assert abs(sa2.total_duration - 2.5) < 0.01
