# tests/pipeline/test_asset_selector_per_shot.py
from unittest.mock import MagicMock
import numpy as np
import pytest
from src.pipeline.asset_selector import AssetSelector
from src.pipeline.brief_processor import ScriptSegment, StyleConfig
from src.pipeline.shot_planner import Shot, ShotPlan
from src.assets.database import AssetRecord
from src.pipeline.vision_judge import JudgeVerdict


def _fake_asset(uid, dur=5.0):
    return AssetRecord(
        id=uid, file_path=f"/tmp/{uid}.mp4", filename=f"{uid}.mp4", duration_seconds=dur,
        content_embedding=np.random.RandomState(hash(uid) & 0xffff).randn(1152).astype(np.float32),
        style_embedding=None, metadata={}, tags=[],
    )


def _fake_asset_with_embedding(uid, embedding, dur=5.0):
    """Create an asset with a specific content_embedding for deterministic scoring."""
    return AssetRecord(
        id=uid, file_path=f"/tmp/{uid}.mp4", filename=f"{uid}.mp4", duration_seconds=dur,
        content_embedding=embedding.astype(np.float32),
        style_embedding=None, metadata={}, tags=[],
    )


def test_select_uses_shot_plan_when_provided():
    import uuid
    a1, a2, a3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [_fake_asset(a1), _fake_asset(a2), _fake_asset(a3)]
    fake_db.get_keyframes_for_assets.return_value = {}
    fake_emb = MagicMock()
    fake_emb.embed_text.side_effect = lambda q: np.random.randn(1152).astype(np.float32)

    seg = ScriptSegment(
        segment_text="hello world", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=1.0, narration_excerpt="hello", visual_queries=["q1", "q2"]),
        Shot(index=1, start_sec=1.0, end_sec=2.0, narration_excerpt="world", visual_queries=["q3"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.5, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )
    sa = result.segment_assets[0]
    assert len(sa.assets) == 2
    assert len(sa.clip_trim_specs) == 2
    assert sa.clip_trim_specs[0].duration_sec == 1.0
    assert sa.clip_trim_specs[1].duration_sec == 1.0


def test_vision_judge_overrides_scorer_top1():
    """Judge's choice must win even when the scorer would pick a different asset."""
    import uuid

    a1_id = uuid.uuid4()
    a2_id = uuid.uuid4()

    # Build a fixed query embedding so we control the dot products.
    # a1 aligns perfectly with the query => scorer picks a1.
    # a2 is orthogonal to the query => scorer ranks a2 below a1.
    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    a1_emb = np.zeros(1152, dtype=np.float32)
    a1_emb[0] = 1.0  # dot(query, a1) = 1.0 — highest

    a2_emb = np.zeros(1152, dtype=np.float32)
    a2_emb[1] = 1.0  # dot(query, a2) = 0.0 — lower

    asset_a1 = _fake_asset_with_embedding(a1_id, a1_emb)
    asset_a2 = _fake_asset_with_embedding(a2_id, a2_emb)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [asset_a1, asset_a2]
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb

    # Judge prefers a2 over a1.
    fake_judge = MagicMock()
    fake_judge.rank.return_value = [
        JudgeVerdict(asset_id=str(a2_id), score=90, reason="better visual match"),
        JudgeVerdict(asset_id=str(a1_id), score=40, reason="too generic"),
    ]

    seg = ScriptSegment(
        segment_text="product demo", segment_type="hook", target_duration=2.0,
        visual_search_queries=["product"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=1.0, narration_excerpt="buy now", visual_queries=["product close-up"]),
        Shot(index=1, start_sec=1.0, end_sec=2.0, narration_excerpt="limited offer", visual_queries=["sale"]),
    ]})

    selector = AssetSelector(top_k_per_query=24, vision_judge=fake_judge, vision_judge_top_k=12)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa = result.segment_assets[0]
    # The judge should have overridden the scorer — shot 0 must use a2, not a1.
    assert sa.assets[0].id == a2_id, (
        f"Expected judge winner a2={a2_id}, got {sa.assets[0].id}"
    )
    # Fix 2: content_score is the raw scorer composite, NOT the judge score.
    # The judge score (90/100 = 0.9) lives in per_asset_judge_scores.
    assert sa.per_asset_judge_scores[0] == pytest.approx(0.9, abs=1e-6)
    # content_score must NOT be 0.9 — it's the scorer's composite (a different scale).
    assert abs(sa.per_asset_content_scores[0] - 0.9) > 1e-6


def test_vision_judge_none_keeps_scorer_top1():
    """With vision_judge=None, legacy scorer-picks-top-1 behavior is unchanged."""
    import uuid

    a1_id = uuid.uuid4()
    a2_id = uuid.uuid4()

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    a1_emb = np.zeros(1152, dtype=np.float32)
    a1_emb[0] = 1.0  # scorer top-1

    a2_emb = np.zeros(1152, dtype=np.float32)
    a2_emb[1] = 1.0  # scorer lower

    asset_a1 = _fake_asset_with_embedding(a1_id, a1_emb)
    asset_a2 = _fake_asset_with_embedding(a2_id, a2_emb)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [asset_a1, asset_a2]
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb

    seg = ScriptSegment(
        segment_text="product demo", segment_type="hook", target_duration=2.0,
        visual_search_queries=["product"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=1.0, narration_excerpt="buy now", visual_queries=["product close-up"]),
        Shot(index=1, start_sec=1.0, end_sec=2.0, narration_excerpt="limited offer", visual_queries=["sale"]),
    ]})

    # No judge — should pick a1 (scorer's top-1)
    selector = AssetSelector(top_k_per_query=24, vision_judge=None)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa = result.segment_assets[0]
    assert sa.assets[0].id == a1_id, (
        f"Expected scorer winner a1={a1_id}, got {sa.assets[0].id}"
    )
    # Fix 2: no judge fired, so judge scores list must be empty.
    assert sa.per_asset_judge_scores == []
