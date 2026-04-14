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


def test_select_all_shot_plan_plumbs_style_anchor_first_clip(monkeypatch):
    """When anchor_mode='first_clip', the shot-plan path must pass a non-None
    style_anchor into _select_for_shot_plan (derived from the hook segment's
    first asset). Today it hardcodes None — this test pins the fix."""
    from src.pipeline.asset_selector import AssetSelector, SegmentAssets, SelectionResult
    from src.pipeline.brief_processor import ScriptSegment, StyleConfig
    from src.pipeline.shot_planner import ShotPlan, Shot
    import numpy as np

    selector = AssetSelector()

    seg1 = ScriptSegment(
        segment_text="hook", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    seg2 = ScriptSegment(
        segment_text="body", segment_type="body", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    shot = Shot(index=0, start_sec=0.0, end_sec=2.0, narration_excerpt="x", visual_queries=["q"])
    shot_plan = ShotPlan(shots_by_segment={seg1.segment_id: [shot], seg2.segment_id: [shot]})

    captured_style_anchors: list = []

    def fake_select_for_shot_plan(*, segment, shots, database, embedding_service,
                                  style_anchor, style_consistency, selected_asset_ids, tags=None):
        captured_style_anchors.append(style_anchor)
        from src.assets.database import AssetRecord
        from uuid import uuid4 as _uuid4
        fake_asset = AssetRecord(
            id=_uuid4(), file_path="x.mp4", filename="x.mp4", duration_seconds=2.0,
            content_embedding=np.ones(1152, dtype=np.float32),
            style_embedding=np.ones(1152, dtype=np.float32),
        )
        return SegmentAssets(
            segment=segment, assets=[fake_asset],
            total_duration=2.0, needs_trimming=False,
            avg_content_score=0.5, avg_style_score=0.5,
            per_asset_content_scores=[0.5], per_asset_style_scores=[0.5],
        )

    monkeypatch.setattr(selector, "_select_for_shot_plan", fake_select_for_shot_plan)

    style_cfg = StyleConfig(consistency=0.5, anchor_mode="first_clip", reference_path=None, tags=[])
    selector._select_all_shot_plan(
        segments=[seg1, seg2], shot_plan=shot_plan,
        database=MagicMock(), embedding_service=MagicMock(),
        style_config=style_cfg,
    )
    # The first (hook) segment has no prior anchor, so None is acceptable.
    # The second segment must see the style_embedding from the hook's first asset.
    assert len(captured_style_anchors) == 2
    assert captured_style_anchors[1] is not None, (
        "second segment must receive a non-None style_anchor from the hook clip"
    )


def test_shot_plan_populates_alternatives_and_shots():
    """The shot-plan path must fill sa.alternatives and sa.shots 1:1 with picks."""
    from src.pipeline.asset_selector import AssetSelector
    from src.pipeline.brief_processor import ScriptSegment, StyleConfig
    from src.pipeline.shot_planner import ShotPlan, Shot
    from src.assets.database import AssetRecord
    from uuid import uuid4 as _uuid4
    import numpy as np

    def _mk(i):
        return AssetRecord(
            id=_uuid4(),
            file_path=f"a{i}.mp4",
            filename=f"a{i}.mp4",
            duration_seconds=3.0,
            content_embedding=np.array([float(i)] * 1152, dtype=np.float32) / 10.0,
            style_embedding=np.array([0.5] * 1152, dtype=np.float32),
        )
    pool = [_mk(i) for i in range(6)]

    class FakeDB:
        def search_by_content(self, embedding, limit, filters=None):
            return pool
        def get_keyframes_for_assets(self, ids):
            return {aid: [] for aid in ids}

    class FakeEmb:
        def embed_text(self, q):
            return np.ones(1152, dtype=np.float32)

    selector = AssetSelector()

    seg = ScriptSegment(
        segment_text="hello",
        segment_type="hook",
        target_duration=3.0,
        visual_search_queries=["q"],
        visual_style_hint="",
    )
    shot = Shot(index=0, start_sec=0.0, end_sec=3.0, narration_excerpt="hello", visual_queries=["q"])
    shot_plan = ShotPlan(shots_by_segment={seg.segment_id: [shot]})
    style_cfg = StyleConfig(consistency=0.5, anchor_mode="none", reference_path=None, tags=[])

    result = selector.select(
        segments=[seg], style_config=style_cfg,
        database=FakeDB(), embedding_service=FakeEmb(),
        shot_plan=shot_plan,
    )

    sa = result.segment_assets[0]
    assert sa.shots is not None, "shot-plan path must set sa.shots"
    assert len(sa.shots) == len(sa.assets)
    assert sa.shots[0] is shot
    assert len(sa.alternatives) == 1
    assert len(sa.alternatives[0]) > 0, "alternatives slot must be non-empty"
    assert len(sa.per_alternative_content_scores) == 1
    assert len(sa.per_alternative_content_scores[0]) == len(sa.alternatives[0])
    assert len(sa.per_alternative_style_scores) == 1
    assert len(sa.per_alternative_style_scores[0]) == len(sa.alternatives[0])
