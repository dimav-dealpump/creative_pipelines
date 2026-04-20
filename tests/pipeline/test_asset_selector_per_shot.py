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
    fake_emb.embed_texts.side_effect = lambda qs: [fake_emb.embed_text(q) for q in qs]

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
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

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
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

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
                                  style_anchor, style_consistency, selected_asset_ids, tags=None,
                                  character_id=None):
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

        def embed_texts(self, texts):
            return [self.embed_text(q) for q in texts]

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


def test_multi_clip_fill_when_clip_shorter_than_shot():
    """When the best clip is shorter than the shot, additional clips fill the gap."""
    import uuid

    a1_id = uuid.uuid4()
    a2_id = uuid.uuid4()
    a3_id = uuid.uuid4()

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    a1_emb = np.zeros(1152, dtype=np.float32)
    a1_emb[0] = 1.0
    a2_emb = np.zeros(1152, dtype=np.float32)
    a2_emb[0] = 0.8
    a2_emb[1] = 0.6
    a3_emb = np.zeros(1152, dtype=np.float32)
    a3_emb[2] = 1.0

    asset_a1 = _fake_asset_with_embedding(a1_id, a1_emb, dur=2.0)
    asset_a2 = _fake_asset_with_embedding(a2_id, a2_emb, dur=2.0)
    asset_a3 = _fake_asset_with_embedding(a3_id, a3_emb, dur=2.0)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [asset_a1, asset_a2, asset_a3]
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

    seg = ScriptSegment(
        segment_text="long narration here", segment_type="body", target_duration=4.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=4.0, narration_excerpt="long narration here", visual_queries=["product"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa = result.segment_assets[0]
    assert len(sa.assets) == 2, f"Expected 2 clips, got {len(sa.assets)}"
    assert len(sa.clip_trim_specs) == 2
    total_trim = sum(t.duration_sec for t in sa.clip_trim_specs)
    assert abs(total_trim - 4.0) < 0.01, f"Expected ~4.0s total trim, got {total_trim}"
    for spec in sa.clip_trim_specs:
        assert spec.duration_sec <= 2.0 + 0.01
    assert sa.shots is not None
    assert len(sa.shots) == 2
    assert sa.shots[0].index == sa.shots[1].index == 0


def test_single_clip_sufficient_no_fill():
    """When clip duration >= shot duration, no fill clips are added (regression)."""
    import uuid

    a1_id = uuid.uuid4()

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    a1_emb = np.zeros(1152, dtype=np.float32)
    a1_emb[0] = 1.0

    asset_a1 = _fake_asset_with_embedding(a1_id, a1_emb, dur=5.0)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [asset_a1]
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

    seg = ScriptSegment(
        segment_text="short narration", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=2.0, narration_excerpt="short narration", visual_queries=["product"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa = result.segment_assets[0]
    assert len(sa.assets) == 1
    assert len(sa.clip_trim_specs) == 1
    assert sa.clip_trim_specs[0].duration_sec == pytest.approx(2.0, abs=0.01)


def test_multi_clip_fill_pool_exhaustion_logs_warning(caplog):
    """When candidates are exhausted before shot is filled, log a warning."""
    import uuid
    import logging

    a1_id = uuid.uuid4()

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    a1_emb = np.zeros(1152, dtype=np.float32)
    a1_emb[0] = 1.0

    asset_a1 = _fake_asset_with_embedding(a1_id, a1_emb, dur=2.0)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [asset_a1]
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

    seg = ScriptSegment(
        segment_text="very long narration", segment_type="body", target_duration=5.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=5.0, narration_excerpt="very long narration", visual_queries=["product"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    with caplog.at_level(logging.WARNING, logger="src.pipeline.asset_selector"):
        result = selector.select(
            segments=[seg], database=fake_db, embedding_service=fake_emb,
            style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
            shot_plan=plan,
        )

    sa = result.segment_assets[0]
    assert len(sa.assets) == 1
    assert sa.clip_trim_specs[0].duration_sec == pytest.approx(2.0, abs=0.01)
    assert sa.total_duration == pytest.approx(2.0, abs=0.01)
    assert any("fill" in r.message.lower() or "gap" in r.message.lower() or "exhaust" in r.message.lower() or "unfilled" in r.message.lower() for r in caplog.records)


def test_multi_clip_fill_small_residual_absorbed_by_tail_filler():
    """Remaining < 0.3s after main fill loop should be absorbed by a tail-filler clip.

    When the last picked clip used its full source duration (no headroom),
    the only way to cover the sub-MIN_FILL_DURATION residual is to add
    one more clip used for just the residual seconds.
    """
    import uuid

    a1_id = uuid.uuid4()
    a2_id = uuid.uuid4()

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    a1_emb = np.zeros(1152, dtype=np.float32)
    a1_emb[0] = 1.0
    a2_emb = np.zeros(1152, dtype=np.float32)
    a2_emb[0] = 0.8
    a2_emb[1] = 0.6

    asset_a1 = _fake_asset_with_embedding(a1_id, a1_emb, dur=2.0)
    asset_a2 = _fake_asset_with_embedding(a2_id, a2_emb, dur=2.0)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [asset_a1, asset_a2]
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

    seg = ScriptSegment(
        segment_text="narration", segment_type="hook", target_duration=2.2,
        visual_search_queries=["q"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=2.2, narration_excerpt="narration", visual_queries=["product"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa = result.segment_assets[0]
    assert len(sa.assets) == 2, "expected primary + tail-filler clip"
    assert sa.clip_trim_specs[0].duration_sec == pytest.approx(2.0, abs=0.01)
    assert sa.clip_trim_specs[1].duration_sec == pytest.approx(0.2, abs=0.01), (
        "tail-filler should absorb residual"
    )
    total = sum(t.duration_sec for t in sa.clip_trim_specs)
    assert total == pytest.approx(2.2, abs=0.01)


def test_multi_shot_residuals_each_absorbed_by_tail_filler():
    """Each shot's <0.3s residual is absorbed by its own tail-filler — no cumulative drift.

    Regression for the aligned-mode frozen-frame bug: with 8-13 shots in a
    typical brief, each silently dropping up to 0.3s, a 50s VO ended up with
    ~3.9s of frozen frame at the end. With per-shot tail-filler, the
    cumulative shortfall must be ~0.
    """
    import uuid

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    asset_emb = np.zeros(1152, dtype=np.float32)
    asset_emb[0] = 1.0

    # 6 distinct 2.0s assets so each of 3 shots has its own (primary + tail-filler) pair
    # — variety penalty keeps clips from being reused across shots.
    assets = [
        _fake_asset_with_embedding(uuid.uuid4(), asset_emb, dur=2.0)
        for _ in range(6)
    ]

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: list(assets)
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

    seg = ScriptSegment(
        segment_text="three shots", segment_type="body", target_duration=6.6,
        visual_search_queries=["q"], visual_style_hint="",
    )
    shots = [
        Shot(index=i, start_sec=i * 2.2, end_sec=(i + 1) * 2.2,
             narration_excerpt=f"shot {i}", visual_queries=["q"])
        for i in range(3)
    ]
    plan = ShotPlan(shots_by_segment={seg.segment_id: shots})

    selector = AssetSelector(top_k_per_query=24)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa = result.segment_assets[0]
    # Each shot picks 1 primary + 1 tail-filler = 6 clips total
    assert len(sa.clip_trim_specs) == 6, (
        f"expected 6 clips (3 shots × 2 each), got {len(sa.clip_trim_specs)}"
    )
    total = sum(t.duration_sec for t in sa.clip_trim_specs)
    assert total == pytest.approx(6.6, abs=0.05), (
        f"each shot's residual should be absorbed; got total={total}"
    )


def test_production_scale_13_shots_no_cumulative_drift():
    """Simulates the observed production bug: ~13 shots × ~0.2s residual = ~2.6s
    of cumulative shortfall. With tail-filler, total must match target within 0.1s.
    """
    import uuid

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0
    asset_emb = np.zeros(1152, dtype=np.float32)
    asset_emb[0] = 1.0

    n_shots = 13
    shot_dur = 2.2
    # 2 assets per shot (primary + tail-filler), all 2.0s — primary fills 2.0,
    # tail-filler absorbs the 0.2s residual.
    assets = [
        _fake_asset_with_embedding(uuid.uuid4(), asset_emb, dur=2.0)
        for _ in range(n_shots * 2)
    ]

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: list(assets)
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

    target = n_shots * shot_dur
    seg = ScriptSegment(
        segment_text="prod-scale", segment_type="body", target_duration=target,
        visual_search_queries=["q"], visual_style_hint="",
    )
    shots = [
        Shot(index=i, start_sec=i * shot_dur, end_sec=(i + 1) * shot_dur,
             narration_excerpt=f"shot {i}", visual_queries=["q"])
        for i in range(n_shots)
    ]
    plan = ShotPlan(shots_by_segment={seg.segment_id: shots})

    # top_k_per_query must be >= n_shots*2 so the RRF [:limit] slice doesn't
    # silently drop clips needed for tail-filling later shots.
    selector = AssetSelector(top_k_per_query=30)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa = result.segment_assets[0]
    total = sum(t.duration_sec for t in sa.clip_trim_specs)
    drift = target - total
    # Without the fix this drift would be ~2.6s (silent loss of 0.2s × 13 shots).
    # With tail-filler it must be ~0.
    assert drift == pytest.approx(0.0, abs=0.1), (
        f"cumulative drift over {n_shots} shots: {drift:.3f}s (target={target}, total={total})"
    )


def test_multi_shot_segment_mixed_fill():
    """Segment with 2 shots: shot 0 needs fill, shot 1 doesn't. Verify parallel arrays."""
    import uuid

    a1_id = uuid.uuid4()
    a2_id = uuid.uuid4()
    a3_id = uuid.uuid4()

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    a1_emb = np.zeros(1152, dtype=np.float32)
    a1_emb[0] = 1.0
    a2_emb = np.zeros(1152, dtype=np.float32)
    a2_emb[0] = 0.8
    a2_emb[1] = 0.6
    a3_emb = np.zeros(1152, dtype=np.float32)
    a3_emb[0] = 0.7
    a3_emb[2] = 0.7

    asset_a1 = _fake_asset_with_embedding(a1_id, a1_emb, dur=2.0)
    asset_a2 = _fake_asset_with_embedding(a2_id, a2_emb, dur=2.0)
    asset_a3 = _fake_asset_with_embedding(a3_id, a3_emb, dur=5.0)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = lambda **kw: [asset_a1, asset_a2, asset_a3]
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

    seg = ScriptSegment(
        segment_text="two shot segment", segment_type="body", target_duration=6.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=4.0, narration_excerpt="first part", visual_queries=["product"]),
        Shot(index=1, start_sec=4.0, end_sec=6.0, narration_excerpt="second part", visual_queries=["lifestyle"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa = result.segment_assets[0]
    assert len(sa.assets) == 3, f"Expected 3 clips total, got {len(sa.assets)}"
    assert len(sa.clip_trim_specs) == 3
    assert len(sa.shots) == 3
    assert sa.shots[0].index == 0
    assert sa.shots[1].index == 0
    assert sa.shots[2].index == 1
    total = sum(t.duration_sec for t in sa.clip_trim_specs)
    assert abs(total - 6.0) < 0.01
    assert len(sa.per_asset_content_scores) == 3
    assert len(sa.per_asset_style_scores) == 3
    assert len(sa.alternatives) == 3


def test_requery_fills_gap_with_narration_targeted_clip():
    """When initial pool is exhausted, re-query using gap narration finds fresh clips."""
    import uuid

    a1_id = uuid.uuid4()
    a2_id = uuid.uuid4()

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0

    a1_emb = np.zeros(1152, dtype=np.float32)
    a1_emb[0] = 1.0
    a2_emb = np.zeros(1152, dtype=np.float32)
    a2_emb[0] = 0.9
    a2_emb[1] = 0.4

    # a1 is 2s (initial pool only), a2 is 2s (only found via re-query)
    asset_a1 = _fake_asset_with_embedding(a1_id, a1_emb, dur=2.0)
    asset_a2 = _fake_asset_with_embedding(a2_id, a2_emb, dur=2.0)

    fake_db = MagicMock()
    # Phase A fetch returns only a1 (pool of 1). Re-query returns a2 (fresh).
    # We use embed_text call tracking: Phase A embeds shot.visual_queries,
    # re-query embeds gap narration text. Different embed_text calls
    # → different _fetch_candidates → different search_by_content returns.
    search_call_embeddings = []

    def mock_search(**kw):
        emb = kw.get("embedding")
        search_call_embeddings.append(emb)
        # If embedding has non-zero element at index 1, it's a gap-text query
        if emb is not None and len(emb) > 1 and abs(float(emb[1])) > 0.01:
            return [asset_a2]
        return [asset_a1]

    fake_db.search_by_content.side_effect = mock_search
    fake_db.get_keyframes_for_assets.return_value = {}

    # Return different embeddings for gap text vs original queries
    gap_emb = np.zeros(1152, dtype=np.float32)
    gap_emb[0] = 0.7
    gap_emb[1] = 0.7  # distinguishable from query_emb

    def mock_embed(text):
        if "sip" in text.lower() or "slowly" in text.lower():
            return gap_emb
        return query_emb

    fake_emb = MagicMock()
    fake_emb.embed_text.side_effect = mock_embed
    fake_emb.embed_texts.side_effect = lambda texts: [mock_embed(t) for t in texts]

    seg = ScriptSegment(
        segment_text="pour the coffee and then sip it slowly", segment_type="body",
        target_duration=4.0,
        visual_search_queries=["q"], visual_style_hint="",
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=4.0,
             narration_excerpt="pour the coffee and then sip it slowly",
             visual_queries=["coffee pouring"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    result = selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa = result.segment_assets[0]
    # a1 from initial pool (2s) + a2 from re-query (2s) = 4s total
    assert len(sa.assets) == 2, f"Expected 2 clips, got {len(sa.assets)}"
    assert sa.assets[0].id == a1_id
    assert sa.assets[1].id == a2_id
    total = sum(t.duration_sec for t in sa.clip_trim_specs)
    assert abs(total - 4.0) < 0.01


# --------------------------------------------------------------------------- #
# Character consistency — Phase 3 (pass-through + fallback) tests             #
# --------------------------------------------------------------------------- #


def _character_test_db(assets, captured_calls):
    """MagicMock DB whose search_by_content records each kwargs invocation."""
    fake_db = MagicMock()

    def _search(**kw):
        captured_calls.append(kw)
        return list(assets)

    fake_db.search_by_content.side_effect = _search
    fake_db.get_keyframes_for_assets.return_value = {}
    return fake_db


def _character_test_setup(requires_character: bool, character_id):
    """Build a 2s shot-plan segment + identity query embedding for character tests."""
    import uuid

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0
    asset_emb = np.zeros(1152, dtype=np.float32)
    asset_emb[0] = 1.0

    assets = [_fake_asset_with_embedding(uuid.uuid4(), asset_emb, dur=2.0) for _ in range(3)]

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

    seg = ScriptSegment(
        segment_text="test", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
        requires_character=requires_character,
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=2.0, narration_excerpt="t", visual_queries=["q"]),
    ]})
    return seg, plan, assets, fake_emb


def test_character_id_passed_when_requires_character_true():
    """Shot-plan path: character_id flows to search_by_content when segment requires it."""
    import uuid
    cid = uuid.uuid4()
    seg, plan, assets, fake_emb = _character_test_setup(requires_character=True, character_id=cid)
    captured: list[dict] = []
    fake_db = _character_test_db(assets, captured)

    selector = AssetSelector(top_k_per_query=24)
    selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
        character_id=cid,
    )

    assert captured, "search_by_content should have been called at least once"
    assert all(c.get("character_id") == cid for c in captured), (
        f"Every search_by_content call should include character_id={cid}; got {captured}"
    )


def test_character_id_not_passed_when_requires_character_false():
    """requires_character=False segment: character_id is None even when brief sets one."""
    import uuid
    cid = uuid.uuid4()
    seg, plan, assets, fake_emb = _character_test_setup(requires_character=False, character_id=cid)
    captured: list[dict] = []
    fake_db = _character_test_db(assets, captured)

    selector = AssetSelector(top_k_per_query=24)
    selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
        character_id=cid,
    )

    assert captured
    assert all(c.get("character_id") is None for c in captured), (
        f"requires_character=False segment must not pass character_id; got {captured}"
    )


def test_character_id_not_passed_when_brief_has_no_character():
    """No character on brief: even requires_character=True segments query unfiltered."""
    seg, plan, assets, fake_emb = _character_test_setup(requires_character=True, character_id=None)
    captured: list[dict] = []
    fake_db = _character_test_db(assets, captured)

    selector = AssetSelector(top_k_per_query=24)
    selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
        character_id=None,
    )

    assert captured
    assert all(c.get("character_id") is None for c in captured)


def test_character_id_threaded_through_segment_path():
    """Per-segment path (no shot_plan): character_id reaches search_by_content."""
    import uuid
    cid = uuid.uuid4()

    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0
    asset_emb = np.zeros(1152, dtype=np.float32)
    asset_emb[0] = 1.0
    assets = [_fake_asset_with_embedding(uuid.uuid4(), asset_emb, dur=5.0) for _ in range(3)]

    captured: list[dict] = []
    fake_db = _character_test_db(assets, captured)

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

    seg = ScriptSegment(
        segment_text="t", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
        requires_character=True,
    )

    selector = AssetSelector(top_k_per_query=24)
    selector.select(
        segments=[seg], database=fake_db, embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="first_clip", reference_path=None),
        character_id=cid,
    )

    assert captured
    assert all(c.get("character_id") == cid for c in captured), (
        f"per-segment path should propagate character_id; got {captured}"
    )


# --------------------------------------------------------------------------- #
# Character filter fallback                                                   #
# --------------------------------------------------------------------------- #


def test_character_filter_fallback_on_few_candidates(caplog):
    """When character filter returns <MIN_CHARACTER_CANDIDATES, fall back to generic + warn."""
    import logging
    import uuid
    from src.pipeline.asset_selector import MIN_CHARACTER_CANDIDATES

    cid = uuid.uuid4()
    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0
    asset_emb = np.zeros(1152, dtype=np.float32)
    asset_emb[0] = 1.0

    one_filtered = _fake_asset_with_embedding(uuid.uuid4(), asset_emb, dur=3.0)
    many_generic = [_fake_asset_with_embedding(uuid.uuid4(), asset_emb, dur=3.0) for _ in range(5)]

    captured: list[dict] = []

    def _search(**kw):
        captured.append(kw)
        if kw.get("character_id") is not None:
            return [one_filtered]  # below MIN_CHARACTER_CANDIDATES
        return list(many_generic)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = _search
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

    seg = ScriptSegment(
        segment_text="t", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
        requires_character=True,
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=2.0, narration_excerpt="t", visual_queries=["q"]),
    ]})

    assert MIN_CHARACTER_CANDIDATES > 1  # sanity for the test design

    selector = AssetSelector(top_k_per_query=24)
    with caplog.at_level(logging.WARNING):
        result = selector.select(
            segments=[seg], database=fake_db, embedding_service=fake_emb,
            style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
            shot_plan=plan,
            character_id=cid,
        )

    # Two calls: filtered (returned 1) then fallback unfiltered
    char_calls = [c for c in captured if c.get("character_id") is not None]
    none_calls = [c for c in captured if c.get("character_id") is None]
    assert char_calls, "Should have queried with character_id first"
    assert none_calls, "Should have re-queried without character_id after fallback"
    assert any("falling back to generic" in r.message.lower() for r in caplog.records), (
        f"Expected character fallback warning; got {[r.message for r in caplog.records]}"
    )
    sa = result.segment_assets[0]
    assert sa.assets, "Fallback should still produce assets"
    assert sa.fallback_used is True, "fallback_used flag should be set on SegmentAssets"


def test_character_filter_fallback_on_low_score(caplog):
    """When character candidates have low content similarity, fall back."""
    import logging
    import uuid

    cid = uuid.uuid4()
    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0
    # Orthogonal embedding for filtered candidates → score = 0
    bad_emb = np.zeros(1152, dtype=np.float32)
    bad_emb[1] = 1.0
    good_emb = np.zeros(1152, dtype=np.float32)
    good_emb[0] = 1.0

    filtered_low_score = [_fake_asset_with_embedding(uuid.uuid4(), bad_emb, dur=3.0) for _ in range(5)]
    generic_good = [_fake_asset_with_embedding(uuid.uuid4(), good_emb, dur=3.0) for _ in range(5)]

    captured: list[dict] = []

    def _search(**kw):
        captured.append(kw)
        if kw.get("character_id") is not None:
            return list(filtered_low_score)
        return list(generic_good)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = _search
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

    seg = ScriptSegment(
        segment_text="t", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
        requires_character=True,
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=2.0, narration_excerpt="t", visual_queries=["q"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    with caplog.at_level(logging.WARNING):
        result = selector.select(
            segments=[seg], database=fake_db, embedding_service=fake_emb,
            style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
            shot_plan=plan,
            character_id=cid,
        )

    none_calls = [c for c in captured if c.get("character_id") is None]
    assert none_calls, "Low-score case should trigger fallback to unfiltered query"
    assert any("falling back to generic" in r.message.lower() for r in caplog.records)
    assert result.segment_assets[0].fallback_used is True


def test_character_filter_no_fallback_when_sufficient(caplog):
    """When character filter returns enough good candidates, no fallback + no warning."""
    import logging
    import uuid

    cid = uuid.uuid4()
    query_emb = np.zeros(1152, dtype=np.float32)
    query_emb[0] = 1.0
    asset_emb = np.zeros(1152, dtype=np.float32)
    asset_emb[0] = 1.0
    enough_good = [_fake_asset_with_embedding(uuid.uuid4(), asset_emb, dur=3.0) for _ in range(5)]

    captured: list[dict] = []

    def _search(**kw):
        captured.append(kw)
        return list(enough_good)

    fake_db = MagicMock()
    fake_db.search_by_content.side_effect = _search
    fake_db.get_keyframes_for_assets.return_value = {}

    fake_emb = MagicMock()
    fake_emb.embed_text.return_value = query_emb
    fake_emb.embed_texts.side_effect = lambda qs: [query_emb] * len(qs)

    seg = ScriptSegment(
        segment_text="t", segment_type="hook", target_duration=2.0,
        visual_search_queries=["q"], visual_style_hint="",
        requires_character=True,
    )
    plan = ShotPlan(shots_by_segment={seg.segment_id: [
        Shot(index=0, start_sec=0.0, end_sec=2.0, narration_excerpt="t", visual_queries=["q"]),
    ]})

    selector = AssetSelector(top_k_per_query=24)
    with caplog.at_level(logging.WARNING):
        result = selector.select(
            segments=[seg], database=fake_db, embedding_service=fake_emb,
            style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
            shot_plan=plan,
            character_id=cid,
        )

    none_calls = [c for c in captured if c.get("character_id") is None]
    assert not none_calls, f"Should not have fallen back; calls={captured}"
    assert not any("falling back to generic" in r.message.lower() for r in caplog.records)
    assert result.segment_assets[0].fallback_used is False


def test_prepare_shot_data_uses_fetch_candidates_with_caption_search_available(
    monkeypatch,
):
    """ALIGNED tier calls _fetch_candidates, which goes through the hybrid path."""
    from unittest.mock import MagicMock
    from src.pipeline.asset_selector import AssetSelector
    from src.config import settings

    monkeypatch.setattr(settings, "enable_caption_retrieval", True)

    db = MagicMock()
    db.search_by_content.return_value = []
    db.search_by_caption_text.return_value = []
    db.get_keyframes_for_assets.return_value = {}

    selector = AssetSelector()
    import numpy as np
    q = np.ones(1152, dtype=np.float32)
    selector._fetch_candidates(
        query_embeddings=[q], database=db, limit=5,
    )
    assert db.search_by_caption_text.call_count >= 1
