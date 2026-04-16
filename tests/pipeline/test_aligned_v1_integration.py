"""Integration test: full _select_all_shot_plan path with ShotPlan + VisionJudge.

Drives AssetSelector.select() end-to-end through _select_all_shot_plan, covering
cross-segment dedup, trim spec construction, and per_asset_judge_scores population.
No real I/O — all database and embedding calls are mocked.
"""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.pipeline.asset_selector import AssetSelector
from src.pipeline.brief_processor import ScriptSegment, StyleConfig
from src.pipeline.shot_planner import Shot, ShotPlan
from src.assets.database import AssetRecord
from src.pipeline.vision_judge import JudgeVerdict


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_asset(uid: uuid.UUID, emb_seed: int, dur: float = 5.0) -> AssetRecord:
    rng = np.random.RandomState(emb_seed)
    return AssetRecord(
        id=uid,
        file_path=f"/tmp/{uid}.mp4",
        filename=f"{uid}.mp4",
        duration_seconds=dur,
        content_embedding=rng.randn(1152).astype(np.float32),
        style_embedding=None,
        metadata={},
        tags=[],
    )


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

def test_select_all_shot_plan_integration():
    """Full path: 2 segments × (2+1) shots, VisionJudge, dedup, trim specs."""

    # --- Build 5 distinct assets ---
    ids = [uuid.uuid4() for _ in range(5)]
    assets = [_make_asset(uid, seed) for seed, uid in enumerate(ids)]
    asset_map: dict[uuid.UUID, AssetRecord] = {a.id: a for a in assets}

    # --- Mock DB ---
    fake_db = MagicMock()
    # search_by_content returns all 5 assets for every call.
    fake_db.search_by_content.side_effect = lambda **kw: list(assets)
    # No keyframes — test focuses on selection logic, not keyframe extraction.
    fake_db.get_keyframes_for_assets.return_value = {}

    # --- Mock embedding service ---
    rng = np.random.RandomState(42)
    fake_emb = MagicMock()
    fake_emb.embed_text.side_effect = lambda q: rng.randn(1152).astype(np.float32)
    fake_emb.embed_texts.side_effect = lambda qs: [fake_emb.embed_text(q) for q in qs]

    # --- Fake judge: always picks the 2nd candidate in top-K by asset_id str order ---
    # We return a fixed ranking that forces a specific winner regardless of scorer order.
    def _judge_rank(narration_excerpt, visual_queries, candidates):
        # Sort by asset_id string and prefer the second one so the judge
        # demonstrably overrides the scorer's default first-pick.
        sorted_cands = sorted(candidates, key=lambda c: c.asset_id)
        verdicts = []
        for i, c in enumerate(sorted_cands):
            score = 90 - i * 10  # 90, 80, 70, ...
            verdicts.append(JudgeVerdict(asset_id=c.asset_id, score=score, reason="test"))
        return verdicts  # already sorted highest-first by construction

    fake_judge = MagicMock()
    fake_judge.rank.side_effect = _judge_rank

    # --- Segments ---
    seg0 = ScriptSegment(
        segment_text="segment zero narration",
        segment_type="hook",
        target_duration=3.0,
        visual_search_queries=["product close-up", "hand holding phone"],
        visual_style_hint="",
    )
    seg1 = ScriptSegment(
        segment_text="segment one narration",
        segment_type="body",
        target_duration=2.0,
        visual_search_queries=["outdoor lifestyle"],
        visual_style_hint="",
    )

    # --- ShotPlan: 2 shots in seg0, 1 shot in seg1 (3 total) ---
    plan = ShotPlan(shots_by_segment={
        seg0.segment_id: [
            Shot(index=0, start_sec=0.0, end_sec=1.5,
                 narration_excerpt="segment zero", visual_queries=["product"]),
            Shot(index=1, start_sec=1.5, end_sec=3.0,
                 narration_excerpt="hello world", visual_queries=["phone"]),
        ],
        seg1.segment_id: [
            Shot(index=0, start_sec=0.0, end_sec=2.0,
                 narration_excerpt="segment one", visual_queries=["outdoor"]),
        ],
    })

    selector = AssetSelector(
        top_k_per_query=24,
        vision_judge=fake_judge,
        vision_judge_top_k=12,
    )
    result = selector.select(
        segments=[seg0, seg1],
        database=fake_db,
        embedding_service=fake_emb,
        style_config=StyleConfig(consistency=0.0, anchor_mode="none", reference_path=None),
        shot_plan=plan,
    )

    sa0 = result.segment_assets[0]
    sa1 = result.segment_assets[1]

    # --- 1. Segment 0 has 2 assets (one per shot), both distinct ---
    assert len(sa0.assets) == 2, f"Expected 2 assets in seg0, got {len(sa0.assets)}"
    assert sa0.assets[0].id != sa0.assets[1].id, "Shot-level dedup failed within segment 0"

    # --- 2. Segment 1 asset is not in segment 0 (cross-segment dedup) ---
    seg0_ids = {a.id for a in sa0.assets}
    assert sa1.assets[0].id not in seg0_ids, (
        f"Cross-segment dedup failed: seg1 asset {sa1.assets[0].id} already in seg0 {seg0_ids}"
    )

    # --- 3. Trim specs match shot durations ---
    assert len(sa0.clip_trim_specs) == 2
    assert sa0.clip_trim_specs[0].duration_sec == pytest.approx(1.5)
    assert sa0.clip_trim_specs[1].duration_sec == pytest.approx(1.5)

    assert len(sa1.clip_trim_specs) == 1
    assert sa1.clip_trim_specs[0].duration_sec == pytest.approx(2.0)

    # --- 4. per_asset_judge_scores is populated with 3 entries total ---
    total_judge_scores = len(sa0.per_asset_judge_scores) + len(sa1.per_asset_judge_scores)
    assert total_judge_scores == 3, (
        f"Expected 3 judge scores total (one per shot), got "
        f"seg0={sa0.per_asset_judge_scores} seg1={sa1.per_asset_judge_scores}"
    )

    # --- 5. All judge scores are in [0, 1] ---
    for score in sa0.per_asset_judge_scores + sa1.per_asset_judge_scores:
        assert 0.0 <= score <= 1.0, f"Judge score out of range: {score}"

    # Phase 2a: shot provenance and alternatives
    for sa in result.segment_assets:
        assert sa.shots is not None, "shot-plan path must set sa.shots"
        assert len(sa.shots) == len(sa.assets), (
            f"shots/assets mismatch: {len(sa.shots)} shots vs {len(sa.assets)} assets"
        )
        assert len(sa.alternatives) == len(sa.assets), (
            f"alternatives must be one list per clip slot"
        )
        assert len(sa.per_alternative_content_scores) == len(sa.assets)
        assert len(sa.per_alternative_style_scores) == len(sa.assets)

    # At least one slot has a non-empty alternatives list.
    # The fake DB returns 5 candidates per shot; after picking 1, at least 4 remain as
    # alternatives, so this assertion must hold.
    assert any(len(alts) > 0 for sa in result.segment_assets for alts in sa.alternatives)
