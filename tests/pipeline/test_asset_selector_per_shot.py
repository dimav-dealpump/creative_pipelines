# tests/pipeline/test_asset_selector_per_shot.py
from unittest.mock import MagicMock
import numpy as np
from src.pipeline.asset_selector import AssetSelector
from src.pipeline.brief_processor import ScriptSegment, StyleConfig
from src.pipeline.shot_planner import Shot, ShotPlan
from src.assets.database import AssetRecord


def _fake_asset(uid, dur=5.0):
    return AssetRecord(
        id=uid, file_path=f"/tmp/{uid}.mp4", filename=f"{uid}.mp4", duration_seconds=dur,
        content_embedding=np.random.RandomState(hash(uid) & 0xffff).randn(1152).astype(np.float32),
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
    plan = ShotPlan(shots_by_segment={0: [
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
