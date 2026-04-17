"""Unit tests for reciprocal rank fusion helper."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _FakeAsset:
    id: uuid.UUID
    file_path: str = ""
    filename: str = ""
    tags: list[str] = field(default_factory=list)


def _make(n: int) -> list[_FakeAsset]:
    return [_FakeAsset(id=uuid.uuid4()) for _ in range(n)]


def test_rrf_empty_both_returns_empty():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    assert reciprocal_rank_fusion([], [], k=60) == []


def test_rrf_empty_caption_list_reduces_to_visual_ranking():
    # Invariant #3: caption NULL across library → behavior is visual-only.
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    visual = _make(3)
    fused = reciprocal_rank_fusion(visual, [], k=60)
    assert fused == visual


def test_rrf_empty_visual_list_returns_caption_ranking():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    caption = _make(3)
    fused = reciprocal_rank_fusion([], caption, k=60)
    assert fused == caption


def test_rrf_union_includes_assets_from_both_lists():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    a, b, c, d = _make(4)
    fused = reciprocal_rank_fusion([a, b], [c, d], k=60)
    fused_ids = {x.id for x in fused}
    assert fused_ids == {a.id, b.id, c.id, d.id}
    assert len(fused) == 4


def test_rrf_overlap_boosts_shared_asset_above_either_alone():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    shared, only_visual, only_caption = _make(3)
    # shared is rank 2 in each list; only_visual rank 1 visual; only_caption rank 1 caption.
    # shared's score = 1/62 + 1/62 ≈ 0.03226
    # only_visual's score = 1/61 ≈ 0.01639
    # only_caption's score = 1/61 ≈ 0.01639
    # → shared wins.
    visual = [only_visual, shared]
    caption = [only_caption, shared]
    fused = reciprocal_rank_fusion(visual, caption, k=60)
    assert fused[0].id == shared.id


def test_rrf_preserves_single_list_order_on_identical_scores():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    a, b, c = _make(3)
    # All three only in visual → ranks 1/61, 1/62, 1/63 → stable desc order.
    fused = reciprocal_rank_fusion([a, b, c], [], k=60)
    assert [x.id for x in fused] == [a.id, b.id, c.id]


def test_rrf_k_larger_compresses_rank_differences():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    a, b = _make(2)
    # With k=0 the score differences are large; with k=1_000_000 they collapse.
    fused_small = reciprocal_rank_fusion([a, b], [], k=0)
    fused_large = reciprocal_rank_fusion([a, b], [], k=1_000_000)
    # Order preserved either way, but we're just asserting both compute.
    assert [x.id for x in fused_small] == [a.id, b.id]
    assert [x.id for x in fused_large] == [a.id, b.id]


def test_rrf_returns_new_list_not_input():
    from src.pipeline.hybrid_retrieval import reciprocal_rank_fusion
    visual = _make(2)
    fused = reciprocal_rank_fusion(visual, [], k=60)
    assert fused is not visual
