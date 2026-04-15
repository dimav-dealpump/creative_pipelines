"""Tests that make_shot_plan_retrieval_fn memoizes embed_text calls.

Identical query strings within one harness run must not trigger more than one
SigLIP forward pass — the closure-local dict cache should deduplicate them.
"""
from __future__ import annotations

import numpy as np
import pytest

from eval.alignment.layer1_retrieval import make_shot_plan_retrieval_fn


# ---------------------------------------------------------------------------
# Minimal fakes
# ---------------------------------------------------------------------------

class _FakeEmbeddingService:
    """Counts embed_text calls; returns a deterministic unit vector per text."""

    def __init__(self):
        self.call_count = 0
        self.calls: list[str] = []

    def embed_text(self, text: str) -> np.ndarray:
        self.call_count += 1
        self.calls.append(text)
        # Deterministic: hash → float, normalize to unit vector.
        seed = abs(hash(text)) % (2 ** 31)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(16).astype(np.float32)
        return vec / np.linalg.norm(vec)


class _FakeSearchResult:
    def __init__(self, id_: str):
        self.id = id_


class _FakeDatabase:
    """Returns a fixed ranked list regardless of query embedding."""

    def search_two_stage(self, embedding, limit=24, filters=None):
        return [_FakeSearchResult(f"asset_{i}") for i in range(limit)]


class _FakeShot:
    def __init__(self, visual_queries: list[str]):
        self.visual_queries = visual_queries


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestShotPlanRetrievalFnCache:
    def test_repeated_fallback_query_embedded_once(self):
        """Fallback path (no shots): same narration string → one embed_text call."""
        svc = _FakeEmbeddingService()
        db = _FakeDatabase()
        fn = make_shot_plan_retrieval_fn(db, svc, shots_for_line={})

        # Call with the same query string three times (different line_index values
        # that all miss the shots_for_line dict, so fallback path is used).
        fn("product close-up", line_index=0)
        fn("product close-up", line_index=1)
        fn("product close-up", line_index=2)

        assert svc.call_count == 1, (
            f"Expected 1 embed_text call for identical query, got {svc.call_count}"
        )

    def test_distinct_queries_each_embedded_once(self):
        """Each unique query string is embedded exactly once."""
        svc = _FakeEmbeddingService()
        db = _FakeDatabase()
        fn = make_shot_plan_retrieval_fn(db, svc, shots_for_line={})

        fn("query_a", line_index=0)
        fn("query_b", line_index=1)
        fn("query_a", line_index=2)  # duplicate of query_a
        fn("query_b", line_index=3)  # duplicate of query_b
        fn("query_c", line_index=4)

        assert svc.call_count == 3, (
            f"Expected 3 embed_text calls (one per unique string), got {svc.call_count}"
        )
        assert set(svc.calls[:3]) == {"query_a", "query_b", "query_c"}

    def test_shot_visual_queries_deduplicated(self):
        """Shot path: repeated visual_queries across shots embed each string once."""
        svc = _FakeEmbeddingService()
        db = _FakeDatabase()

        shared_query = "smartphone unboxing"
        shots = [
            _FakeShot([shared_query, "hands holding phone"]),
            _FakeShot([shared_query]),  # same string again
        ]
        fn = make_shot_plan_retrieval_fn(
            db, svc, shots_for_line={0: shots, 1: shots}
        )

        fn("narration text", line_index=0)
        fn("narration text", line_index=1)

        unique_queries = {"smartphone unboxing", "hands holding phone"}
        assert svc.call_count == len(unique_queries), (
            f"Expected {len(unique_queries)} embed_text calls, got {svc.call_count}"
        )

    def test_cache_is_scoped_per_factory_call(self):
        """A fresh retrieval fn from a new factory call starts with an empty cache."""
        svc = _FakeEmbeddingService()
        db = _FakeDatabase()

        fn1 = make_shot_plan_retrieval_fn(db, svc, shots_for_line={})
        fn2 = make_shot_plan_retrieval_fn(db, svc, shots_for_line={})

        fn1("hello", line_index=0)
        fn2("hello", line_index=0)  # different closure → still calls embed_text

        # Each factory creates its own cache, so two calls across two fns → 2 embeds.
        assert svc.call_count == 2, (
            f"Expected 2 embed_text calls across two separate closures, "
            f"got {svc.call_count}"
        )

    def test_cached_result_is_consistent(self):
        """Cached embedding returns the same vector as a fresh embed_text call."""
        svc = _FakeEmbeddingService()
        db = _FakeDatabase()

        captured_embeddings: list[np.ndarray] = []

        class _CapturingDB:
            def search_two_stage(self, embedding, limit=24, filters=None):
                captured_embeddings.append(embedding.copy())
                return []

        fn = make_shot_plan_retrieval_fn(_CapturingDB(), svc, shots_for_line={})

        fn("test query", line_index=0)
        fn("test query", line_index=1)

        assert len(captured_embeddings) == 2
        np.testing.assert_array_equal(
            captured_embeddings[0],
            captured_embeddings[1],
            err_msg="Cached embedding should be identical to the first embed result",
        )
