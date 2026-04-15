"""Layer 1 — retrieval recall metrics against a hand-labeled set."""
from __future__ import annotations

import inspect
from collections.abc import Callable

from eval.alignment.types import LabeledLine, RetrievalMetrics

RetrievalFn = Callable[[str], list[str]]


def _first_hit_rank(ranked: list[str], acceptable: set[str]) -> int:
    """Return 1-indexed rank of the first acceptable asset, or 0 if none found."""
    for rank, asset_id in enumerate(ranked, start=1):
        if asset_id in acceptable:
            return rank
    return 0


def _fn_accepts_line_index(fn: RetrievalFn) -> bool:
    """Return True if fn accepts a 'line_index' keyword argument."""
    try:
        sig = inspect.signature(fn)
        return "line_index" in sig.parameters
    except (ValueError, TypeError):
        return False


def compute_retrieval_metrics(
    labeled: list[LabeledLine],
    retrieval_fn: RetrievalFn,
    k_list: tuple[int, ...] = (1, 5, 12),
) -> RetrievalMetrics:
    """Compute recall@K for each K in k_list over the labeled set.

    Recall@K = fraction of labeled lines where at least one acceptable asset
    appears in the top-K results of retrieval_fn(line.narration).

    If retrieval_fn accepts an optional ``line_index`` kwarg (detected via
    inspect.signature), it is called as ``retrieval_fn(narration, line_index=k)``
    so shot-plan-aware retrieval functions can look up per-line shots.
    """
    if not labeled:
        # Layer 1 is an informational smoke test; an empty labeled set
        # means "this brief isn't labeled" and should not fail the run.
        return RetrievalMetrics(
            recall_at_1=0.0,
            recall_at_5=0.0,
            recall_at_12=0.0,
            per_line_hits={},
            n_lines=0,
        )

    accepts_line_index = _fn_accepts_line_index(retrieval_fn)

    per_line_hits: dict[int, int] = {}
    hits_at: dict[int, int] = dict.fromkeys(k_list, 0)

    for line in labeled:
        if accepts_line_index:
            ranked = retrieval_fn(line.narration, line_index=line.line_index)
        else:
            ranked = retrieval_fn(line.narration)
        acceptable = set(line.acceptable_asset_ids)
        rank = _first_hit_rank(ranked, acceptable)
        per_line_hits[line.line_index] = rank
        for k in k_list:
            if 1 <= rank <= k:
                hits_at[k] += 1

    n = len(labeled)
    return RetrievalMetrics(
        recall_at_1=hits_at.get(1, 0) / n,
        recall_at_5=hits_at.get(5, 0) / n,
        recall_at_12=hits_at.get(12, 0) / n,
        per_line_hits=per_line_hits,
        n_lines=n,
    )


def make_shot_plan_retrieval_fn(
    database,
    embedding_service,
    shots_for_line: dict[int, list],  # line_index -> list[Shot]
    limit: int = 24,
    tags: list[str] | None = None,
) -> RetrievalFn:
    """Build a RetrievalFn that uses per-shot visual queries for retrieval.

    For each labeled line, looks up the shots whose segment contains that line
    and embeds each shot's visual_queries. Results from all queries are merged
    round-robin so the most relevant clip from any shot query surfaces first.

    Falls back to plain text embedding when no shots are found for the line.
    """
    filters = {"tags": tags} if tags else None

    # Per-run embed cache: keyed on query string, scoped to this closure so it
    # resets when a new retrieval fn is created (i.e., once per harness run).
    # embed_text is deterministic at inference, so caching by string is safe.
    # The cached ndarray is treated as read-only by all consumers.
    _embed_cache: dict[str, object] = {}

    def _embed_cached(text: str) -> object:
        if text not in _embed_cache:
            _embed_cache[text] = embedding_service.embed_text(text)
        return _embed_cache[text]

    def _call(query: str, line_index: int = -1) -> list[str]:
        shots = shots_for_line.get(line_index, [])
        if not shots:
            qe = _embed_cached(query)
            rs = database.search_two_stage(qe, limit=limit, filters=filters)
            return [str(r.id) for r in rs]

        per_q: list[list[str]] = []
        for shot in shots:
            for q in shot.visual_queries:
                qe = _embed_cached(q)
                rs = database.search_two_stage(qe, limit=limit, filters=filters)
                per_q.append([str(r.id) for r in rs])

        # Round-robin merge: take position i from each query list in turn.
        merged: list[str] = []
        seen: set[str] = set()
        for i in range(limit):
            for lst in per_q:
                if i < len(lst) and lst[i] not in seen:
                    merged.append(lst[i])
                    seen.add(lst[i])
        return merged

    return _call


def make_live_retrieval_fn(
    database,
    embedding_service,
    limit: int = 24,
    tags: list[str] | None = None,
) -> RetrievalFn:
    """Build a RetrievalFn that hits the real database via SigLIP text search.

    If `tags` is given, restricts retrieval to the tagged pool — matching
    how the production AssetSelector scopes searches for a tagged brief.
    """
    def _call(query: str) -> list[str]:
        content_emb = embedding_service.embed_text(query)
        filters = {"tags": tags} if tags else None
        results = database.search_two_stage(
            content_emb, limit=limit, filters=filters,
        )
        return [str(r.id) for r in results]
    return _call
