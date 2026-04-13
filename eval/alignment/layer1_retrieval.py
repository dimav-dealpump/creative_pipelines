"""Layer 1 — retrieval recall metrics against a hand-labeled set."""
from __future__ import annotations

from collections.abc import Callable

from eval.alignment.types import LabeledLine, RetrievalMetrics

RetrievalFn = Callable[[str], list[str]]


def _first_hit_rank(ranked: list[str], acceptable: set[str]) -> int:
    """Return 1-indexed rank of the first acceptable asset, or 0 if none found."""
    for rank, asset_id in enumerate(ranked, start=1):
        if asset_id in acceptable:
            return rank
    return 0


def compute_retrieval_metrics(
    labeled: list[LabeledLine],
    retrieval_fn: RetrievalFn,
    k_list: tuple[int, ...] = (1, 5, 12),
) -> RetrievalMetrics:
    """Compute recall@K for each K in k_list over the labeled set.

    Recall@K = fraction of labeled lines where at least one acceptable asset
    appears in the top-K results of retrieval_fn(line.narration).
    """
    if not labeled:
        raise ValueError("labeled set is empty")

    per_line_hits: dict[int, int] = {}
    hits_at: dict[int, int] = dict.fromkeys(k_list, 0)

    for line in labeled:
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
