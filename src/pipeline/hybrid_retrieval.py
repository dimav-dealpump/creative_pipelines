"""Reciprocal Rank Fusion of two ranked candidate lists.

Used by AssetSelector._fetch_candidates to merge SigLIP visual search
results with caption-text search results before downstream scoring.
"""
from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def reciprocal_rank_fusion(
    visual_results: list[T],
    caption_results: list[T],
    k: int = 60,
) -> list[T]:
    """Fuse two ranked lists via Reciprocal Rank Fusion.

    For each asset appearing in either list at 1-indexed rank ``r``, its
    contribution from that list is ``1 / (k + r)``. An asset's total RRF
    score is the sum of its contributions across both lists. Assets in
    only one list still receive that list's contribution; assets in both
    are naturally boosted.

    The returned list is sorted by total RRF score, descending. Ties fall
    back to first-seen order (visual_results first, then caption_results).

    Identity is established via ``.id`` (UUID-like). Both inputs must
    carry this attribute; AssetRecord and the test fake both satisfy it.

    ``k=60`` is the IR-literature default (Cormack et al., 2009).
    """
    # Use a list of (seen_order, id_key) tuples as the tiebreaker so stable
    # sort preserves first-seen order across identical scores.
    scores: dict = {}
    order: dict = {}
    first_seen: dict = {}
    seq = 0
    for rank, asset in enumerate(visual_results, start=1):
        key = asset.id
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
        if key not in first_seen:
            first_seen[key] = asset
            order[key] = seq
            seq += 1
    for rank, asset in enumerate(caption_results, start=1):
        key = asset.id
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
        if key not in first_seen:
            first_seen[key] = asset
            order[key] = seq
            seq += 1

    # Sort by (-score, first_seen_order) so stable desc by score, stable asc by order.
    sorted_keys = sorted(scores.keys(), key=lambda kk: (-scores[kk], order[kk]))
    return [first_seen[kk] for kk in sorted_keys]
