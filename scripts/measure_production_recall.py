"""One-off: measure Layer 1 recall using production visual_search_queries.

Compares two retrieval strategies against the hand-labeled 12-line set:
  (A) raw-narration: embed the narration line directly (current baseline)
  (B) production-queries: run brief_processor, map each labeled line to its
      segment, embed each of the segment's visual_search_queries, union top-K.

Also reports (C) per-query top-K (no union) for diagnostic.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import yaml

_DEFAULT_REPO_ROOT = "/Users/Dmytro/PycharmProjects/creative_pipeline"
WORKTREE = Path(__file__).resolve().parent.parent
BRIEF = WORKTREE / "eval/alignment/amazon_ugc_brief.yaml"
LABELED = WORKTREE / "eval/alignment/labeled_set.yaml"

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
log = logging.getLogger("measure")


def _load_labeled() -> list[dict]:
    data = yaml.safe_load(LABELED.read_text())
    return data["labeled_lines"]


def _load_brief_dict() -> dict:
    return yaml.safe_load(BRIEF.read_text())


def _match_segment(line_text: str, segments) -> int:
    """Return index of segment whose segment_text best contains the line."""
    lt = line_text.lower().strip()
    best = -1
    best_score = 0
    for i, seg in enumerate(segments):
        st = seg.segment_text.lower()
        # crude: longest common token run
        toks = [t for t in lt.split() if len(t) > 3]
        score = sum(1 for t in toks if t in st)
        if score > best_score:
            best_score = score
            best = i
    return best


def main() -> None:
    os.chdir(_DEFAULT_REPO_ROOT)

    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.config import settings
    from src.pipeline.brief_processor import BriefProcessor, CreativeBrief

    labeled = _load_labeled()
    brief_dict = _load_brief_dict()
    brief = CreativeBrief(**brief_dict)

    print("Processing brief via LLM to get visual_search_queries...")
    processor = BriefProcessor()
    processed = processor.process(brief)

    print(f"Got {len(processed.segments)} segments:")
    for i, seg in enumerate(processed.segments):
        print(f"  [{i}] {seg.segment_text[:70]!r}")
        print(f"       queries: {seg.visual_search_queries}")

    # Map labeled lines to segments
    line_to_seg: dict[int, int] = {}
    for item in labeled:
        idx = _match_segment(item["narration"], processed.segments)
        line_to_seg[item["line_index"]] = idx
    print("\nLine→segment map:")
    for li, si in line_to_seg.items():
        print(f"  line {li:2d} → seg {si}")

    db = AssetDatabase(settings.database_url)
    emb = EmbeddingService()
    tags = brief_dict.get("tags") or ["test_amazon_ugc"]
    K_LIST = (1, 5, 12, 24)

    def search(q_emb, k: int) -> list[str]:
        results = db.search_two_stage(q_emb, limit=k, filters={"tags": tags})
        return [str(r.id) for r in results]

    def recall_at(results_per_line: dict[int, list[str]], k: int) -> float:
        hits = 0
        for item in labeled:
            acc = set(item["acceptable_asset_ids"])
            ranked = results_per_line[item["line_index"]][:k]
            if any(a in acc for a in ranked):
                hits += 1
        return hits / len(labeled)

    # (A) raw-narration
    print("\n[A] raw-narration retrieval")
    A_results: dict[int, list[str]] = {}
    for item in labeled:
        qe = emb.embed_text(item["narration"])
        A_results[item["line_index"]] = search(qe, 24)

    # (B) production-queries: union top-K across segment's queries
    print("[B] production-queries union retrieval")
    B_results: dict[int, list[str]] = {}
    for item in labeled:
        li = item["line_index"]
        si = line_to_seg[li]
        queries = processed.segments[si].visual_search_queries
        # Union preserving order: fetch per-query top-K, interleave then dedupe
        per_q: list[list[str]] = []
        for q in queries:
            qe = emb.embed_text(q)
            per_q.append(search(qe, 24))
        # Round-robin merge
        merged: list[str] = []
        seen: set[str] = set()
        for i in range(24):
            for lst in per_q:
                if i < len(lst) and lst[i] not in seen:
                    merged.append(lst[i])
                    seen.add(lst[i])
        B_results[li] = merged

    # Report
    print("\n=== Recall@K comparison ===")
    print(f"{'K':>4} {'raw-narration':>16} {'prod-queries':>16}")
    for k in K_LIST:
        a = recall_at(A_results, k)
        b = recall_at(B_results, k)
        print(f"{k:>4} {a:>16.3f} {b:>16.3f}")

    # Per-line ranks
    print("\n=== Per-line first-hit ranks (prod-queries) ===")
    for item in labeled:
        li = item["line_index"]
        acc = set(item["acceptable_asset_ids"])
        ranked = B_results[li]
        rank = next((i + 1 for i, a in enumerate(ranked) if a in acc), 0)
        seg_i = line_to_seg[li]
        print(f"  line {li:2d} seg{seg_i} rank={rank or '—':>3}  {item['narration'][:55]}")


if __name__ == "__main__":
    main()
