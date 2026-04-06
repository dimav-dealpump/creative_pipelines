# ADR-009: Multi-Vector Keyframe Embeddings

**Status:** Accepted  
**Date:** 2026-04-06

## Context

Each video asset was represented by a single "medoid" content embedding — the keyframe closest to the mean of 3 sampled frames. This discarded 2/3 of visual content, causing asset selection to return mediocre matches. Style embeddings averaged 5 frames into one vector, losing intra-clip variation. The ingest pipeline extracted frames 3 separate times (11 ffmpeg calls per scene).

## Decision

1. Store per-keyframe embeddings (both content and style) in a new `asset_keyframes` table with 5 frames per asset.
2. Replace medoid with L2-normalized mean as the aggregate embedding on `assets` (used for fast pgvector pre-filtering).
3. Re-rank search results using max-keyframe similarity for precision.
4. Extract frames once during ingest and reuse across content embedding, style embedding, and auto-tagging.
5. Update LLM prompts to generate static frame descriptions instead of temporal narratives.

## Consequences

- Search relevance improves: a clip matching on any single frame now ranks correctly.
- Storage increases ~5x for embeddings (5 keyframe rows per asset row).
- Ingest speed improves: 5 ffmpeg calls per scene instead of 11.
- Backward compatible: assets without keyframes fall back to aggregate scoring.
- Requires backfill of existing assets via `backfill-keyframes` CLI command.
