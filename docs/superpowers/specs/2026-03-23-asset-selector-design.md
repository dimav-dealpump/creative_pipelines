# AssetSelector Design Spec

**Date:** 2026-03-23
**Module:** `src/pipeline/asset_selector.py`

## Overview

AssetSelector takes a list of `ScriptSegment`s (from `ProcessedBrief`) and a `StyleConfig`, then searches
`AssetDatabase` to find the best-matching video clips for each segment. It uses `EmbeddingService` to encode
text queries into SigLIP vectors, scores candidates on content relevance, style fit, duration fit, and variety,
then fills each segment's target duration with ordered clips.

## Dependencies

- `src/pipeline/brief_processor.py` — `ScriptSegment`, `StyleConfig`
- `src/assets/database.py` — `AssetDatabase`, `AssetRecord`
- `src/assets/embeddings.py` — `EmbeddingService`

No new pip dependencies required.

## Assumptions

- **L2-normalized embeddings:** All embeddings stored in the database are L2-normalized
  (as produced by `EmbeddingService`). `np.dot(a, b)` is used as cosine similarity throughout.
  If non-normalized embeddings are ever stored, all scoring breaks silently.

## Dataclasses

### SegmentAssets

```python
@dataclass
class SegmentAssets:
    segment: ScriptSegment
    assets: list[AssetRecord]       # ordered, covering segment duration
    total_duration: float
    needs_trimming: bool            # True if total_duration > segment.target_duration
    avg_content_score: float
    avg_style_score: float
```

### SelectionResult

```python
@dataclass
class SelectionResult:
    segment_assets: list[SegmentAssets]
    style_anchor_asset_id: UUID | None   # None for "average" and "reference_clip" modes
    style_coherence_score: float         # mean pairwise style similarity across all selected assets
    anchor_mode: str                     # "first_clip", "reference_clip", or "average"
    reference_path: Path | None = None   # set for reference_clip mode (used by preview)
```

- `style_anchor_asset_id` is set only in `first_clip` mode (the hook's top asset). In `reference_clip`
  mode the anchor is external; in `average` mode it's a computed mean — both yield `None`.

## AssetSelector Class

```python
class AssetSelector:
    def __init__(
        self,
        candidates_per_query: int = 10,
        content_style_budget: float = 0.8,
        duration_weight: float = 0.1,
        variety_weight: float = 0.1,
    ):
```

All four constructor parameters are tunable hyperparameters. No config.py changes — these are
algorithm-level params, not environment config.

### Scoring Formula

Content and style share a combined budget (`content_style_budget`, default 0.8).
`style_config.consistency` controls how that budget is split:

```
content_weight = (1 - style_consistency) * content_style_budget
style_weight   = style_consistency * content_style_budget
duration_weight = 0.1
variety_weight  = 0.1
                                                  total = 1.0
```

Example with defaults (`style_consistency=0.4`): content=0.48, style=0.32, duration=0.1, variety=0.1.

### Candidate Scoring

```python
def _score_candidate(
    self,
    asset: AssetRecord,
    query_embeddings: list[np.ndarray],
    style_anchor: np.ndarray | None,
    style_consistency: float,
    segment_target_duration: float,
    selected_asset_ids: set[UUID],
) -> float:
```

Per candidate:
- **content_score**: `max(np.dot(q, asset.content_embedding) for q in query_embeddings)` — best match across queries
- **style_score**: `np.dot(style_anchor, asset.style_embedding)` if anchor exists, else 0.0
- **duration_fit**: `max(0.0, 1.0 - abs(asset.duration_seconds - segment_target_duration) / segment_target_duration)`
- **variety_score**: `-0.3` if `asset.id` is in `selected_asset_ids` (already used in a prior segment), else `0.0`.
  This is multiplied by `variety_weight` in the weighted sum (net effect: `-0.03` with default weight 0.1).
  This is a soft penalty — reused assets rank lower but aren't excluded.
- **composite**: `content_weight * content_score + style_weight * style_score + duration_weight * duration_fit + variety_weight * variety_score`

### Method: select()

```python
def select(
    self,
    segments: list[ScriptSegment],
    style_config: StyleConfig,
    database: AssetDatabase,
    embedding_service: EmbeddingService,
    candidates_per_query: int | None = None,
) -> SelectionResult:
```

`candidates_per_query` param overrides the instance default if provided.

#### Anchor Resolution

**`first_clip` mode:**
1. Find the hook segment (first `segment_type == "hook"`, or first segment if no hook)
2. Select assets for it using content-only scoring (style_anchor=None)
3. Top-ranked asset's `style_embedding` becomes the style anchor
4. `style_anchor_asset_id` = that asset's `id`
5. Select remaining segments with that style anchor

**`reference_clip` mode:**
1. Call `embedding_service.compute_style_vector(style_config.reference_path)`
2. `style_anchor_asset_id` = None (external reference)
3. Select all segments using that style anchor

**`average` mode:**
1. Select all segments content-only with a larger candidate pool (`candidates_per_query * 5`)
2. Collect `style_embedding` from all top-picked assets
3. Compute mean: `np.mean(style_vectors, axis=0)`, L2-normalize
4. Re-rank existing candidates with full composite score using mean as anchor
5. `style_anchor_asset_id` = None (computed mean)

#### Per-Segment Selection

1. Embed each query in `segment.visual_search_queries` via `embedding_service.embed_text()`
2. Call `database.search_by_content(content_emb, limit=candidates_per_query * 3)` per query
   (`* 3` multiplier accounts for deduplication across multiple queries per segment)
3. Deduplicate candidates by `asset.id`
4. Score each candidate with `_score_candidate()`
5. Fill duration: pick top candidate, subtract duration, pick next-best, repeat until
   `total_duration >= segment.target_duration` or candidates exhausted
6. `needs_trimming = True` if `total_duration > segment.target_duration`

Assets missing `content_embedding` or `style_embedding` are skipped with `logger.warning`.

#### Style Coherence Score

1. Collect `style_embedding` from all selected assets across all segments
2. Compute all pairwise `np.dot(a, b)` cosine similarities
3. Return the mean. If only 1 asset, return 1.0.

### Method: preview()

```python
def preview(self, result: SelectionResult) -> str:
```

Returns a human-readable summary:

```
=== Asset Selection Preview ===

Segment 1 [hook] — target: 3.0s, filled: 3.2s (needs trimming)
  1. beach_sunset_001.mp4 (3.2s) content=0.82 style=0.75

Segment 2 [body] — target: 22.0s, filled: 21.8s
  1. product_demo_005.mp4 (4.1s) content=0.79 style=0.71
  2. hands_typing_012.mp4 (3.0s) content=0.76 style=0.68
  ...

Style anchor: beach_sunset_001.mp4 (first_clip mode)
Style coherence: 0.74 — good
Total assets: 9 (1 reused across segments)
```

Coherence labels: >= 0.8 "excellent", >= 0.7 "good", >= 0.5 "mixed", < 0.5 "inconsistent".

For `reference_clip` mode, anchor line shows: `Style anchor: /path/to/reference.mp4 (reference_clip mode)`.
For `average` mode: `Style anchor: computed mean of N assets (average mode)`.

## Error Handling

- Empty `segments` list → `ValueError`
- `reference_clip` mode with `reference_path is None` → `ValueError`
- `reference_path` doesn't exist → check `Path.exists()` explicitly, raise `FileNotFoundError` before calling `compute_style_vector`
- No candidates found for a segment → `ValueError("No assets found for segment N")`
- Asset missing embeddings → skip with `logger.warning`
- All candidates skipped for a segment → `ValueError`

No retries or fallbacks — fail clearly.

## What This Does NOT Do

- **No video rendering** — `needs_trimming` is a signal for downstream rendering, not handled here
- **No asset ingestion** — assumes assets are already in the database with embeddings
- **No LLM calls** — pure vector math and DB queries
- **No caching** — embedding calls are cheap; DB queries use pgvector indexes

## Downstream Integration (future, not in scope)

```
ProcessedBrief.segments + ProcessedBrief.style_config
                    ↓
            AssetSelector.select()
                    ↓
            SelectionResult
                    ↓
            Orchestrator (future) maps SegmentAssets → RenderBrief → Stage1Pipeline
```

## Testing

All tests in `tests/test_asset_selector.py`. Mock `AssetDatabase` and `EmbeddingService`.

**SegmentAssets / SelectionResult:**
1. SegmentAssets fields populated correctly
2. SelectionResult coherence score computed

**Scoring:**
3. Content-only scoring (no style anchor) ranks by content similarity
4. Higher style_consistency shifts rankings toward style-close candidates
5. Duration fit prefers clips closer to segment target duration
6. Variety penalty prevents same asset in multiple segments
7. Scoring with style_consistency=0 gives zero style weight
8. Scoring with style_consistency=1 gives zero content weight

**Anchor modes:**
9. first_clip mode uses hook's top asset as style anchor
10. reference_clip mode computes style from reference path
11. reference_clip with None path raises ValueError
12. average mode computes mean style, re-ranks candidates

**Duration filling:**
13. Single asset covers segment → no additional picks, needs_trimming if longer
14. Multiple short assets fill segment duration
15. No candidates raises ValueError

**select() integration (mocked):**
16. Happy path: 3 segments (hook/body/cta), returns correct structure
17. Empty segments raises ValueError
18. Assets missing embeddings skipped with warning

**preview():**
19. Output includes all segments, scores, coherence label
20. Reuse warning shown when asset appears in multiple segments

**Style coherence:**
21. Single asset returns 1.0
22. Identical style embeddings return 1.0
23. Mixed embeddings return expected mean similarity
