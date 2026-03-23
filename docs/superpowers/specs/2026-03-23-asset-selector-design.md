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
    per_asset_content_scores: list[float]  # individual content score per asset
    per_asset_style_scores: list[float]    # individual style score per asset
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
algorithm-level params, not environment config. Constructor validates that
`content_style_budget + duration_weight + variety_weight == 1.0` (within 0.01 tolerance).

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

Returns 0.0 early if `asset.content_embedding` is None or `query_embeddings` is empty.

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
3. Find the first selected asset with a non-None `style_embedding` — that becomes the style anchor.
   If no asset has a style embedding, log a warning and proceed without style anchor (`style_anchor_asset_id = None`).
4. `style_anchor_asset_id` = that asset's `id` (or None if no style embedding found)
5. Select remaining segments with that style anchor

**`reference_clip` mode:**
1. Call `embedding_service.compute_style_vector(style_config.reference_path)`
2. `style_anchor_asset_id` = None (external reference)
3. Select all segments using that style anchor

**`average` mode:**
1. Fetch candidates with a larger pool (`candidates_per_query * 5` per query).
   Score with `style_consistency=0.0` so content gets full budget (pure content ranking).
2. Collect `style_embedding` from each segment's top-picked asset
3. Compute mean: `np.mean(style_vectors, axis=0)`, L2-normalize
4. Re-rank the cached candidates (no re-fetch from DB) with full composite score using mean as anchor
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
3. Return the mean, clamped to [0.0, 1.0]. If only 1 asset (or 0), return 1.0.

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
- Empty `visual_search_queries` on a segment → `ValueError`
- `reference_clip` mode with `reference_path is None` → `ValueError`
- `reference_path` doesn't exist → check `Path.exists()` explicitly, raise `FileNotFoundError` before calling `compute_style_vector`
- `content_style_budget + duration_weight + variety_weight != 1.0` → `ValueError`
- No candidates found for a segment → `ValueError("No assets found for segment N")`
- Asset missing `content_embedding` → skip with `logger.warning`
- `_score_candidate` with None `content_embedding` or empty queries → returns 0.0
- All candidates skipped for a segment → `ValueError`
- Hook asset missing `style_embedding` in first_clip mode → logs warning, proceeds without style anchor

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

All tests in `tests/test_asset_selector.py`. Mock `AssetDatabase` and `EmbeddingService`. 45 tests total.

**SegmentAssets / SelectionResult:**
1. SegmentAssets fields populated correctly
2. SelectionResult fields with first_clip anchor
3. SelectionResult with None anchor (reference_clip mode)
4. SelectionResult with None anchor (average mode)

**Constructor:**
5. Default hyperparameters
6. Custom hyperparameters
7. Invalid weight sum raises ValueError

**Scoring:**
8. Content-only scoring (no style anchor) ranks by content similarity
9. Higher style_consistency shifts rankings toward style-close candidates
10. Duration fit prefers clips closer to segment target duration
11. Variety penalty prevents same asset in multiple segments
12. Scoring with style_consistency=0 gives zero style weight
13. Scoring with style_consistency=1 gives zero content weight
14. None content_embedding returns 0.0
15. Empty query_embeddings returns 0.0

**Per-segment selection:**
16. Single asset covers segment → needs_trimming=True
17. Multiple short assets fill segment duration
18. No candidates raises ValueError
19. Assets missing content_embedding skipped with warning
20. Empty visual_search_queries raises ValueError

**Style coherence:**
21. Single asset returns 1.0
22. Identical style embeddings return 1.0
23. Mixed (orthogonal) embeddings return ~0.0
24. Empty list returns 1.0
25. Non-normalized embeddings clamped to [0, 1]

**Anchor modes:**
26. first_clip: hook's top asset becomes style anchor
27. first_clip: hook asset missing style_embedding logs warning, anchor_id=None
28. first_clip: no hook segment falls back to first segment
29. reference_clip: computes style from reference path
30. reference_clip: None path raises ValueError
31. reference_clip: missing file raises FileNotFoundError
32. average: re-ranks candidates, anchor_id=None

**select() integration (mocked):**
33. Happy path: 3 segments (hook/body/cta), correct structure
34. Empty segments raises ValueError
35. candidates_per_query override
36. Unknown anchor_mode raises ValueError

**preview():**
37. Output includes all segments, filenames, scores
38. Coherence labels (excellent/good/mixed/inconsistent)
39. Reuse warning when asset appears in multiple segments
40. Needs trimming shown
41. reference_clip mode shows path
42. average mode shows "computed mean"

**Data integrity:**
43. Per-asset scores stored in SegmentAssets
44. Underfilled duration (total < target, needs_trimming=False)

**Exports:**
45. AssetSelector, SegmentAssets, SelectionResult importable from src.pipeline
