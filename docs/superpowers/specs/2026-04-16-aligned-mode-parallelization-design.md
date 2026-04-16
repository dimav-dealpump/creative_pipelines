# Aligned Mode Parallelization — Design Spec

**Date:** 2026-04-16
**Status:** Accepted
**Problem:** Aligned mode adds ~36-60s of overhead for a 3-segment brief. The hot path — shot planning, embedding, DB search, keyframe extraction, vision judge — is entirely sequential. Each step waits for the previous to finish, even when they're independent across shots/segments.

## Current Bottlenecks

| Bottleneck | Current Latency | Cause |
|---|---|---|
| Text embeddings | ~750ms | 10-30 sequential `embed_text()` calls |
| Redundant embeddings | ~940ms | Post-selection re-embeds all queries |
| Keyframe extraction | 6-18s/shot | 12 sequential ffmpeg subprocess calls |
| Vision judge | 2-5s/shot | Gemini API, 1 call per shot, sequential |
| Shot planner | 2-5s × N segments | Gemini API, 1 call per segment, sequential |

**Total aligned overhead**: ~36-60s. Target after optimization: ~12-15s (**60%+ reduction**).

## Solution: Two-Phase Bulk I/O + Sequential Scoring

Restructure `_select_for_shot_plan()` into two phases:

- **Phase A (Bulk I/O)**: All embeddings, DB queries, keyframe fetches, keyframe extractions, and vision judge calls — batched and parallelized. No scoring or clip picking.
- **Phase B (Sequential Scoring)**: Consume pre-fetched data. Score candidates, pick clips, build TrimSpecs. Maintains `already_used` deduplication sequentially — no thread-safety concerns.

### Optimization 1: Batch Text Embeddings

**New method**: `EmbeddingService.embed_texts(texts: list[str]) -> list[np.ndarray]`

SigLIP's processor already supports `text=[t1, t2, ...]`. One forward pass for all texts, split output tensor into per-text normalized vectors.

**Usage in Phase A:**
```
all_queries = [q for shot in shots for q in shot.visual_queries]
all_embeddings = embedding_service.embed_texts(all_queries)
# distribute back: embeddings_by_shot[shot_idx] = [embs for this shot's queries]
```

**Eliminates redundant post-selection embeddings**: Cache embeddings during selection, reuse for `SelectionResult.query_embeddings_per_segment` instead of re-computing.

**Savings**: ~750ms + ~940ms = **~1.7s**

### Optimization 2: Parallel Keyframe Extraction

**Current**: `extract_keyframe()` called sequentially for each top-K candidate per shot. Each call spawns ffmpeg (~0.5s). 5 shots × 12 candidates = 60 calls.

**New**: Collect all `(asset_id, video_path, timestamp)` tuples across all shots in Phase A, extract in parallel via `ThreadPoolExecutor(max_workers=8)`.

Thread-safe: each ffmpeg call writes to a unique cache path keyed by `(asset_id, mtime_ns, timestamp)`. No shared mutable state.

**Savings**: 5 shots × 12 × 0.5s = 30s → ~4s. **~26s saved.**

### Optimization 3: Parallel Vision Judge Calls

**Current**: `vision_judge.rank()` called once per shot, sequentially. Each is an independent Gemini API round-trip (~3s).

**New**: After all keyframes are extracted in Phase A, fire all vision judge calls in parallel via `ThreadPoolExecutor(max_workers=5)`.

Each call is independent — own candidates, own narration excerpt. `gemini_retry.call_with_retry` is per-call and thread-safe (no shared mutable state). 429 retries are independent.

**Result**: `judge_results[shot_idx]` consumed in Phase B to determine primary clip per shot.

**Savings**: 5 × 3s = 15s → ~4s. **~11s saved.**

### Optimization 4: Parallel Shot Planning

**New method**: `ShotPlanner.plan_brief_parallel(segments_with_timing, target_cut_seconds) -> ShotPlan`

Fires all `plan_segment()` calls concurrently via `ThreadPoolExecutor`. Each segment is independent (different text, word timestamps, duration). Cost tracking accumulates after all futures complete.

**Savings**: 3 × 3s = 9s → ~4s. **~5s saved.**

### Optimization 5: Batch Keyframe DB Fetch

**Current**: `get_keyframes_for_assets()` called once per shot (already batched within a shot). With 5 shots, that's 5 DB round-trips.

**New**: In Phase A, after fetching candidates for all shots, collect ALL unique candidate IDs and make a single `get_keyframes_for_assets()` call.

**Savings**: 5 calls → 1 call. ~75ms → ~20ms. **~55ms saved.** (Small but free.)

### Two-Phase Architecture

**Phase A — Bulk Preparation:**
1. Batch-embed all shot visual queries → `embeddings_by_shot` dict
2. Fetch DB candidates per shot (using pre-computed embeddings) → `candidates_by_shot` dict
3. Single batch keyframe fetch for ALL candidate IDs → `all_keyframes_map`
4. Score all candidates per shot (CPU-only, pre-fetched keyframes) → `scored_by_shot` dict
5. Parallel keyframe JPEG extraction for vision judge top-K → `kf_paths` dict
6. Parallel vision judge calls → `judge_results` dict

**Phase B — Sequential Picking:**
```
for shot in shots:
    scored = scored_by_shot[shot_idx]
    primary_idx = determine_primary(scored, judge_results.get(shot_idx))
    # Fill loop — same as current, picks clips, builds TrimSpecs
    # Updates already_used set sequentially
```

Phase B is identical to the current fill loop — just consuming pre-computed data instead of doing I/O inline.

### Thread Safety Analysis

| Component | Thread-safe? | Why |
|---|---|---|
| `embed_texts()` | Yes | Single call, no concurrency |
| `_fetch_candidates()` | Yes (sequential) | psycopg2 connection per call, no shared state |
| `get_keyframes_for_assets()` | Yes | Single call, read-only DB query |
| `_score_candidate()` | Yes | Pure function, numpy operations |
| `extract_keyframe()` | Yes | Independent subprocess, unique cache paths |
| `vision_judge.rank()` | Yes | Independent API call, `call_with_retry` has no shared state |
| `plan_segment()` | Yes | Independent API call, pure function |
| Fill loop (`already_used`) | Sequential only | Mutable set, not shared across threads |

### Embedding Cache for SelectionResult

Currently `_select_all_shot_plan()` (and `_select_first_clip`, `_select_reference_clip`, `_select_average`) re-embeds all segment queries post-selection to populate `SelectionResult.query_embeddings_per_segment`.

**Fix**: Store `query_embeddings_per_segment` during Phase A (the batch embed already computes these). Pass them through to the SelectionResult builder. No re-computation needed.

## Files to Modify

| File | Change |
|------|--------|
| `src/assets/embeddings.py` | Add `embed_texts()` batch method |
| `src/pipeline/asset_selector.py` | Two-phase restructure of `_select_for_shot_plan()`, embedding cache for SelectionResult |
| `src/pipeline/shot_planner.py` | Add `plan_brief_parallel()` method |
| `src/ui/pipeline_runner.py` | Call `plan_brief_parallel()` instead of `plan_brief()` |

## Files Unchanged

| File | Why |
|------|-----|
| `src/pipeline/keyframe_cache.py` | Already thread-safe, no API changes |
| `src/pipeline/vision_judge.py` | `rank()` is already stateless and thread-safe |
| `src/pipeline/gemini_retry.py` | `call_with_retry` is per-call, no shared state |
| `src/assets/database.py` | Connection pooling already handles concurrent access |
| `src/ffmpeg/composer.py` | Downstream, unaffected |
| `src/pipeline/stage2.py` | Calls asset_selector.select() — interface unchanged |

## Testing

### Unit Tests
1. `embed_texts()` — batch of 5 returns 5 normalized 1152d vectors matching sequential calls
2. `plan_brief_parallel()` — same ShotPlan as `plan_brief()`; costs accumulate correctly
3. Two-phase `_select_for_shot_plan()` — same selection results as before (regression)

### Concurrency Tests
4. Parallel keyframe extraction — 10 requests produce 10 cached JPEGs, no conflicts
5. Parallel vision judge — mock 3 concurrent `rank()` calls, all return verdicts

### Regression
All existing 771 tests must pass unchanged.

## Expected Impact

| Optimization | Before | After | Saved |
|---|---|---|---|
| Batch embeddings | 750ms | 150ms | 600ms |
| Eliminate redundant embeds | 940ms | 0ms | 940ms |
| Parallel keyframe extraction | 30s | 4s | 26s |
| Parallel vision judge | 15s | 4s | 11s |
| Parallel shot planning | 9s | 4s | 5s |
| Batch keyframe DB fetch | 75ms | 20ms | 55ms |
| **Total** | **~56s** | **~12s** | **~44s (78%)** |
