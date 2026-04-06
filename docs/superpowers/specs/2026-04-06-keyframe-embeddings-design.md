# Multi-Vector Keyframe Embeddings — Design Spec

**Date:** 2026-04-06  
**Status:** Implemented  
**Problem:** Asset selection returns mediocre matches because each clip is represented by a single "medoid" frame embedding, discarding 2/3 of visual content. Style embeddings average 5 frames into one vector, losing intra-clip variation.

## Goals

1. Improve content search relevance by storing per-keyframe embeddings and searching against all of them.
2. Capture per-keyframe style variation (e.g., lighting changes within a scene).
3. Eliminate redundant frame extraction during ingest (currently 11 ffmpeg calls per scene → 5, by extracting once and reusing).
4. Improve LLM-generated search queries to better match static frames.
5. Provide a painless migration path for existing data.

## Non-Goals

- Changing the SigLIP 2 model or embedding dimensionality.
- Changing the style embedding formula (HSV histogram + stats).
- Modifying the IVFFlat index strategy (lists count, index type).
- Changing anchor modes or the scoring weight formula in AssetSelector.

---

## Schema: `asset_keyframes` Table

```sql
CREATE TABLE IF NOT EXISTS asset_keyframes (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    asset_id UUID NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    frame_index INT NOT NULL,
    timestamp_sec FLOAT NOT NULL,
    content_embedding vector(1152) NOT NULL,
    style_embedding vector(149) NOT NULL,
    UNIQUE (asset_id, frame_index)
);

CREATE INDEX IF NOT EXISTS idx_kf_asset
    ON asset_keyframes (asset_id);
```

IVFFlat index on `content_embedding` is created conditionally (same pattern as `assets` table — only when row count >= 1000, i.e. ~200 assets × 5 keyframes):

```sql
CREATE INDEX IF NOT EXISTS idx_kf_content_emb
    ON asset_keyframes USING ivfflat (content_embedding vector_cosine_ops)
    WITH (lists = 30);
```

### Relationship to `assets` Table

The existing `assets.content_embedding` and `assets.style_embedding` columns are **retained** and become **aggregate vectors** (mean of keyframes). They serve as the fast pre-filter layer for pgvector nearest-neighbor search. The keyframe table provides precision re-ranking.

- `assets.content_embedding` = L2-normalized mean of keyframe content embeddings
- `assets.style_embedding` = L2-normalized mean of keyframe style embeddings

### Keyframe Count

Increase from 3 to **5 keyframes** per asset. Frames extracted at evenly spaced positions (avoiding exact start/end): 1/6, 2/6, 3/6, 4/6, 5/6 of clip duration. This improves temporal coverage for clips with varied content.

---

## Embedding Pipeline Refactor

### Current Flow (per scene, during ingest)

1. `embed_video_representative(scene_path)` — extracts 3 frames, embeds each, picks medoid → 3 ffmpeg calls
2. `compute_style_vector(scene_path)` — extracts 5 frames, computes HSV stats → 5 ffmpeg calls  
3. `auto_tag(scene_path)` — extracts 3 frames, embeds each, matches against descriptions → 3 ffmpeg calls

**Total: 11 ffmpeg calls per scene.**

### New Flow

1. Extract 5 frames once via `extract_frames(scene_path, num_frames=5)` → 5 ffmpeg calls (1 per frame)
2. Embed all 5 frames with SigLIP → 5 content vectors (1152d each)
3. Compute per-frame style vector from the same PIL images → 5 style vectors (149d each)
4. Compute aggregate content = L2-normalized mean of 5 content vectors
5. Compute aggregate style = L2-normalized mean of 5 style vectors
6. Run auto_tag using the already-computed content embeddings (zero extra frames)
7. Store aggregates in `assets` row, store all 5 keyframes in `asset_keyframes`

**Total: 5 ffmpeg calls per scene (one per frame). Down from 11.**

### API Changes to `EmbeddingService`

New method:

```python
def embed_asset_full(self, video_path: Path, num_frames: int = 5) -> AssetEmbeddings:
    """Extract frames once, compute all embeddings in a single pass.
    
    Returns AssetEmbeddings with:
    - content_embedding: L2-normalized mean of keyframe content vectors
    - style_embedding: L2-normalized mean of keyframe style vectors  
    - keyframe_embeddings: list of per-frame content vectors
    - keyframe_style_embeddings: list of per-frame style vectors
    - keyframe_timestamps: list of frame timestamps in seconds
    """
```

The existing `embed_asset()` and `embed_video_representative()` methods are kept for backward compatibility but deprecated — ingest paths switch to `embed_asset_full()`.

### Changes to `AssetEmbeddings` Dataclass

```python
@dataclass
class AssetEmbeddings:
    content_embedding: np.ndarray          # 1152d mean of keyframes
    style_embedding: np.ndarray            # 149d mean of keyframe styles
    keyframe_embeddings: list[np.ndarray]  # per-frame 1152d content vectors
    keyframe_style_embeddings: list[np.ndarray]  # per-frame 149d style vectors (NEW)
    keyframe_timestamps: list[float]       # per-frame timestamps in seconds (NEW)
```

### Changes to `auto_tag()`

New signature accepts pre-computed embeddings:

```python
def auto_tag(self, video_path: Path | None = None, 
             frame_embeddings: list[np.ndarray] | None = None) -> list[str]:
```

When `frame_embeddings` is provided, skip frame extraction and SigLIP embedding entirely. The ingest pipeline passes the keyframe content embeddings directly.

---

## Search Changes

### Two-Stage Search with Keyframe Re-Ranking

**Stage 1 — Recall (unchanged):** Query `assets.content_embedding` via pgvector cosine distance. Returns top `limit * 3` candidates. This uses the aggregate (mean) embedding and the existing IVFFlat index.

**Stage 2 — Keyframe Precision (new):** For each candidate asset from Stage 1:
1. Fetch its keyframes from `asset_keyframes` (batch query by asset IDs)
2. Compute `max(cosine(query_embedding, kf.content_embedding))` across all keyframes
3. Use this max-keyframe score as the content score instead of the dot product with the aggregate

### Changes to `AssetDatabase`

New method:

```python
def get_keyframes_for_assets(self, asset_ids: list[UUID]) -> dict[UUID, list[KeyframeRecord]]:
    """Batch-fetch keyframe embeddings for a set of assets.
    
    Returns dict mapping asset_id → list of KeyframeRecord, ordered by frame_index.
    """
```

New dataclass:

```python
@dataclass
class KeyframeRecord:
    id: UUID
    asset_id: UUID
    frame_index: int
    timestamp_sec: float
    content_embedding: np.ndarray
    style_embedding: np.ndarray
```

### Changes to `AssetSelector._score_candidate()`

The scoring function receives keyframe embeddings (when available) and uses max-keyframe content score:

```python
# Before (single embedding):
content_score = max(float(np.dot(q, asset.content_embedding)) for q in query_embeddings)

# After (keyframe-level):
if keyframes:  # list of KeyframeRecord for this asset
    content_score = max(
        float(np.dot(q, kf.content_embedding))
        for q in query_embeddings
        for kf in keyframes
    )
else:
    # Fallback for assets without keyframes (pre-migration data)
    content_score = max(float(np.dot(q, asset.content_embedding)) for q in query_embeddings)
```

Same pattern for style scoring when style_anchor is provided:

```python
if keyframes:
    style_score = max(float(np.dot(style_anchor, kf.style_embedding)) for kf in keyframes)
else:
    style_score = float(np.dot(style_anchor, asset.style_embedding))
```

### Changes to `_fetch_candidates()`

After fetching candidate assets via `search_by_content()`, batch-fetch their keyframes:

```python
candidates = self._fetch_candidates(query_embeddings, database, limit, tags)
asset_ids = [a.id for a in candidates.values() if a.id]
keyframes_map = database.get_keyframes_for_assets(asset_ids)
```

Pass `keyframes_map` through to `_score_candidate()`.

### Changes to `search_two_stage()`

The `AssetDatabase.search_two_stage()` method also performs content+style re-ranking. Update its Stage 2 to use keyframe embeddings when available — same pattern as `_score_candidate()`: fetch keyframes for candidates, use max-keyframe similarity for content and style scores during re-ranking. Falls back to aggregate embeddings for assets without keyframes.

---

## LLM Query Prompt Improvement

Update `prompts/brief_processor.md` and `prompts/brief_processor_v3.md`:

**Current instruction:**
> visual_search_queries: 2-3 per segment. These must be CONCRETE visual descriptions suitable for video clip search (e.g. "close-up of hands scrolling through outfit options on phone", "woman smiling while checking herself in mirror wearing new outfit"). NOT abstract concepts.

**Updated instruction:**
> visual_search_queries: 2-3 per segment. Each query describes what a SINGLE VIDEO FRAME would look like — a frozen moment, not an action sequence. Use present-tense static descriptions: "woman holding phone, looking at screen" instead of "woman picks up phone and starts scrolling". Focus on visible objects, poses, and compositions rather than actions or transitions. Examples: "close-up of hands holding smartphone with outfit grid on screen", "woman in mirror, smiling, wearing casual outfit", "app store download button on phone screen". NOT abstract concepts or temporal sequences.

---

## Migration Strategy

### 1. Schema Migration in `migrate()`

Add to `AssetDatabase.migrate()` after the existing `assets` table creation:

```python
cur.execute("""
    CREATE TABLE IF NOT EXISTS asset_keyframes (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        asset_id UUID NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
        frame_index INT NOT NULL,
        timestamp_sec FLOAT NOT NULL,
        content_embedding vector(1152) NOT NULL,
        style_embedding vector(149) NOT NULL,
        UNIQUE (asset_id, frame_index)
    );
""")
cur.execute("""
    CREATE INDEX IF NOT EXISTS idx_kf_asset
        ON asset_keyframes (asset_id);
""")
# Conditional IVFFlat index
cur.execute("SELECT COUNT(*) FROM asset_keyframes;")
kf_count = cur.fetchone()[0]
if kf_count >= 1000:
    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_kf_content_emb
            ON asset_keyframes USING ivfflat (content_embedding vector_cosine_ops)
            WITH (lists = 30);
    """)
```

### 2. Standalone SQL Migration File

Provide `migrations/002_keyframe_embeddings.sql` for manual execution:

```sql
-- Migration: Add asset_keyframes table for multi-vector search
-- Safe to run multiple times (idempotent)

CREATE TABLE IF NOT EXISTS asset_keyframes (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    asset_id UUID NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    frame_index INT NOT NULL,
    timestamp_sec FLOAT NOT NULL,
    content_embedding vector(1152) NOT NULL,
    style_embedding vector(149) NOT NULL,
    UNIQUE (asset_id, frame_index)
);

CREATE INDEX IF NOT EXISTS idx_kf_asset
    ON asset_keyframes (asset_id);

-- IVFFlat index: run manually after backfill when table has >= 1000 rows
-- CREATE INDEX IF NOT EXISTS idx_kf_content_emb
--     ON asset_keyframes USING ivfflat (content_embedding vector_cosine_ops)
--     WITH (lists = 30);
```

### 3. Backfill CLI Command

New CLI command `backfill-keyframes` to populate keyframes for existing assets:

```
python -m src.cli backfill-keyframes [--batch-size 50] [--num-frames 5]
```

For each asset without keyframes:
1. Load the scene clip from `assets.file_path`
2. Run `embed_asset_full()` to compute all keyframes
3. Insert keyframes into `asset_keyframes`
4. Update `assets.content_embedding` and `assets.style_embedding` with new mean vectors

### 4. Backward Compatibility

- Assets without keyframes continue to work — `_score_candidate()` falls back to the aggregate embedding
- No breaking changes to the `assets` table
- Existing CLI commands work unchanged; keyframes are populated automatically on new ingests

---

## Files Changed

| File | Change |
|------|--------|
| `src/assets/database.py` | Add `asset_keyframes` table to `migrate()`, add `KeyframeRecord` dataclass, add `insert_keyframes()`, `get_keyframes_for_assets()`, `delete_keyframes_for_asset()` methods |
| `src/assets/embeddings.py` | Add `keyframe_style_embeddings` and `keyframe_timestamps` to `AssetEmbeddings`, add `embed_asset_full()` method, add `compute_style_from_frame()` static method |
| `src/assets/ingest.py` | Refactor `ingest_file()`, `_process_drive_download()`, `ingest_precut_clips()` to use single-pass embedding, insert keyframes, pass frame embeddings to `auto_tag()` |
| `src/pipeline/asset_selector.py` | Update `_fetch_candidates()` to batch-fetch keyframes, update `_score_candidate()` to use max-keyframe scores, update `_fill_duration()` score reporting |
| `prompts/brief_processor.md` | Update `visual_search_queries` instruction for static frame descriptions |
| `prompts/brief_processor_v3.md` | Same prompt update |
| `src/cli.py` | Add `backfill-keyframes` command |
| `migrations/002_keyframe_embeddings.sql` | Standalone idempotent migration |
| `tests/test_embeddings.py` | Add tests for `embed_asset_full()`, per-frame style, frame reuse |
| `tests/test_asset_selector.py` | Add tests for keyframe-based scoring, fallback to aggregate |
| `tests/test_database.py` | Add tests for keyframe CRUD and batch fetch |
| `docs/adr/` | New ADR-009 documenting this decision |
| `docs/ARCHITECTURE.md` | Update embedding and search sections |

---

## Testing Strategy

1. **Unit tests for `embed_asset_full()`** — verify 5 keyframes returned, aggregates are normalized means, timestamps are correct.
2. **Unit tests for `compute_style_from_frame()`** — verify per-frame style vector shape and normalization.
3. **Unit tests for `auto_tag()` with pre-computed embeddings** — verify same tags returned whether frames are pre-computed or extracted fresh.
4. **Unit tests for `_score_candidate()` with keyframes** — verify max-keyframe scoring beats aggregate scoring for clips with varied content.
5. **Unit tests for keyframe CRUD** — insert, batch fetch, cascade delete.
6. **Integration test** — ingest a test video, verify keyframes stored, run search, verify keyframe re-ranking improves result ordering vs aggregate-only.
7. **Backward compatibility test** — verify assets without keyframes still score correctly via fallback.
