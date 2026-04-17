# Character Consistency for UGC-Style Ads

## Problem

When generating UGC-style video ads, the pipeline selects clips purely by semantic and style similarity. There is no concept of character identity — a 30-second ad might show 5 different people across its segments. Real UGC ads typically feature one consistent person (creator, actor, or AI avatar) throughout, mixed with generic B-roll (app screens, product shots, lifestyle footage without a specific person).

## Goal

Allow users to select a character and have the pipeline keep that character consistent across all person-featuring scenes, while still using generic clips for non-character scenes (app demos, product close-ups, etc.). Support both real filmed people and AI-generated avatars.

## Design

### Data Model

#### `characters` table

| Column | Type | Notes |
|--------|------|-------|
| `id` | UUID PK | |
| `name` | TEXT NOT NULL | User-facing label ("Sarah", "Avatar_01") |
| `face_embedding` | vector(512) | ArcFace centroid of all samples, nullable for manual-only characters |
| `thumbnail_path` | TEXT | Representative frame for UI display |
| `source_type` | TEXT | `"real"`, `"ai_avatar"`, or `"unknown"` |
| `metadata` | JSONB | Flexible (generator tool, notes, etc.) |
| `created_at` | TIMESTAMPTZ | |
| `updated_at` | TIMESTAMPTZ | |

#### `asset_characters` junction table

| Column | Type | Notes |
|--------|------|-------|
| `asset_id` | UUID FK → assets(id) ON DELETE CASCADE | |
| `character_id` | UUID FK → characters(id) ON DELETE CASCADE | |
| `confidence` | FLOAT | 0-1, from face detection (or 1.0 if manual) |
| `is_primary` | BOOLEAN DEFAULT true | Main character vs. background person |
| UNIQUE(asset_id, character_id) | | |

#### `character_face_samples` table

| Column | Type | Notes |
|--------|------|-------|
| `id` | UUID PK | |
| `character_id` | UUID FK → characters(id) ON DELETE CASCADE | |
| `face_embedding` | vector(512) | Individual sample embedding |
| `source_asset_id` | UUID FK → assets(id) | Which clip this came from |
| `frame_timestamp` | FLOAT | Timestamp in the clip |
| `created_at` | TIMESTAMPTZ | |

The representative `characters.face_embedding` is the centroid (mean) of all `character_face_samples` entries. It is recalculated whenever samples are added, removed, or merged.

Multiple samples per character handle variation in angle, lighting, expression, and (for AI avatars) cross-generator differences.

### Face Detection & Clustering Pipeline

#### Model

InsightFace with ArcFace backbone (`buffalo_l` model pack). Produces 512d face embeddings. Runs on CPU (~100ms per frame).

#### New module: `src/assets/face_detector.py`

Core class: `FaceDetector`

**Methods:**
- `detect_faces(frame: PIL.Image) -> list[DetectedFace]` — returns bounding boxes, confidence, 512d embedding per face
- `match_to_characters(face_embedding, characters) -> Optional[tuple[Character, float]]` — cosine similarity against all character centroids, returns best match if above threshold
- `cluster_faces(face_embeddings) -> list[list[int]]` — agglomerative clustering for grouping unmatched faces in batch ingest
- `update_centroid(character_id)` — recalculate `characters.face_embedding` from all samples

#### Integration into ingest (`src/assets/ingest.py`)

After scene splitting and SigLIP embedding extraction, a new step runs per clip:

1. **Extract faces** — reuse the 3 keyframes already extracted for auto-tagging. Run face detection on each.
2. **Filter** — discard faces below detection confidence 0.6 or smaller than 5% of frame area (background people).
3. **Aggregate** — average face embeddings across keyframes for the same person in the clip. Result: one face embedding per detected person per clip.
4. **Match to existing characters** — cosine similarity against all `characters.face_embedding` centroids. If best match similarity > 0.55, assign to that character. Confidence = similarity score.
5. **Cluster unmatched** — across a batch ingest, unmatched faces are clustered (agglomerative, distance threshold 0.55). Each cluster becomes a new unnamed character ("Unknown Character 1") pending user review.
6. **Store** — create `asset_characters` links + `character_face_samples` entries. Recalculate centroids.

Clips with no detected faces get no character assignment and are naturally available as "generic" clips.

#### Thresholds (configurable)

| Parameter | Default | Purpose |
|-----------|---------|---------|
| Match similarity | 0.55 | Min cosine similarity to assign to existing character |
| Cluster distance | 0.55 | Agglomerative clustering threshold |
| Min face area | 5% of frame | Filter background people |
| Min detection confidence | 0.6 | Filter low-quality detections |

### Brief Processing Changes

#### `CreativeBrief` new fields

```python
character_id: Optional[UUID] = None
character_consistency: bool = False
```

#### `ScriptSegment` new field

```python
requires_character: bool = False
```

#### BriefProcessor prompt update

When `character_consistency` is true, the LLM prompt is extended to instruct:

> For each segment, output `requires_character: true` if the segment's visuals naturally feature a person (speaking, demonstrating, reacting, lifestyle scene with a person) or `false` if the segment is inherently impersonal (app screenshot, product close-up, abstract motion, text overlay, store listing).

The LLM already analyzes narrative context per segment to generate `visual_search_queries`, so this is a natural extension of its existing reasoning.

### Asset Selection Changes

#### `AssetSelector` modifications

When `brief.character_id` is set and `brief.character_consistency` is true:

**For segments where `requires_character=True`:**
1. Add character filter to DB query: JOIN `asset_characters` WHERE `character_id = brief.character_id` AND `confidence >= 0.4`
2. Score and rank candidates using existing content/style/duration/variety logic
3. **Fallback:** if fewer clips than needed are found, or top candidate content similarity < 0.15, remove the character filter and select generic clips instead. Log a warning so the user sees it in Step 3.

**For segments where `requires_character=False`:**
1. Normal selection with no character filter
2. Optionally exclude clips assigned to any character (configurable via `exclude_characters_from_generic: bool = False` on the brief) to prevent the character from appearing in "generic" segments where they shouldn't be

#### Database search method changes

`search_by_content` and `search_two_stage` gain an optional `character_id: Optional[UUID]` parameter. When provided, the query adds:

```sql
JOIN asset_characters ac ON ac.asset_id = a.id
WHERE ac.character_id = %s AND ac.confidence >= 0.4
```

### Character Management UI

#### New "Characters" tab in Asset Library (`src/ui/views/library.py`)

**Character grid view:**
- Card per character: thumbnail, name, source type badge (real/ai_avatar/unknown), clip count
- "Pending Review" section at top for unnamed auto-detected characters

**Character detail view (click a card):**
- Editable name field
- Source type selector (real / ai_avatar / unknown)
- All assigned clips with confidence scores
- Face sample gallery (keyframes used for matching)
- Actions: rename, merge with another character, delete (unlinks clips, doesn't delete them)

**Merge flow:**
1. Select two characters
2. Confirm merge
3. All clips and face samples reassigned to surviving character
4. Centroid recalculated
5. Other character deleted

**Manual assignment:**
- In Scene Clips tab, add a "Character" column with dropdown to assign/unassign clips
- Can create a new character from any clip (uses that clip's face as first sample)

### Video Generation UI Changes

#### Step 1 (Brief Input) — `src/ui/views/generate.py`

- **"Keep consistent character" checkbox** — toggles `character_consistency`
- **Character picker dropdown** — visible when checkbox is on. Shows characters with clip counts and thumbnails (e.g., "Sarah (47 clips)")
- **Warning banner** — if selected character has < 10 clips: "Limited footage for this character — some scenes may fall back to generic clips"

#### Step 2 (Review Segments)

- Each segment shows badge: "Character" or "Generic" based on `requires_character`
- User can manually toggle the flag per segment if the LLM's classification is wrong

#### Step 3 (Review Assets)

- Character-filtered segments show the character name
- Fallback segments show: "Fallback — no suitable character clip found"
- Existing clip swap functionality still works

## New Dependencies

- `insightface` — face detection and ArcFace face embedding extraction
- `onnxruntime` — inference runtime for InsightFace models

## Files Changed

**New:**
- `src/assets/face_detector.py` — FaceDetector class
- DB migration for `characters`, `asset_characters`, `character_face_samples` tables

**Modified:**
- `src/assets/database.py` — new tables, character CRUD, character-filtered search
- `src/assets/ingest.py` — face detection step post-embedding
- `src/pipeline/brief_processor.py` — `character_id`/`character_consistency` on CreativeBrief, `requires_character` on ScriptSegment
- `src/pipeline/asset_selector.py` — character filtering + fallback logic
- `prompts/brief_processor.md` and `prompts/brief_processor_v3.md` — prompt update for `requires_character` output
- `src/ui/views/library.py` — Characters tab, merge/rename/assign UI
- `src/ui/views/generate.py` — character toggle, picker, per-segment badges

## Out of Scope

- AI avatar generation within the pipeline
- Character-aware auto-tag refinement (e.g., auto-tag "talking_head:sarah")
- Analytics on character usage/performance
- Character-specific voice pairing (auto-selecting a voice to match a character)
