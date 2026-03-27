# Video Generation Tracking — Design Spec

## Goal

Track the "DNA" of every generated video — which clips, what settings, what scores — so we can later correlate with ad performance stats from external platforms. No full text bodies stored. Schema designed for stability: stable columns for filtering, JSONB for flexible/evolving data.

## Architecture

New `generated_videos` table in PostgreSQL alongside existing `source_videos` and `assets`. One row per render. Status lifecycle: `draft` → `approved` / `rejected`. External matching via nullable `external_id` field (set later when correlating with ad platform data).

Data is captured at render time from the existing `Stage2RenderResult`, `SelectionResult`, and `CreativeBrief` objects that the pipeline already produces. No new pipeline logic — just persistence of what's already computed.

## Table Schema

### Stable columns (indexed, used for filtering)

```sql
CREATE TABLE IF NOT EXISTS generated_videos (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    status          TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'approved', 'rejected')),
    updated_at      TIMESTAMPTZ,                       -- set on status change
    output_path     TEXT,                              -- path to rendered .mp4
    external_id     TEXT UNIQUE,                       -- for matching with ad platform IDs (set later)

    -- Key filterable dimensions
    platform        TEXT NOT NULL,                     -- meta / tiktok / youtube_shorts
    actual_duration FLOAT,                             -- rendered video duration in seconds
    style_coherence FLOAT,                             -- 0.0-1.0, overall style consistency
    total_cost      FLOAT DEFAULT 0,                   -- brief_processing + voiceover (mirrors Stage2RenderResult.total_cost)
    hook_asset_ids  UUID[],                            -- asset IDs in hook (point-in-time snapshot; may reference deleted assets)

    -- Flexible JSONB columns
    settings        JSONB DEFAULT '{}',                -- pipeline settings snapshot
    segments        JSONB DEFAULT '[]',                -- per-segment breakdown with assets
    costs           JSONB DEFAULT '{}',                -- cost breakdown
    metadata        JSONB DEFAULT '{}'                 -- catch-all for future fields
);
```

### Indexes

```sql
CREATE INDEX IF NOT EXISTS idx_gv_status ON generated_videos (status);
CREATE INDEX IF NOT EXISTS idx_gv_platform ON generated_videos (platform);
CREATE INDEX IF NOT EXISTS idx_gv_created ON generated_videos (created_at DESC);
-- Note: external_id UNIQUE already creates an implicit index, no explicit one needed.
```

### JSONB column structures

**`settings`** — pipeline configuration snapshot (values NOT already in stable columns):
```json
{
  "caption_style": "bold_white",
  "voice_id": "8PPRuSWFeWFHOif8A4dJ",
  "duration_target": 30,
  "style_consistency": 0.4,
  "anchor_mode": "first_clip",
  "transition": "dissolve",
  "transition_duration": 0.5,
  "tags": ["fitness", "urban"]
}
```

**`segments`** — per-segment breakdown with asset details:
```json
[
  {
    "type": "hook",
    "search_queries": ["energetic opener", "bright flash"],
    "style_hint": "fast cuts, bright",
    "target_duration": 5.0,
    "actual_duration": 5.2,
    "asset_count": 2,
    "avg_content_score": 0.73,
    "avg_style_score": 0.61,
    "needs_trimming": false,
    "assets": [
      {
        "asset_id": "uuid-string",
        "source_video_id": "uuid-string",
        "scene_index": 2,
        "content_score": 0.80,
        "style_score": 0.65,
        "duration": 3.1,
        "tags": ["fitness", "urban"],
        "drive_file_id": "abc123"
      }
    ]
  },
  {
    "type": "body",
    "...": "..."
  },
  {
    "type": "cta",
    "...": "..."
  }
]
```

**`costs`** — cost breakdown:
```json
{
  "brief_processing": 0.002,
  "voiceover": 0.015,
  "render_time_seconds": 12.3
}
```

**`metadata`** — catch-all (empty initially, for future use):
```json
{}
```

## Data Flow

### On render (status = draft)

When `PipelineRunner.prepare_and_render()` completes, `generate.py` gathers from session state:
- `CreativeBrief` → platform, all settings (duration_target, style_consistency, anchor_mode, tags, caption_style, voice_id, transition — these are all on the brief already)
- `SelectionResult` → segment assets, scores, coherence, hook_asset_ids
- `RenderResult` → output_path, actual_duration (mapped from `RenderResult.duration`), voiceover_cost, render_time_seconds

Calls `runner.build_tracking_record(brief, selection, render_result)` — no separate `settings` dict needed since `CreativeBrief` already contains all sidebar settings. Insert into `generated_videos` with `status='draft'`. Store the returned UUID in session state.

### On approve

Update `status = 'approved'`. The video file is kept on disk.

### On reject

Update `status = 'rejected'`. The video file is deleted (existing cleanup behavior).

### On re-render

New row inserted (new UUID). Previous row stays with whatever status it had.

### On "Start New"

No tracking action — just starts a fresh wizard flow.

## Components

### 1. `src/assets/database.py` — Schema + CRUD

**New dataclass:**

```python
@dataclass
class GeneratedVideoRecord:
    id: uuid.UUID | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    status: str = "draft"
    output_path: str | None = None
    external_id: str | None = None
    platform: str = "meta"
    actual_duration: float | None = None
    style_coherence: float | None = None
    total_cost: float = 0.0
    hook_asset_ids: list[uuid.UUID] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    segments: list[dict[str, Any]] = field(default_factory=list)
    costs: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
```

**New methods on `AssetDatabase`:**

- `insert_generated_video(record: GeneratedVideoRecord) -> uuid.UUID`
- `update_generated_video_status(video_id: uuid.UUID, status: str) -> None` — also sets `updated_at = NOW()`
- `get_generated_video(video_id: uuid.UUID) -> GeneratedVideoRecord | None`
- `list_generated_videos(status: str | None = None, platform: str | None = None, limit: int = 50) -> list[GeneratedVideoRecord]`

**Migration:** Add `CREATE TABLE IF NOT EXISTS generated_videos` to `migrate()`. No ALTER TABLE needed — new table only.

### 2. `src/ui/pipeline_runner.py` — Build tracking record

Add a method that assembles `GeneratedVideoRecord` from the pipeline results:

```python
def build_tracking_record(
    self,
    brief: CreativeBrief,
    selection: SelectionResult,
    render_result: RenderResult,
) -> GeneratedVideoRecord:
```

All sidebar settings (caption_style, voice_id, transition, tags, etc.) are already on `CreativeBrief` — no separate settings dict needed. This method extracts the structured data from the existing result objects and packages it into the record. Called from `generate.py` after render, before displaying step 4.

### 3. `src/ui/views/generate.py` — Capture on render/approve/reject

- **After render (step 4 entry):** Call `build_tracking_record()`, insert into DB, store `generated_video_id` in session state.
- **On Approve:** `update_generated_video_status(id, 'approved')`
- **On Reject:** `update_generated_video_status(id, 'rejected')`

### 4. CLI — Optional listing command

Add `python -m src assets generations [--status approved] [--platform meta] [--limit 20]` to list tracked videos with key metrics. Simple table output.

## What's tracked vs. skipped

**Tracked:**
- Platform, all pipeline settings
- Per-segment: type, search queries, style hint, target/actual duration, asset count, content/style scores
- Per-asset: asset_id, source_video_id, scene_index, content/style scores, duration, tags, drive_file_id
- Hook assets denormalized for quick queries
- Style coherence score
- Cost breakdown (LLM, TTS, render time)
- Status lifecycle (draft/approved/rejected)
- External ID for future ad platform matching

**Skipped:**
- `full_script` (voiceover text)
- `segment_text` (per-segment copy)
- Raw embeddings
- Full ProcessedBrief object
- Video file bytes (just the path)

## Future extensions (not in scope now)

- External ID matching with ad platform stats (Meta Ads API, TikTok Ads, etc.)
- Aggregation queries (best hooks, optimal coherence range, cost efficiency)
- A/B test tracking (variant groups)
- Asset usage frequency dashboard
- Export to CSV/analytics tools

## Tests

- `test_insert_generated_video` — insert and retrieve, verify all fields roundtrip including nested JSONB (segments with assets array, UUID strings, floats)
- `test_update_status` — insert draft, update to approved, verify status and updated_at is set
- `test_list_generated_videos_filters` — insert multiple, filter by status/platform
- `test_build_tracking_record` — mock brief/selection/render, verify record fields
- `test_hook_asset_ids_extracted` — verify hook segment assets are denormalized correctly
- `test_external_id_unique` — two records can't share an external_id
