# Stage2Pipeline Design Spec

**Date:** 2026-03-23
**Module:** `src/pipeline/stage2.py`

## Overview

Stage2Pipeline is the full creative pipeline orchestrator. It takes a `CreativeBrief` (high-level ad copy + creative direction), uses LLM-driven brief processing to segment the script, embedding-based asset selection to match video clips, then delegates rendering to Stage1Pipeline. The result is a finished video with voiceover, captions, and burned subtitles — plus cost tracking and asset traceability.

## Architecture

Stage2Pipeline uses **composition** — it owns BriefProcessor, AssetSelector, and Stage1Pipeline as internal components. It does NOT inherit from Stage1Pipeline because the input types are fundamentally different (CreativeBrief vs RenderBrief).

```
CreativeBrief (user input)
       ↓
BriefProcessor.process() → ProcessedBrief (segments + visual queries)
       ↓
AssetSelector.select() → SelectionResult (matched clips per segment)
       ↓
Stage2Pipeline._prepare_clips() → trimmed clip paths per segment
       ↓
Stage2Pipeline._build_render_brief() → RenderBrief (clip paths + script + transitions)
       ↓
Stage1Pipeline.render() → RenderResult (video + metadata)
       ↓
Stage2Pipeline wraps into Stage2RenderResult (adds costs, asset IDs, coherence, breakdown)
```

## Dependencies

- `src/pipeline/brief_processor.py` — `BriefProcessor`, `CreativeBrief`, `ProcessedBrief`, `ScriptSegment`, `StyleConfig`
- `src/pipeline/asset_selector.py` — `AssetSelector`, `SelectionResult`, `SegmentAssets`
- `src/pipeline/stage1.py` — `Stage1Pipeline`, `RenderBrief`, `RenderResult`
- `src/assets/database.py` — `AssetDatabase`, `AssetRecord`
- `src/assets/embeddings.py` — `EmbeddingService`
- `src/ffmpeg/transitions.py` — `TransitionEffect`, `TransitionType`
- `src/config.py` — `settings`

No new pip dependencies required.

## CreativeBrief Changes

New optional fields added to the existing `CreativeBrief` dataclass:

```python
@dataclass
class CreativeBrief:
    # ... existing fields ...
    transition: str | None = None          # e.g. "dissolve", "fade", matches TransitionType
    transition_duration: float = 0.5       # seconds (0.1–2.0)
    voice_id: str = "default"              # ElevenLabs voice ID, "default" uses settings
    caption_style: str = "bold_white"      # caption style preset name
    output_path: Path = Path("output/final.mp4")
```

`transition`, `transition_duration`, `voice_id`, `caption_style`, and `output_path` pass straight through to `RenderBrief`. The LLM does not see them.

## ProcessedBrief Changes

One new field for cost tracking:

```python
@dataclass
class ProcessedBrief:
    # ... existing fields ...
    processing_cost: float = 0.0    # USD, computed from OpenAI token usage
```

Populated in `BriefProcessor.process()`. The `_call_llm()` method is changed to return
`tuple[dict, float]` — the parsed JSON response and the cost in USD. Cost is computed from
the OpenAI response's `usage` field:
`(usage.prompt_tokens * 0.15 + usage.completion_tokens * 0.60) / 1_000_000` for gpt-4o-mini.

## Dataclasses

### SelectedAssetInfo

```python
@dataclass
class SelectedAssetInfo:
    asset_id: str               # str(UUID)
    source_video_id: str        # str(UUID)
    filename: str
```

### SegmentBreakdown

```python
@dataclass
class SegmentBreakdown:
    segment_type: SegmentType  # "hook", "body", "cta" — uses existing Literal type
    duration: float            # actual filled duration from SegmentAssets.total_duration
    asset_count: int           # len(segment_assets.assets)
    avg_content_score: float   # from SegmentAssets.avg_content_score
    avg_style_score: float     # from SegmentAssets.avg_style_score
```

### Stage2RenderResult

```python
@dataclass
class Stage2RenderResult:
    output_path: Path
    duration: float                         # final video duration in seconds
    render_time_seconds: float              # total wall time (all steps combined)

    # Costs
    brief_processing_cost: float            # OpenAI API cost in USD
    voiceover_cost: float                   # ElevenLabs cost in USD
    total_cost: float                       # sum of above

    # Asset traceability
    selected_assets: list[SelectedAssetInfo]
    style_coherence_score: float            # from SelectionResult

    # Per-segment detail
    segment_breakdown: list[SegmentBreakdown]
```

## Stage2Pipeline Class

```python
class Stage2Pipeline:
    def __init__(
        self,
        database: AssetDatabase | None = None,
        embedding_service: EmbeddingService | None = None,
        brief_processor: BriefProcessor | None = None,
        asset_selector: AssetSelector | None = None,
    ):
```

If any dependency is None, it is created from `settings`:
- `database` → `AssetDatabase(settings.database_url)`
- `embedding_service` → `EmbeddingService()`
- `brief_processor` → `BriefProcessor()`
- `asset_selector` → `AssetSelector()`

Also creates `self.stage1 = Stage1Pipeline()` internally (not injectable — Stage2 always
owns its own Stage1 instance).

Tracks `_owns_database: bool` — `True` when database was self-created, `False` when injected.

### Method: close()

```python
def close(self) -> None:
```

Closes internally-created resources. No-op if database was injected. Swallows close
errors (logged at debug level). CLI commands call this; callers using Stage2Pipeline
outside the CLI should call `close()` when done or use the class as a context manager
(future enhancement).

### Method: render()

```python
def render(self, brief: CreativeBrief) -> Stage2RenderResult:
```

Steps:
1. Start wall-clock timer
2. Early validation: `caption_style` and `transition` checked against known values before any API calls
3. `processed = self.brief_processor.process(brief)` → ProcessedBrief
3. `selection = self.asset_selector.select(processed.segments, processed.style_config, self.database, self.embedding_service)` → SelectionResult
4. `clip_paths = self._prepare_clips(selection.segment_assets)` → list[Path]
5. `render_brief = self._build_render_brief(processed, clip_paths, brief)` → RenderBrief
6. `render_result = self.stage1.render(render_brief)` → RenderResult
7. Build and return `Stage2RenderResult`

### Method: _prepare_clips()

```python
def _prepare_clips(
    self,
    segment_assets_list: list[SegmentAssets],
) -> list[Path]:
```

For each `SegmentAssets`:
1. Validate: empty `assets` list → `ValueError`
2. Collect clip paths from `segment.assets` in order
3. If `needs_trimming` is True:
   - Validate: any asset with `duration_seconds is None` → `ValueError`
   - `overshoot = total_duration - segment.target_duration`
   - Drop trailing clips while `overshoot >= last_clip.duration_seconds`
   - Trim the last clip by remaining `overshoot` from the end using ffmpeg
   - Guard: `trimmed_dur <= 0` → `ValueError` (overshoot exceeds remaining clip)
   - Trimmed clips are saved to a temp directory
4. Untrimmed clips are referenced directly from `scenes/` (no copy)

Returns a flat list of clip paths in segment order (hook → body → cta).

**Known limitation:** When transitions are enabled, each transition overlaps adjacent clips
by `transition_duration` seconds, so the rendered duration is shorter than the sum of clip
durations. The trimming logic does not compensate for this — the resulting video may be
slightly shorter than target. This is acceptable because the durations are approximate anyway
(LLM-estimated segment timings, variable TTS pacing). Future iteration could add
`transition_duration * (n_clips - 1)` to the target before trimming.

**Trimming command:**
```bash
ffmpeg -i input.mp4 -t {trimmed_duration} -c copy output.mp4
```
Uses `-c copy` (no re-encode) since scene clips are already normalized during ingestion (1080x1920, 30fps, libx264, aac).

### Method: _build_render_brief()

```python
def _build_render_brief(
    self,
    processed: ProcessedBrief,
    clip_paths: list[Path],
    brief: CreativeBrief,
) -> RenderBrief:
```

Constructs:
```python
RenderBrief(
    script_text=processed.full_script,
    clip_paths=clip_paths,
    voice_id=brief.voice_id,
    caption_style=CAPTION_PRESETS[brief.caption_style],
    resolution=(processed.platform_specs.width, processed.platform_specs.height),
    transition=TransitionEffect(
        name=TransitionType(brief.transition.lower()),
        duration=brief.transition_duration,
    ) if brief.transition else None,
    output_path=brief.output_path,
)
```

`TransitionType(value)` uses value-based enum lookup (lowercase strings), consistent with
the existing CLI's `resolve_transition()` pattern. Invalid names raise `ValueError`.

### Method: _build_result()

```python
def _build_result(
    self,
    render_result: RenderResult,
    processed: ProcessedBrief,
    selection: SelectionResult,
    elapsed: float,
) -> Stage2RenderResult:
```

Assembles the final result:
- `brief_processing_cost` from `processed.processing_cost`
- `voiceover_cost` from `render_result.voiceover_cost`
- `total_cost = brief_processing_cost + voiceover_cost`
- `selected_assets`: iterate all `SegmentAssets`, collect `SelectedAssetInfo(asset_id=str(asset.id), source_video_id=str(asset.source_video_id), filename=asset.filename)` for each asset
- `style_coherence_score` from `selection.style_coherence_score`
- `segment_breakdown`: one `SegmentBreakdown` per `SegmentAssets`

## CLI Changes

### `generate` command

```bash
python -m src.cli generate \
  --hook "Stop scrolling!" \
  --body "Our app saves you 2 hours a day" \
  --cta "Download now — link in bio" \
  --direction "energetic, bright colors, fast cuts" \
  --platform meta \
  --style-consistency 0.4 \
  --anchor-mode first_clip \
  --transition dissolve \
  --transition-duration 0.5 \
  --duration 30 \
  --caption-style bold_white \
  --voice-id "21m00Tcm4TlvDq8ikWAM" \
  --output output/generated_ad.mp4
```

**Required args:** `--hook`, `--body`, `--cta`, `--direction`
**Optional args:** `--platform` (default "meta"), `--style-consistency` (default 0.4), `--anchor-mode` (default "first_clip"), `--transition`, `--transition-duration` (default 0.5), `--duration` (default 30), `--caption-style` (default "bold_white"), `--voice-id` (default from settings), `--output` (default "output/generated_ad.mp4")

Builds `CreativeBrief`, calls `Stage2Pipeline().render()`, prints summary:

```
=== Generated Ad ===
Output: output/generated_ad.mp4
Duration: 29.8s
Assets used: 7 (from 4 source videos)
Style coherence: 0.74 (good)

Segment breakdown:
  hook  — 3.2s, 1 clip, content=0.82, style=0.75
  body  — 22.1s, 5 clips, content=0.78, style=0.71
  cta   — 4.5s, 1 clip, content=0.80, style=0.73

Costs:
  Brief processing: $0.002
  Voiceover: $0.018
  Total: $0.020

Render time: 45.3s
```

### `assets stats` command

```bash
python -m src.cli assets stats
```

Uses `AssetIngestor.get_storage_stats()` (which already returns `originals_count`,
`scenes_count`, `originals_size`, `scenes_size`, `total_size`), `database.count()`, and
two new `AssetDatabase` methods:

- `count_source_videos() -> int` — `SELECT COUNT(*) FROM source_videos`
- `list_tags_with_counts() -> list[tuple[str, int]]` — unnest tags, GROUP BY, ORDER BY count DESC

```
=== Asset Library Stats ===
Source videos: 24
Scene clips: 187
Avg scenes per source: 7.8
Storage: 2.3 GB (originals: 1.8 GB, scenes: 512 MB)
Top tags: lifestyle (42), product (38), nature (29), urban (25), tech (18)
```

Note: `get_storage_stats()` is called on `AssetIngestor` which requires DB and embedding service,
but the method itself only uses disk I/O. For the CLI command, we instantiate
`AssetIngestor(database, EmbeddingService(), settings.assets_dir)` — the embedding service
is lazy-loaded (SigLIP model not loaded until first embed call), so this is cheap.

## Error Handling

- Invalid `caption_style` or `transition` → `ValueError` at start of `render()`, before any LLM/embedding calls (fail fast, don't waste API budget)
- Invalid `transition_duration` (outside 0.1–2.0) with transition set → `ValueError` from `CreativeBrief.__post_init__`
- Empty database (no assets) → `ValueError("No assets in database. Run 'ingest' first.")` before LLM calls
- BriefProcessor LLM failure → propagate OpenAI error with context message
- AssetSelector finds no matches → propagate its `ValueError`
- Empty `assets` list on a segment → `ValueError`
- Asset with `None` `duration_seconds` during trimming → `ValueError`
- Overshoot exceeds remaining clip duration (negative trimmed_dur) → `ValueError`
- Clip file missing from disk → `FileNotFoundError` with asset ID and expected path
- ffmpeg trim failure → `RuntimeError` with clip path and ffmpeg stderr
- `content_style_budget + duration_weight + variety_weight != 1.0` → propagated from AssetSelector
- `assets stats` on fresh install (no assets directory) → friendly message, not crash

No retries or fallbacks — fail clearly. CLI commands close DB connections via `pipeline.close()` / `database.close()` in `finally` blocks.

## Temp File Cleanup

Same pattern as Stage1Pipeline:
- Trimmed clips go in a temp directory (e.g., `tempfile.mkdtemp(prefix="stage2_")`)
- On success: temp directory deleted
- On failure: temp directory retained for debugging, path logged

## What This Does NOT Do

- **No background music** — only transition SFX if provided
- **No multi-variant generation** — single render per call
- **No iterative refinement** — one pass through the pipeline
- **No embedding caching** — SigLIP runs locally, DB queries use pgvector indexes
- **No progress callbacks** — synchronous execution

## Future Considerations (Not In Scope)

- **BriefProcessor prompt extraction** — Move LLM prompts from inline strings to separate files (e.g., `src/pipeline/prompts/`). Makes prompts version-trackable and editable without touching Python. Not blocking Stage2.
- **Background music selection** — Could add a music library with mood-based matching
- **A/B variant generation** — Multiple renders with different asset selections

## File Changes

- **Create:** `src/pipeline/stage2.py` — Stage2Pipeline, Stage2RenderResult, SegmentBreakdown
- **Modify:** `src/pipeline/brief_processor.py` — add `processing_cost` field to ProcessedBrief, track tokens in `_call_llm()`
- **Modify:** `src/pipeline/brief_processor.py` — add `transition`, `transition_duration`, `voice_id`, `caption_style`, `output_path` fields to CreativeBrief
- **Modify:** `src/assets/database.py` — add `count_source_videos()` and `list_tags_with_counts()` methods
- **Modify:** `src/pipeline/__init__.py` — export Stage2Pipeline, Stage2RenderResult, SegmentBreakdown, SelectedAssetInfo
- **Modify:** `src/cli.py` — add `generate` and `assets stats` subcommands
- **Create:** `tests/test_stage2.py`
- **Modify:** `tests/test_brief_processor.py` — add tests for processing_cost and new CreativeBrief fields

## Testing

All tests in `tests/test_stage2.py` and additions to `tests/test_brief_processor.py`. Mock all external deps (DB, EmbeddingService, OpenAI, ElevenLabs, ffmpeg).

**Constructor:**
1. Default constructor creates all deps from settings
2. Injected deps are used as-is

**_prepare_clips:**
3. No trimming needed — all segments fit within target
4. Trim last clip when needs_trimming=True
5. Overshoot exceeds last clip — drops it, trims new last
6. Multiple segments concatenated in correct order (hook → body → cta)

**_build_render_brief:**
7. Correct clip paths, script, resolution from platform_specs
8. Transition set when brief has transition
9. No transition when brief.transition is None

**render() integration (all deps mocked):**
10. Happy path — 3 segments, correct Stage2RenderResult structure
11. brief_processing_cost populated from ProcessedBrief
12. voiceover_cost populated from RenderResult
13. total_cost is sum of brief + voiceover
14. selected_assets contains correct asset_id, source_video_id, filename
15. style_coherence_score forwarded from SelectionResult
16. segment_breakdown — correct types, durations, scores
17. Empty database raises ValueError
18. Temp cleanup on success
19. Temp retained on failure

**CLI generate:**
20. Builds correct CreativeBrief from args
21. Prints summary with all fields

**CLI assets stats:**
22. Correct output format with counts, storage, tags

**BriefProcessor additions (in test_brief_processor.py):**
23. processing_cost populated from OpenAI usage response
24. processing_cost defaults to 0.0
25. _call_llm returns tuple[dict, float]
26. CreativeBrief transition field defaults to None
27. CreativeBrief transition_duration defaults to 0.5
28. CreativeBrief voice_id defaults to "default"
29. CreativeBrief caption_style defaults to "bold_white"
30. CreativeBrief output_path defaults to Path("output/final.mp4")

**Database additions (in test_database.py or test_stage2.py):**
31. count_source_videos returns correct count
32. list_tags_with_counts returns tag-count pairs sorted by count desc

**Exports:**
33. Stage2Pipeline, Stage2RenderResult, SegmentBreakdown, SelectedAssetInfo importable from src.pipeline
