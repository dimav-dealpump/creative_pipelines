# Streamlit UI for Creative Pipeline

## Goal

Add a Streamlit web interface that exposes the full creative pipeline (ad generation + asset library management) with human-in-the-loop review between pipeline stages.

## Context

The pipeline currently runs via CLI (`src/cli.py`). Stage2Pipeline executes end-to-end without pause: brief processing → asset selection → rendering. Users cannot review or edit intermediate results (segments, search queries, selected clips) before the final render.

The UI introduces checkpoints between stages, letting users review and edit segment text, search queries, and re-run asset selection before committing to a render.

## Architecture

### Separation principle

The UI module (`src/ui/`) orchestrates the same pipeline building blocks (BriefProcessor, AssetSelector, Stage1Pipeline) independently — it does **not** import or call `Stage2Pipeline`. This keeps the UI decoupled: the CLI path remains untouched, and UI-specific flow (multi-step wizard, session state, editable segments) lives entirely in `src/ui/`.

### Orchestration layer

`src/ui/pipeline_runner.py` is a thin wrapper that:
- Instantiates and manages pipeline components (database, embedding service, brief processor, asset selector, stage1, asset ingestor)
- Exposes methods for each pipeline step and asset library operations
- Handles resource lifecycle (DB connections via `st.cache_resource` with destructor for cleanup)
- Exposes read-only accessors for UI option lists (caption presets, transition types) so pages never import pipeline internals

The Streamlit pages call `PipelineRunner` methods — they never import pipeline internals directly.

### Session state

`src/ui/state.py` provides typed helpers for Streamlit session state. Intermediate results (ProcessedBrief, SelectionResult) are stored in session state between steps.

## File Structure

```
src/ui/
  __init__.py           — (already exists, empty)
  app.py                — Streamlit entry point, page config, sidebar, page routing
  pages/
    __init__.py
    generate.py         — Generate Ad page (4-step wizard)
    library.py          — Asset Library page (clips, sources, upload)
  pipeline_runner.py    — Thin orchestration layer
  state.py              — Session state init, reset, typed getters/setters
```

## Page 1: Generate Ad

### Sidebar — Pipeline Settings

| Control | Type | Default | Options/Range |
|---------|------|---------|---------------|
| Platform | selectbox | `meta` | meta, tiktok, youtube_shorts |
| Caption style | selectbox | `bold_white` | Keys from `CAPTION_PRESETS` |
| Voice | selectbox | `Test Voice` | Single option: name="Test Voice", id=`8PPRuSWFeWFHOif8A4dJ` |
| Target duration | slider | 30 | 15–60 seconds |
| Style consistency | slider | 0.4 | 0.0–1.0, step 0.05 |
| Anchor mode | selectbox | `first_clip` | first_clip, reference_clip, average |
| Reference path | text_input | (empty) | Shown only when anchor mode = reference_clip |
| Tags | text_input | (empty) | Comma-separated, optional |
| Transition | selectbox | `None` | None + all `TransitionType` values |
| Transition duration | slider | 0.5 | 0.1–2.0s, step 0.1. Shown only when transition != None |

### Main area — 4-step wizard

Steps are tracked via `st.session_state["wizard_step"]` (1–4). Each step renders conditionally. "Back" buttons allow returning to previous steps (resetting downstream state). Buttons are disabled during long operations to prevent double-clicks.

**Back-button state reset rules:**
- Back to step 1: clears `processed_brief`, `edited_segments`, `selection_result`, `render_result`
- Back to step 2: clears `selection_result`, `render_result`
- Back to step 3: clears `render_result`

**Error handling:** All pipeline calls are wrapped in try/except. Errors are displayed via `st.error(str(e))`. The wizard step does NOT advance on failure.

**Empty library guard:** Before step 2 (asset selection), check `database.count() == 0`. If empty, show `st.warning` directing user to the Asset Library page.

#### Step 1: Brief Input

- Radio toggle: "Structured" (default) / "Free-form"
- **Structured mode:**
  - Hook text — `st.text_input`, placeholder: "Grab attention in 3 seconds"
  - Body text — `st.text_area`, placeholder: "Main message, benefits, proof points"
  - CTA text — `st.text_input`, placeholder: "Shop now / Learn more / Download"
  - Creative direction — `st.text_area`, placeholder: "e.g. Warm tones, fast cuts, lifestyle feel"
- **Free-form mode:**
  - Single text area → maps to `CreativeBrief.brief_text`
  - Creative direction — same text area as structured mode
- "Process Brief" button → calls `PipelineRunner.process_brief()`
- On success: advance to step 2

#### Step 2: Review & Edit Segments

- For each segment in `ProcessedBrief.segments`, render an `st.expander`:
  - Segment type badge (hook / body / cta)
  - Voiceover text — `st.text_area` (editable)
  - Visual search queries — `st.text_area`, one query per line (editable)
  - Target duration — `st.number_input` (editable)
  - Visual style hint — `st.text_input` (editable)
- Full script preview (read-only, concatenated from segment texts)
- "Select Assets" button → builds updated segments from edited fields, validates (non-empty text, positive duration, at least one search query), calls `PipelineRunner.select_assets()`
- "Back to Brief" button → return to step 1
- On success: advance to step 3

#### Step 3: Review Assets & Render

- Per-segment expander showing selected clips:
  - Table with columns: filename, duration (s), content score, style score, source video
  - Segment summary: total duration, clip count
- Style coherence score with color:
  - Green (`st.success`): > 0.7
  - Yellow (`st.warning`): 0.5–0.7
  - Red (`st.error`): < 0.5
- Re-selection controls:
  - Style consistency slider (mirrors sidebar, for quick adjustment)
  - Tags text input (mirrors sidebar)
  - "Re-select Assets" button → re-runs asset selection with updated params
- "Render Video" button → calls `PipelineRunner.prepare_and_render()`
- "Back to Segments" button → return to step 2
- On success: advance to step 4

#### Step 4: Results

- Video player: `st.video(output_path)`
- Segment breakdown table: type, duration, clip count, avg content score, avg style score
- Download button: `st.download_button` for the rendered video file
- Approve / Reject buttons: log the action via `logger.info` (placeholder for future workflow)
- "Start New" button → reset session state, return to step 1

### Progress indication

During long operations (brief processing, asset selection, rendering), use `st.status` or `st.spinner` with step labels:
- "Processing brief..."
- "Embedding search queries..."
- "Selecting assets..."
- "Composing video..."
- "Generating voiceover..."
- "Burning captions..."
- "Finalizing..."

## Page 2: Asset Library

### Two tabs via `st.tabs`: "Scene Clips" and "Source Videos"

#### Scene Clips tab

- **Search section:**
  - Text query input for semantic search
  - Tags filter (text input, comma-separated)
  - "Search" button → calls `PipelineRunner.search_assets()`
- **Results:**
  - Paginated list using `st.expander` per clip
  - Each expander header: `{filename} — {duration:.1f}s — [{tags}]`
  - Expanded content: scene_type, source video name, start/end timestamps, full tag list
  - If searched: content score shown in header
- **Default view** (no search): paginated list of all assets via `PipelineRunner.list_assets()`
- **Pagination:** "Previous" / "Next" buttons, page size ~20

#### Source Videos tab

- List of all source videos via `PipelineRunner.list_source_videos()`
- Each as `st.expander`: `{filename} — {duration:.0f}s — {scene_count} scenes — ingested {date}`
- Expanded content:
  - Child scene clips list (filename, duration)
  - "Re-ingest" section: threshold slider (10–50, default 27) + "Re-ingest" button

#### Upload section (below tabs)

- `st.subheader("Upload Assets")`
- **Single video:** `st.file_uploader` (video types) + optional scene_type + tags inputs + "Ingest" button → saves to temp, calls `PipelineRunner.ingest_file()`
- **Directory:** `st.text_input` for path + "Ingest Directory" button → calls `PipelineRunner.ingest_directory()`
- **Pre-cut clips:** `st.file_uploader` (multiple files) + optional tags + "Ingest Clips" button → calls `PipelineRunner.ingest_precut_clips()`

#### Storage stats

- `st.metric` widgets at bottom: Originals size (GB), Scenes size (GB), Total (GB)
- Loaded from `PipelineRunner.get_storage_stats()`

## pipeline_runner.py — Interface

```python
class PipelineRunner:
    """Thin orchestration layer for the Streamlit UI.

    Reuses clip preparation and render brief construction logic from
    Stage2Pipeline (extracted as private methods or reimplemented).
    The prepare_and_render method handles: clip trimming via ffmpeg,
    temp directory management, transition/caption resolution, and
    Stage1Pipeline.render() invocation — mirroring Stage2Pipeline._prepare_clips
    and _build_render_brief.

    Output paths are auto-generated as output/ad_{timestamp}.mp4 to prevent
    overwriting between runs.
    """

    def __init__(self) -> None:
        # Lazy-init: database, embedding_service, brief_processor,
        # asset_selector, stage1, asset_ingestor

    def close(self) -> None: ...

    # --- Generate Ad steps ---
    def process_brief(self, brief: CreativeBrief) -> ProcessedBrief: ...
    def select_assets(
        self, segments: list[ScriptSegment], style_config: StyleConfig,
    ) -> SelectionResult: ...
    def prepare_and_render(
        self, processed: ProcessedBrief, selection: SelectionResult, brief: CreativeBrief,
    ) -> RenderResult: ...

    # --- Asset Library ---
    def search_assets(self, query: str, tags: list[str] | None, limit: int = 20) -> list[AssetRecord]: ...
    def list_assets(self, page: int, page_size: int = 20) -> list[AssetRecord]: ...
    def list_source_videos(self) -> list[SourceVideoRecord]: ...
    def get_scenes_for_source(self, source_id: UUID) -> list[AssetRecord]: ...
    def ingest_file(self, video_path: Path, scene_type: str, tags: list[str], source: str, threshold: float) -> IngestResult: ...
    def ingest_directory(self, dir_path: Path, scene_type: str, tags: list[str], source: str, threshold: float) -> list[IngestResult]: ...
    def ingest_precut_clips(self, dir_path: Path, tags: list[str], source: str) -> list[UUID]: ...
    def reingest_source(self, source_id: UUID, threshold: float) -> IngestResult: ...
    def get_storage_stats(self) -> dict: ...

    # --- UI option lists ---
    def get_caption_presets(self) -> list[str]: ...
    def get_transition_types(self) -> list[str]: ...
    def get_voice_options(self) -> dict[str, str]: ...
    def asset_count(self) -> int: ...
```

**Note:** `list_assets` (paginated) and `list_source_videos` require new `AssetDatabase` methods — these will be added as part of this work.

**Note:** `ingest_precut_clips` takes a directory path (matching the existing `AssetIngestor.ingest_precut_clips` API). For the file uploader UI, uploaded files are saved to a temp directory first, then the temp directory path is passed.

## state.py — Session State Keys

| Key | Type | Description |
|-----|------|-------------|
| `wizard_step` | int | Current step (1–4) |
| `creative_brief` | CreativeBrief ∣ None | Frozen at step 1 (sidebar values captured at "Process Brief" click) |
| `processed_brief` | ProcessedBrief ∣ None | Output of step 1 |
| `edited_segments` | list[dict] ∣ None | User-edited segment data from step 2 |
| `selection_result` | SelectionResult ∣ None | Output of step 2 |
| `render_result` | RenderResult ∣ None | Output of step 3 |
| `pipeline_runner` | PipelineRunner ∣ None | Singleton instance |
| `running` | bool | True while a pipeline operation is in progress (disables buttons) |
| `lib_clips_page` | int | Current page for Scene Clips pagination |
| `lib_search_query` | str | Current search query for Scene Clips |
| `lib_search_tags` | str | Current tag filter for Scene Clips |

## Dependencies

- Add `streamlit>=1.30.0` to `pyproject.toml` under `[tool.poetry.dependencies]`
- Add Makefile target: `make ui` → `poetry run streamlit run src/ui/app.py`

## Voice Configuration

Single hardcoded voice for now:

```python
VOICE_OPTIONS = {
    "Test Voice": "8PPRuSWFeWFHOif8A4dJ",
}
```

Dropdown shows names, selected name maps to ElevenLabs voice ID.

## Out of scope

- **Cost display:** Hidden for now, can be added later.
- **Real-time render progress:** Streamlit cannot stream subprocess progress natively. Use `st.spinner`/`st.status` with step labels, not a true progress bar.
- **Authentication / multi-user:** Single-user local app.
- **Thumbnail generation:** Clip previews in asset library show metadata only, no thumbnail extraction.
- **Video preview in asset library:** Would require serving video files through Streamlit, deferred.
- **Delete source video:** CLI has `delete_source_video` with cascade; can be added to UI later.
- **Recursive directory ingest toggle:** CLI supports `--recursive`; UI uses flat directory for v1.
- **Search result scores:** `search_by_content` does not return similarity scores. Content score display in search results is deferred — will require extending the DB method later.
- **Large file upload:** Streamlit default upload limit is 200MB. For larger files, use the directory path input. `server.maxUploadSize` can be configured in `.streamlit/config.toml` if needed.
