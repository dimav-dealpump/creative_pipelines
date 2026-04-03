# Caption Re-editing After Video Generation

## Problem

After a video is fully rendered, the only way to change captions is to re-render the entire pipeline (TTS, composition, audio mixing, etc.). This wastes time when the user only wants to tweak caption style (font, color, size, position).

## Solution

Preserve the pre-caption intermediate video and word timestamps so captions can be re-burned with a different style without regenerating anything else. Add TTL-based cleanup to prevent stale intermediates from accumulating.

## Architecture

### Intermediate Storage

After the `mix_audio` step and before `burn_subtitles`, save the pre-caption video and metadata to a dedicated directory:

```
output/.intermediates/<render_id>/
  pre_caption.mp4      # video with full audio, no captions
  metadata.json        # word timestamps, original style, output path, created_at
```

- `render_id` format: `YYYYMMDD_HHMMSS_<4-char-random>` (e.g. `20260403_143022_a1b2`)
- `metadata.json` schema:
  ```json
  {
    "word_timestamps": [{"word": "Hello", "start_ms": 0, "end_ms": 450}, ...],
    "caption_style": {"font_name": "Montserrat Bold", "font_size": 58, ...},
    "output_path": "output/ad_20260403_143022.mp4",
    "created_at": "2026-04-03T14:30:22"
  }
  ```

### Pipeline Changes

#### `RenderResult` (stage1.py)

Add `intermediate_id: str | None` field — the render_id of the saved intermediate, so the UI can reference it later.

#### `Stage1Pipeline.render()` (stage1.py)

After `mix_audio` step, before `burn_subtitles`:
1. Generate a `render_id`
2. Create `output/.intermediates/<render_id>/`
3. Copy `_tmp_mixed.mp4` to `pre_caption.mp4` in that directory
4. Write `metadata.json` with word timestamps, caption style, output path, and current timestamp
5. Store `render_id` in `RenderResult`

The intermediate directory is NOT added to `tmp_files` — it persists beyond the render.

#### `Stage1Pipeline.reburn_captions()` (stage1.py) — NEW

```python
def reburn_captions(
    self,
    intermediate_id: str,
    caption_style: CaptionStyle,
    output_path: Path,
    intermediates_dir: Path = Path("output/.intermediates"),
) -> Path:
```

1. Load `metadata.json` from `intermediates_dir/<intermediate_id>/`
2. Deserialize word timestamps
3. Generate new `.ass` content via `CaptionGenerator.generate()`
4. Save `.ass` to a temp file
5. Call `VideoComposer.burn_subtitles(pre_caption.mp4, ass_file, output_path)`
6. Clean up temp `.ass` file
7. Return `output_path`

#### `cleanup_stale_intermediates()` (stage1.py) — NEW

```python
def cleanup_stale_intermediates(
    intermediates_dir: Path = Path("output/.intermediates"),
    max_age_hours: float = 6.0,
) -> int:
```

- Scan all subdirectories in `intermediates_dir`
- Read `metadata.json` → `created_at`
- Delete directories older than `max_age_hours`
- Return count of deleted directories
- Called at app startup and before each new render

#### `delete_intermediate()` (stage1.py) — NEW

```python
def delete_intermediate(
    intermediate_id: str,
    intermediates_dir: Path = Path("output/.intermediates"),
) -> None:
```

- Delete a specific intermediate directory (used on Approve/Reject/Start New)

### TTL Cleanup Strategy

**Session cleanup (eager):**
- Approve → delete intermediate for that render
- Reject → delete intermediate + final video
- Start New → delete intermediate

**Background sweep (safety net):**
- `cleanup_stale_intermediates(max_age_hours=6)` called at:
  - App startup (`app.py`)
  - Before each new `render()` call
- No background threads — opportunistic cleanup only

### UI Changes

#### Step 4 in generate.py

Add "Edit Captions" button alongside existing Approve/Reject/Start New buttons.

When clicked:
1. Expand a caption customization form (reused from Step 1)
2. Show "Apply Captions" button
3. On apply: call `runner.reburn_captions(intermediate_id, new_style)`
4. Refresh video player with re-burned video
5. Return to Step 4 approval flow

#### Caption form extraction

Extract the caption customization widgets (currently lines ~454-525 in `generate.py`) into a shared helper function that both Step 1 and Step 4 can call. This avoids code duplication.

#### PipelineRunner (pipeline_runner.py)

Add `reburn_captions()` wrapper method that:
1. Loads intermediate metadata
2. Calls `Stage1Pipeline.reburn_captions()`
3. Returns updated path

#### Session state

Store `intermediate_id` in session state after initial render so Step 4 can access it for re-editing.

### What This Does NOT Change

- TTS generation — unchanged
- Video composition — unchanged
- Audio mixing — unchanged
- CLI workflow — unchanged (no intermediates saved from CLI unless explicitly requested)
- Asset library — unchanged
- Caption text/word editing — out of scope, style changes only

## File Change Summary

| File | Change |
|------|--------|
| `src/pipeline/stage1.py` | Add intermediate saving in `render()`, new `reburn_captions()`, `cleanup_stale_intermediates()`, `delete_intermediate()` functions, update `RenderResult` |
| `src/ui/views/generate.py` | Extract caption form to shared helper, add "Edit Captions" flow in Step 4 |
| `src/ui/pipeline_runner.py` | Add `reburn_captions()` wrapper method |
| `src/ui/app.py` | Call `cleanup_stale_intermediates()` at startup |

Estimated: ~150-200 lines of new/modified code across 4 files.
