# Max Scene Duration Limit — Design Spec

**Date:** 2026-04-06  
**Status:** Implemented

**Problem:** Scene clips from PySceneDetect can be arbitrarily long (10s, 30s+). Long clips hurt ad quality — they don't fit segment durations well, force excessive trimming, and waste screen time on a single shot.

## Goals

1. During ingest, sub-split any scene longer than `max_scene_duration` (default 5s) into equal chunks.
2. During asset selection, exclude clips longer than `max_asset_duration` (default 5s) from candidates.
3. Both limits are configurable via CLI arguments.

## Non-Goals

- Streamlit UI changes.
- Changing PySceneDetect detection logic itself.

---

## Ingest: Sub-Split Long Scenes

### `_enforce_max_duration()`

New module-level helper in `ingest.py`:

```python
def _enforce_max_duration(
    scenes: list[tuple[float, float]],
    max_duration: float,
) -> list[tuple[float, float]]:
    """Split any scene longer than max_duration into equal chunks <= max_duration."""
    result = []
    for start, end in scenes:
        duration = end - start
        if duration <= max_duration:
            result.append((start, end))
        else:
            num_chunks = math.ceil(duration / max_duration)
            chunk_dur = duration / num_chunks
            for i in range(num_chunks):
                chunk_start = start + i * chunk_dur
                chunk_end = start + (i + 1) * chunk_dur
                result.append((chunk_start, min(chunk_end, end)))
    return result
```

Called after `_detect_scenes()` in all three ingest paths. When `max_scene_duration` is `None` or `0`, skip enforcement.

### Parameter Flow

`max_scene_duration: float = 5.0` added to:
- `ingest_file()`
- `_process_drive_download()`
- `ingest_from_drive()` (passes through)
- `ingest_precut_clips()` — applied to the single-clip duration; if clip > max, sub-split
- `ingest_directory()` (passes through via `**kwargs`)
- `ingest_drive_folder()` (passes through via `**kwargs`)
- `backfill_keyframes()` — not affected (doesn't re-split)

### CLI

All ingest commands get `--max-scene-duration` (float, default 5.0):
- `ingest`
- `ingest-directory`
- `ingest-precut`
- `drive ingest`
- `drive ingest-folder`

---

## Asset Selection: Duration Filter

### `AssetSelector.__init__()` change

Add `max_asset_duration: float = 5.0` parameter. Pass as `max_duration` filter in `_fetch_candidates()`:

```python
filters = {"tags": tags} if tags else {}
if self.max_asset_duration > 0:
    filters["max_duration"] = self.max_asset_duration
```

The `search_by_content()` method in `database.py` already supports `max_duration` filter — no DB changes needed.

### CLI / Pipeline Integration

The `generate` command gets `--max-asset-duration` (float, default 5.0). Passed to `AssetSelector` constructor.

For the Streamlit UI path (`pipeline_runner.py`), `AssetSelector()` is constructed with defaults — the 5.0 default applies automatically. No UI changes needed.

---

## Files Changed

| File | Change |
|------|--------|
| `src/assets/ingest.py` | Add `_enforce_max_duration()`, add `max_scene_duration` param to ingest methods |
| `src/pipeline/asset_selector.py` | Add `max_asset_duration` to `__init__`, pass to `_fetch_candidates` filters |
| `src/cli.py` | Add `--max-scene-duration` to ingest commands, `--max-asset-duration` to generate |
| `tests/test_asset_selector.py` | Test duration filtering |

---

## Testing

1. **Unit test for `_enforce_max_duration()`** — scenes under limit pass through, scenes over limit get split into equal chunks, edge case: exactly at limit.
2. **Unit test for `AssetSelector` duration filtering** — mock database returns only assets under max duration.
