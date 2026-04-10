# Step 3: Close Button + Duration Match — Design Spec

**Date:** 2026-04-10  
**Status:** Draft

**Problem:** The replacement panel has no explicit close button (users must click the Replace button on the clip card again). When a user replaces a clip with a different-duration clip, the voiceover timing shifts — breaking the estimated per-clip voiceover mapping.

## Goals

1. Add an explicit Close (✕) button at the top of the replacement panel.
2. Allow replacing a clip while preserving the original clip's duration (via ffmpeg trim on render).

## Non-Goals

- Trimming from the middle or end of the clip (always trims from the start).
- Stretching short clips to match longer originals.
- Changing the segment-level trim logic that handles total segment duration.

---

## 1. Close Button

In `render_replacement_panel()` (src/ui/views/step3_helpers.py), add a header row with a Close button:

```python
col_header, col_close = st.columns([6, 1])
with col_header:
    st.markdown("**Replace clip**")
with col_close:
    if st.button("✕", key=f"close_panel_{segment_index}_{clip_index}"):
        st.session_state[f"replacing_seg{segment_index}"] = None
        st.rerun()
```

Clicking it clears the segment's `replacing_segX` session state key and reruns.

---

## 2. Duration Match

### Data Model

Add a new field to `SegmentAssets` in `src/pipeline/asset_selector.py`:

```python
clip_duration_overrides: list[float | None] = field(default_factory=list)
```

`clip_duration_overrides[i]` is the target duration (in seconds) for clip `i`. `None` means use the file's natural duration.

The list is populated lazily — when a replacement is made with a duration override, the method ensures `clip_duration_overrides` is the same length as `assets` and sets index `clip_index` to the override.

### Pipeline Runner

**`replace_clip_in_selection()`** — add optional `duration_override: float | None = None` parameter:

```python
def replace_clip_in_selection(
    self,
    selection: SelectionResult,
    segment_index: int,
    clip_index: int,
    new_asset: AssetRecord,
    query_embeddings: list[np.ndarray],
    style_anchor: np.ndarray | None,
    duration_override: float | None = None,
) -> SelectionResult:
```

Inside, after swapping the asset, ensure `sa.clip_duration_overrides` has the correct length (pad with `None` for existing clips, append `None` for any that weren't set) and write the override at `clip_index`. Use the override duration (if set) when recomputing `sa.total_duration`.

**`_prepare_clips()`** — update to respect per-clip duration overrides. For each asset in a segment, check if `sa.clip_duration_overrides[i]` is set. If so, trim the clip via ffmpeg to that duration. The existing "trim last clip to fit total segment duration" logic still applies on top (after per-clip overrides).

Implementation: when an override is set, always trim via ffmpeg to a temp file (like the existing last-clip trim logic does). Trim from `0` to `override_duration`. The trimmed temp file is what goes into `all_clips`.

### UI: Dual "Use This" Buttons

In `render_replacement_panel()`, both the Alternatives tab and the Search tab show each candidate with:

- **"Use This (match 3.2s)"** — only shown if the candidate's duration >= original clip duration. Passes `duration_override=<original_duration>` to `_do_replacement()`.
- **"Use This (full X.Xs)"** — always shown. Passes `duration_override=None`.

If the candidate is shorter than the original, only the "full" button is shown.

**`_do_replacement()`** signature — add `duration_override: float | None = None` parameter, forward to `replace_clip_in_selection()`.

The original clip's duration is captured from `sa.assets[clip_index].duration_seconds` at the time the replacement panel is rendered. Note: if duration was already overridden previously, we compare against the override, not the file's natural duration — the "original" we want to match is the currently-selected duration.

---

## 3. Files Changed

| File | Change |
|------|--------|
| `src/pipeline/asset_selector.py` | Add `clip_duration_overrides` to `SegmentAssets` |
| `src/ui/pipeline_runner.py` | `_prepare_clips` trims per-clip when override set; `replace_clip_in_selection` takes `duration_override` |
| `src/ui/views/step3_helpers.py` | Close button, dual "Use This" buttons, pass duration override |
| `tests/test_pipeline_runner.py` | Test `_prepare_clips` with `clip_duration_overrides` |
| `tests/test_asset_selector.py` | Test `SegmentAssets.clip_duration_overrides` defaults to empty list |

## 4. Testing

1. **Unit: SegmentAssets defaults** — new field defaults to empty list, existing tests unaffected.
2. **Unit: _prepare_clips with override** — pass a SegmentAssets with `clip_duration_overrides=[None, 2.0, None]`, verify the second clip gets trimmed via ffmpeg.
3. **Manual: Close button** — open replacement panel, click ✕, verify panel closes.
4. **Manual: Duration match** — replace a 3s clip with a 5s candidate using "match 3.0s" button, render, verify output has the new clip at 3s.
