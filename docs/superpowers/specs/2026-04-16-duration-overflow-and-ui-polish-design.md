# Duration Overflow Fix & UI Polish

**Date:** 2026-04-16
**Status:** Approved

## Overview

Five related changes addressing a critical duration/freeze-frame bug and three UI improvements to the Streamlit app.

---

## 1. Duration-Aware Video Budget

### Problem

Target duration = 30s, but TTS produces ~42s of voiceover. Asset selection budgets clips for only 30s of video. The composer pads the remaining ~12s with a freeze-frame (`tpad=stop_mode=clone` at `src/video/composer.py:262-275`), resulting in a visually broken output.

### Fix

After TTS completes (both fast and aligned paths), compute `actual_vo_total = sum(segment.audio_duration)`. If `actual_vo_total > target_duration`, rebind the pipeline's working duration to `actual_vo_total` and rebuild per-segment video budgets from each segment's **measured TTS duration** (not the original plan's `target_duration`).

Asset selection then runs against real budgets and pulls enough clips naturally.

### Location

New step between TTS and asset selection in `pipeline_runner.py` (around segment-budget allocation at lines ~893-901). Both `run_fast_*` and `run_aligned_selection` paths go through it — shared helper, no duplication.

### Fallback

If a segment's chosen clips still can't cover its VO length, composer's existing `tpad=stop_mode=clone` stays as-is, **but** the runner emits a structured warning (segment index, shortfall in seconds) which the UI surfaces on the Results page as a yellow callout:

> "Segment N was padded by Xs — consider adding more library material."

### Testing

- Unit test for the reallocation helper (VO > target, VO < target, VO == target).
- Integration test with a fixture brief where VO overshoots, asserting no segment hits the padding path.

---

## 2. Aligned-Mode Toggle in Main Screen

### Problem

Quality tier selector is buried in the sidebar (`app.py:131-151`). Needs to be front and center.

### Fix

Move the toggle to the **top of Step 1 (Brief Input page)** as a prominent segmented control or horizontal radio, placed above the brief textarea. Show the cost/speed estimate inline beneath the toggle (reuse existing info box content). Remove the sidebar entry entirely — one canonical location.

### Location

`src/ui/generate.py` (Step 1 rendering code). Session state key stays the same so downstream code is unaffected.

### Edge Case

If the user switches tiers mid-session (already past Step 1), the change only takes effect on the next generation run — no retroactive reprocessing. Show a note near the toggle when past Step 1.

---

## 3. Progress Updates During Aligned Mode

### Problem

Aligned selection shows only `st.spinner("Selecting assets...")` — minutes of silence on longer briefs.

### Fix

Add a lightweight callback protocol to the aligned runner:

```python
def on_progress(stage: str, detail: str | None) -> None: ...
```

Stages emitted:
1. "Retrieving shot plan"
2. "Filtering candidates" → per-segment: "Segment 3/7: filtering candidates"
3. "Scoring candidates" → per-segment: "Segment 3/7: scoring 42 candidates"
4. "Selecting final assets" → per-segment: "Segment 3/7: selecting"
5. "Complete"

### UI Wiring

Replace the single `st.spinner` at `generate.py:861` with `st.status("Running aligned selection...", expanded=True)`. Callback writes sub-steps via `status.update(label=...)` and `status.write(detail)` — same pattern as the render block at `generate.py:1154`.

### Runner Change

`run_aligned_selection()` gets an optional `progress_callback: Callable[[str, str | None], None] = None` parameter. Default `None` = no-op. Called synchronously at each stage boundary.

### Testing

Unit test that runs aligned selection with a mock callback, asserts all 5 stages fire in order and per-segment detail includes the segment index.

---

## 4. Music Re-Edit on Results Page

### Problem

Step 4 lets you re-edit captions but not music.

### Fix

Add an "Edit Music" button on the Results page (Step 4) alongside the existing "Edit Captions" button. Clicking it expands a form with **full parity** to Step 1's music controls:

- Track selection (None / Random / specific tracks)
- Volume, duck, loop, fade, trim start/end

On submit, re-mux the new audio track over the current rendered video — no re-render of visuals, no new TTS.

### Location

`src/ui/generate.py` — new section near lines 1278-1324 (where caption editing lives). Extract shared widget helper from Step 1's music form (`generate.py:510-570`) so both steps use identical controls.

### Re-mux Path

Composer's mux stage only (ffmpeg re-mux: existing video stream + new music mix → output). Fast operation, no full re-encode of video.

### Sequential Independence

"Edit Music" and "Edit Captions" are independent buttons. Each operates on the current output file. If the user edits music then edits captions (or vice versa), each runs its own stage on the latest file. No conflict resolution needed.

### State

Current music settings stored in `st.session_state`, pre-filled with last applied values (initially from Step 1 choices).

### Testing

Integration test: render a video with music A, invoke music re-edit with music B, assert output file's audio stream changed and video stream is identical (ffprobe check).

---

## 5. Freeze-Frame Warning (part of item 1)

When the fallback padding fires, surface a yellow callout on the Results page with segment index and shortfall duration. Additive, no behavior change.

---

## Scope Boundaries

**Explicitly out of scope:**
- VO/script shortening to hit target (separate spec)
- Loosening tag filters when inventory is thin
- Any change to TTS generation or script writing stages
- Refactoring existing caption re-edit code (touch only if needed for music parity)

## Implementation Order

1 → 3 → 2 → 4 → 5

Duration fix first (quality bug), progress callback next (same runner code), UI changes last.
