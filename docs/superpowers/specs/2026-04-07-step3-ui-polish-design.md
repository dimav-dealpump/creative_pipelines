# Step 3 UI Polish — Design Spec

**Date:** 2026-04-07  
**Status:** Implemented

**Problem:** Video previews are too large, the replacement panel appears below the clip (losing context), and there's no indication of what voiceover text or search queries each segment's clips should match.

## Goals

1. Smaller video players in clip cards.
2. Replacement panel opens to the right of the clip, not below.
3. Show segment voiceover text and search queries above clips.

## Non-Goals

- Changing replacement logic, scoring, or transition behavior.
- Any backend changes.

---

## Changes (all in `src/ui/views/step3_helpers.py`)

### 1. Smaller Videos

Change `render_clip_card` column ratio from `[1, 2]` to `[1, 3]`.

### 2. Replacement Panel on the Right

In `render_segment_clips()`, when a clip is being replaced, render the clip card and replacement panel side by side using `st.columns([1, 2, 3])`:
- Column 1: video
- Column 2: metadata + Replace button
- Column 3: replacement panel (Alternatives/Search tabs)

When not replacing, use the normal `[1, 3]` layout.

### 3. Voiceover Text + Search Queries

In `render_segment_clips()`, before the clip loop, show:
- `st.markdown(f"**Voiceover:** {sa.segment.segment_text}")` — italic, the text that will be spoken
- `st.caption(f"Search queries: {', '.join(sa.segment.visual_search_queries)}")` — what the selector searched for

---

## Files Changed

| File | Change |
|------|--------|
| `src/ui/views/step3_helpers.py` | Smaller video columns, side-by-side replacement, segment context text |

## Testing

Manual only — verify in Streamlit that videos are smaller, replacement panel appears on right, and segment text/queries are visible.
