# Step 3 Upgrade: Scene Preview, Replacement & Per-Clip Transitions — Design Spec

**Date:** 2026-04-07  
**Status:** Draft

**Problem:** Step 3 (Review Assets) shows selected clips as a text table with no video preview. Users can't see what was selected, can't swap individual clips, and can only set transitions between segments (hook/body/CTA) — not between individual clips within a segment.

## Goals

1. Show small inline video players for each selected clip in Step 3.
2. Allow replacing any individual clip with an alternative (pre-scored runner-ups or custom search).
3. Recalculate scores immediately when a clip is swapped.
4. Allow per-clip transitions between every clip boundary (collapsed by default, expandable).

## Non-Goals

- Changing the asset selection algorithm itself.
- Drag-and-drop reordering of clips.
- Changing Step 1, 2, or 4.

---

## 1. Clip Display

Replace the current `st.table(rows)` per segment with a vertical list of clip cards.

Each clip card uses `st.columns([1, 2])`:

| Left column (~200px) | Right column |
|---|---|
| `st.video(asset.file_path)` | **Filename**, Duration, Content Score, Style Score |
| | "Replace" button |

Video players are small — the left column is narrow (ratio 1:2).

---

## 2. Clip Replacement

### 2a. Runner-Up Alternatives

The `AssetSelector` needs to return runner-up candidates alongside the selected clips. During `_fill_duration()`, the `scored` list already contains all candidates sorted by score. After picking the selected clips, capture the next N unpicked candidates as alternatives.

**Data model change** — add to `SegmentAssets`:

```python
@dataclass
class SegmentAssets:
    # ... existing fields ...
    alternatives: list[list[AssetRecord]] = field(default_factory=list)
    per_alternative_content_scores: list[list[float]] = field(default_factory=list)
    per_alternative_style_scores: list[list[float]] = field(default_factory=list)
```

`alternatives[i]` is the list of runner-up candidates for slot `i` (the i-th picked clip). Up to 5 alternatives per slot (fewer if not enough candidates available).

### 2b. Replacement UI

Clicking "Replace" on clip `i` expands a panel below the clip with two tabs:

**Tab "Alternatives"** — Shows `alternatives[i]` as small video + score + "Use This" button. Pre-computed, no API calls needed.

**Tab "Search"** — Text input + search button. Uses `PipelineRunner.search_assets_with_scores()`. Results shown as small video + score + "Use This" button.

### 2c. Score Recalculation on Swap

When user picks a replacement:

1. Swap `segment_assets[seg_idx].assets[clip_idx]` with the new asset.
2. Recalculate content/style scores for the new clip using `keyframe_content_score()` / `keyframe_style_score()` with the segment's query embeddings and style anchor.
3. Update `per_asset_content_scores[clip_idx]` and `per_asset_style_scores[clip_idx]`.
4. Recalculate `avg_content_score`, `avg_style_score` for the segment.
5. Recalculate `style_coherence_score` for the overall selection.
6. Store updated `SelectionResult` in session state and rerun.

This needs access to the query embeddings and style anchor from the selection. Store them in session state during the initial selection so they're available for recalculation.

**New method in `PipelineRunner`:**

```python
def replace_clip_in_selection(
    self,
    selection: SelectionResult,
    segment_index: int,
    clip_index: int,
    new_asset: AssetRecord,
    query_embeddings: list[np.ndarray],
    style_anchor: np.ndarray | None,
) -> SelectionResult:
```

This method performs the swap and score recalculation, returning an updated `SelectionResult`.

**Storing selection context:** Add `selection_context` to session state during `select_assets()`:

```python
{
    "query_embeddings": list[list[np.ndarray]],  # per segment
    "style_anchor": np.ndarray | None,
}
```

---

## 3. Per-Clip Transitions

### Current State

Transitions are set between segments via `transition_overrides` in `CreativeBrief`:
```python
transition_overrides: list[dict] | None  # [{"index": seg_boundary_idx, "transition": name}]
```

`build_transitions_list()` creates one `TransitionEffect` per clip boundary (N-1 for N total clips), using the default transition for all, then applying segment-boundary overrides.

### New: Per-Clip Transition Overrides

Add `clip_transition_overrides` to `CreativeBrief`:

```python
clip_transition_overrides: list[dict] | None = None
# [{"clip_index": int, "transition": str}]
```

These map directly to clip boundary indices (0 = between clip 0 and clip 1 across all segments). Applied after segment-boundary overrides in `build_transitions_list()`.

### UI

Within each segment expander, between each pair of clips, show a collapsed transition row:

- **Default state:** Single line showing the transition name + small GIF thumbnail. 
- **"Customize transitions" toggle** at the segment level: when enabled, reveals full `_render_transition_selector()` for each clip-to-clip boundary within that segment.

Between-segment transitions remain as they are (already rendered between segment expanders).

### Mapping

To calculate the global clip boundary index for a clip within a segment: sum clip counts of all preceding segments + local clip index within segment.

---

## 4. Files Changed

| File | Change |
|------|--------|
| `src/pipeline/asset_selector.py` | Add `alternatives`, `per_alternative_content_scores`, `per_alternative_style_scores` to `SegmentAssets`. Update `_fill_duration()` to capture runner-ups. |
| `src/pipeline/brief_processor.py` | Add `clip_transition_overrides` to `CreativeBrief`. |
| `src/pipeline/transition_utils.py` | Update `build_transitions_list()` to apply `clip_transition_overrides` after segment overrides. |
| `src/ui/pipeline_runner.py` | Add `replace_clip_in_selection()`. Store `selection_context` during `select_assets()`. |
| `src/ui/views/generate.py` | Rewrite `_render_step3()`: clip cards with video, replace panel, per-clip transition rows. |
| `tests/test_asset_selector.py` | Test alternatives are captured. |
| `tests/test_transition_utils.py` | Test clip_transition_overrides applied correctly. |

---

## 5. Testing

1. **Unit test: alternatives captured** — verify `SegmentAssets.alternatives` contains unpicked candidates, up to 5 per slot.
2. **Unit test: replace_clip_in_selection** — swap a clip, verify scores recalculated, selection coherence updated.
3. **Unit test: clip_transition_overrides** — verify `build_transitions_list()` applies per-clip overrides correctly, after segment overrides.
4. **Manual: Step 3 UI** — verify video previews, replace flow (alternatives + search tabs), per-clip transition toggle.
