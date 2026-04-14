# Alignment Phase 2c — UI badges + judge verdicts

**Date:** 2026-04-14
**Branch:** `feature/alignment-eval-harness`
**Prior work:** Phase 2a (segment_id, shot-plan alternatives, L2 89.1), Phase 2b (PipelineTier enum, sidebar tier radio, cached runner per tier)
**Full Phase 2 roadmap:** memory `project_alignment_phase2_roadmap.md`

## Goal

Make alignment decisions visible in the Streamlit Step 3 UI — users should see which shot a clip was picked for, how confident the judge was, and get a clear "needs review" cue when confidence is low.

## Background

Phases 2a and 2b delivered the full aligned pipeline path behind the `PipelineTier.ALIGNED` toggle. `SegmentAssets` now carries `shots: list[Shot] | None` (one per clip slot) and `per_asset_judge_scores: list[float]` (normalized 0–1 after Phase 1.5's scale fix). The Step 3 UI reads these fields already for replacement scoring, but renders nothing about them to the user. A user who selects Aligned tier has no visual feedback that shot planning and vision judging influenced the clip choices.

Phase 2c closes that gap in one file — `src/ui/views/step3_helpers.py` — plus one new `Settings` field and one new `SegmentAssets` field for the forward-looking rewritten badge. No pipeline code changes.

## Architecture

Phase 2c is almost entirely `src/ui/views/step3_helpers.py`. The only changes outside the UI layer are:

1. `Settings.judge_review_threshold: float = 0.65` — new field in `src/config.py`
2. `SegmentAssets.rewritten_segments: set[int] | None = None` — new field in `src/pipeline/asset_selector.py`, populated by Phase 2d, rendered (as no-op) by Phase 2c

No changes to `shot_planner.py`, `asset_selector.py` selection logic, `vision_judge.py`, `pipeline_runner.py` (except the single-clip re-judge branch described below), or the render pipeline.

## Components

### `Settings` — new threshold field (`src/config.py`)

Add one field below `vision_judge_on_error`:

```python
judge_review_threshold: float = 0.65
```

Environment variable: `JUDGE_REVIEW_THRESHOLD`. Used by `render_clip_card` to decide when to show the `⚠️` warning. Default matches the color-tier boundary defined in this spec.

### `SegmentAssets` — rewritten badge field (`src/pipeline/asset_selector.py`)

Add one field at the end of `SegmentAssets`:

```python
rewritten_segments: set[int] | None = None  # Phase 2c schema; populated by Phase 2d
```

When `None` (today's default), no badge is shown. When a `set[int]` is present and a segment index appears in it, the segment header shows a `🔄 Rewritten` badge. Phase 2c renders the badge; Phase 2d fills the field.

### `_judge_score_badge` — new helper (`src/ui/views/step3_helpers.py`)

A pure function, no Streamlit calls, so it is unit-testable without mocking `st`:

```python
def _judge_score_badge(score: float | None) -> tuple[str, str]:
    """Return (label, color) for a judge score badge.

    color values are Streamlit-compatible: "green", "orange", "red", "gray".
    """
    if score is None:
        return "no judge", "gray"
    if score >= 0.85:
        return f"{score:.2f}", "green"
    if score >= 0.65:
        return f"{score:.2f}", "orange"
    return f"{score:.2f}", "red"
```

Color tier boundaries:

| Range | Color | Meaning |
|---|---|---|
| ≥ 0.85 | green | High confidence — judge approved |
| 0.65–0.84 | orange/yellow | Moderate — usable but not ideal |
| < 0.65 | red | Low confidence — review recommended |
| absent | gray | Non-aligned tier or judge not run |

The `0.65` boundary is `settings.judge_review_threshold` at call time, not hardcoded in the helper. Pass the threshold as an argument:

```python
def _judge_score_badge(score: float | None, threshold: float = 0.65) -> tuple[str, str]:
```

### `render_clip_card` — shot excerpt + judge badge (`src/ui/views/step3_helpers.py`)

Extend the existing signature:

```python
def render_clip_card(
    asset,
    content_score: float,
    style_score: float,
    clip_key: str,
    voiceover_slice: str = "",
    shot: "Shot | None" = None,                  # Phase 2c
    judge_score: float | None = None,             # Phase 2c
    judge_review_threshold: float = 0.65,         # Phase 2c
) -> bool:
```

Inside `col_info`, after the existing `voiceover_slice` markdown and before the filename caption:

1. **Shot narration excerpt.** When `shot` is not None, render:
   ```python
   excerpt = shot.narration_excerpt[:60]
   if len(shot.narration_excerpt) > 60:
       excerpt += "…"
   st.caption(f"🎬 Shot: \"{excerpt}\"")
   ```
   When `shot` is None, render nothing (no placeholder, no empty string).

2. **Judge score badge.** Compute `label, color = _judge_score_badge(judge_score, judge_review_threshold)` and render inline with the existing scores line:
   ```python
   st.caption(
       f"Duration: {dur:.1f}s  ·  "
       f"Content: {content_score:.2f}  ·  "
       f"Style: {style_score:.2f}  ·  "
       f"Judge: :{color}[{label}]"
   )
   ```
   The `:color[text]` syntax is native Streamlit colored text inside `st.caption`.

3. **`needs_review` indicator.** When `judge_score is not None and judge_score < judge_review_threshold`, render immediately after the scores caption:
   ```python
   st.caption("⚠️ Judge confidence below threshold — review this clip before rendering.")
   ```
   The warning appears only for clips that have a judge score below threshold — clips without a judge score (gray badge) do not trigger the warning because they are on the Fast tier where the judge was not run.

### `render_segment_clips` — wiring (`src/ui/views/step3_helpers.py`)

Inside the existing per-clip loop, extract `shot` and `judge_score` from `sa` before calling `render_clip_card`:

```python
from src.config import settings

for j, asset in enumerate(sa.assets):
    cs = sa.per_asset_content_scores[j] if j < len(sa.per_asset_content_scores) else 0.0
    ss = sa.per_asset_style_scores[j] if j < len(sa.per_asset_style_scores) else 0.0
    shot = (sa.shots[j] if sa.shots is not None and j < len(sa.shots) else None)
    judge_score = (
        sa.per_asset_judge_scores[j]
        if sa.per_asset_judge_scores and j < len(sa.per_asset_judge_scores)
        else None
    )
    ...
    render_clip_card(
        asset, cs, ss, clip_key,
        voiceover_slice=vo_slice,
        shot=shot,
        judge_score=judge_score,
        judge_review_threshold=settings.judge_review_threshold,
    )
```

### Segment header — `rewritten` badge (`src/ui/views/step3_helpers.py`)

At the top of `render_segment_clips`, before rendering clips, check for the rewritten badge:

```python
if (
    sa.rewritten_segments is not None
    and segment_index in sa.rewritten_segments
):
    st.markdown("🔄 **Rewritten**", help="Narration for this segment was rewritten to improve clip availability.")
```

When `sa.rewritten_segments` is `None` (today always), this block is skipped entirely. No empty placeholder.

### Single-clip VisionJudge re-run on replacement (`src/ui/pipeline_runner.py`)

When the user picks an alternative from the Alternatives tab, Phase 2a's `replace_clip_in_selection` does not re-score the new clip through VisionJudge. Phase 2c adds this, gated on tier:

In `replace_clip_in_selection`, after updating `sa.assets[clip_index]` and recomputing `trim_spec`:

```python
if (
    self.tier == PipelineTier.ALIGNED
    and self._vision_judge is not None
    and sa.shots is not None
    and clip_index < len(sa.shots)
    and sa.shots[clip_index] is not None
):
    shot = sa.shots[clip_index]
    new_score = self._vision_judge.score_single(new_asset, shot.visual_queries)
    if clip_index < len(sa.per_asset_judge_scores):
        sa.per_asset_judge_scores[clip_index] = new_score
    else:
        # Pad and set
        sa.per_asset_judge_scores.extend(
            [0.0] * (clip_index - len(sa.per_asset_judge_scores))
        )
        sa.per_asset_judge_scores.append(new_score)
```

`VisionJudge.score_single` is a new thin method that runs one visual query evaluation against one asset and returns a normalized float. The Gemini round-trip adds approximately 5 seconds to the replacement interaction. This cost is acceptable — the user chose Aligned tier for quality, and they are explicitly picking a replacement clip, not performing bulk operations.

For Fast tier (`self.tier != PipelineTier.ALIGNED`) and for non-shot-plan clips (`sa.shots is None`), the re-score branch is skipped entirely — no latency change for Fast tier replacements.

## Data flow

```
User in Step 3 (Aligned tier):
  render_segment_clips(segment_index=0, sa=..., ...)
    → shot = sa.shots[j]                      # e.g. Shot(index=0, narration_excerpt="Get ready...")
    → judge_score = sa.per_asset_judge_scores[j]   # e.g. 0.71
    → render_clip_card(..., shot=shot, judge_score=0.71, threshold=0.65)
      → shot excerpt caption: 🎬 Shot: "Get ready..."
      → scores caption: "... · Judge: :orange[0.71]"
      → (score >= threshold — no warning)

User in Step 3 (Aligned tier, low-confidence clip):
    → judge_score = 0.52
    → render_clip_card(..., judge_score=0.52, threshold=0.65)
      → scores caption: "... · Judge: :red[0.52]"
      → warning: "⚠️ Judge confidence below threshold — review this clip before rendering."
      → Replace button clicked → render_replacement_panel(...)
        → user picks alternative from Alternatives tab
        → _do_replacement(...) → runner.replace_clip_in_selection(...)
          → tier == ALIGNED → _vision_judge.score_single(new_asset, shot.visual_queries) (~5s)
          → sa.per_asset_judge_scores[clip_index] = new_score
          → st.rerun() → clip card re-renders with updated judge badge

User in Step 3 (Fast tier):
    → shot = None, judge_score = None
    → render_clip_card(..., shot=None, judge_score=None)
      → no shot excerpt, no judge badge line shown
      → scores caption: "... · Judge: :gray[no judge]"
      → no warning
```

## Error handling

- **`sa.shots` length mismatch with `sa.assets`** (defensive guard): `sa.shots[j]` access is guarded by `j < len(sa.shots)`. If mismatched, `shot` falls back to `None` — the card renders without the excerpt, logged at WARN.
- **`sa.per_asset_judge_scores` shorter than `sa.assets`** (can happen if judge fell back for some clips): `j < len(sa.per_asset_judge_scores)` guard produces `None`, which maps to the gray "no judge" badge. No crash, no warning (the user did not ask for judge scoring on those clips).
- **`VisionJudge.score_single` raises** (Gemini error during replacement re-score): catch `Exception`, log at ERROR, leave the old score unchanged (or insert `None` if no prior score). The replacement itself still proceeds — the user gets the new clip, just without an updated judge score. The existing `vision_judge_on_error: "fallback"` setting in `Settings` governs this.
- **`sa.rewritten_segments` is not None but `segment_index` not in set**: the badge block evaluates to False and is skipped. No rendering side effects.

## Testing

### New unit tests

- `tests/ui/test_step3_helpers.py::test_judge_score_badge_green` — `_judge_score_badge(0.90)` returns `("0.90", "green")`
- `tests/ui/test_step3_helpers.py::test_judge_score_badge_orange` — `_judge_score_badge(0.72)` returns `("0.72", "orange")`
- `tests/ui/test_step3_helpers.py::test_judge_score_badge_red` — `_judge_score_badge(0.55)` returns `("0.55", "red")`
- `tests/ui/test_step3_helpers.py::test_judge_score_badge_none` — `_judge_score_badge(None)` returns `("no judge", "gray")`
- `tests/ui/test_step3_helpers.py::test_judge_score_badge_custom_threshold` — `_judge_score_badge(0.67, threshold=0.70)` returns red (score below custom threshold)
- `tests/ui/test_step3_helpers.py::test_judge_score_badge_at_boundary` — `_judge_score_badge(0.65)` returns orange (boundary is inclusive for ≥ 0.65)

### Integration test

- `tests/ui/test_step3_rendering.py::test_render_clip_card_aligned_path` — build a `SegmentAssets` with `shots=[Shot(..., narration_excerpt="Test narration")]` and `per_asset_judge_scores=[0.52]`. Mock `st.caption` and `st.button`. Call `render_clip_card` with these values. Assert:
  - caption containing `🎬 Shot: "Test narration"` was emitted
  - caption containing `:red[0.52]` was emitted
  - caption containing `⚠️` was emitted (score < threshold)

- `tests/ui/test_step3_rendering.py::test_render_clip_card_fast_path` — `shot=None`, `judge_score=None`. Assert:
  - no caption containing `🎬 Shot` was emitted
  - caption containing `:gray[no judge]` was emitted
  - no caption containing `⚠️` was emitted

- `tests/ui/test_step3_rendering.py::test_rewritten_badge_shown_when_set` — `sa.rewritten_segments={0}`. Mock `st.markdown`. Assert the `🔄 **Rewritten**` markdown was called for `segment_index=0` and not for `segment_index=1`.

- `tests/ui/test_step3_rendering.py::test_rewritten_badge_hidden_when_none` — `sa.rewritten_segments=None`. Assert no `🔄` markdown was emitted.

- `tests/ui/test_pipeline_runner_replace.py::test_replace_reruns_judge_on_aligned_tier` — mock `VisionJudge.score_single` to return `0.88`. Build `SelectionResult` with Aligned tier runner, `sa.shots` set, `sa.per_asset_judge_scores=[0.52]`. Call `replace_clip_in_selection`. Assert `sa.per_asset_judge_scores[clip_index] == 0.88` and `score_single` was called once with the new asset.

- `tests/ui/test_pipeline_runner_replace.py::test_replace_skips_judge_on_fast_tier` — same setup but runner has `tier=PipelineTier.FAST`. Assert `score_single` was NOT called and scores are unchanged.

## Out of scope

- Narration rewrite loop (Phase 2d) — `rewritten_segments` schema is ready; population is not
- Changes to aligned path selection logic or shot planner
- Changes to the render pipeline or export flow
- Changes to the tier toggle or `PipelineTier` enum
- Any new file in `src/pipeline/` — this is a UI phase
- ADR-010 or ARCHITECTURE.md edits (parallel drafter in flight)
- Files under `docs/superpowers/reviews/` or `docs/superpowers/plans/`
- `VisionJudge.score_single` prompt tuning — use the same prompt as batch scoring

## Success criteria

1. Shot narration excerpt (first 60 chars, ellipsized) visible as a `🎬 Shot: "..."` caption on every aligned-path clip card where `sa.shots[j]` is set
2. Judge score badge renders in the correct color tier (green/orange/red/gray) for every clip
3. `⚠️` warning caption visible on every clip whose judge score is below `settings.judge_review_threshold`; no warning on Fast tier clips regardless of score
4. `🔄 Rewritten` segment badge renders when `sa.rewritten_segments` contains the segment index; absent otherwise (no-op today)
5. On Aligned tier, `replace_clip_in_selection` calls `VisionJudge.score_single` for the new clip and updates `sa.per_asset_judge_scores[clip_index]`; Fast tier path is unchanged
6. All existing tests continue to pass; `render_clip_card` new parameters default to values that reproduce exact current behavior when `shot=None` and `judge_score=None`
7. New unit tests (color-tier helper, boundary cases) and integration tests (rendering logic branches, judge re-run on replace) all pass
8. `settings.judge_review_threshold` field documented with its default in `ARCHITECTURE.md` (follow-up task for implementing session)
