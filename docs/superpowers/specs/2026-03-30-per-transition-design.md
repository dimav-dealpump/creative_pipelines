# Per-Transition Type Selection — Design Spec

**Date:** 2026-03-30

## Summary

Replace the single global transition setting with per-transition type selection. Users set a default transition in Step 1, then optionally override individual transitions between scenes in Step 3. Preview GIFs show what each transition looks like.

## Data Model

### CreativeBrief (brief_processor.py)

```python
# Before
transition: str | None = None
transition_duration: float = 0.5

# After
default_transition: str | None = None
default_transition_duration: float = 0.3
transition_overrides: list[dict] | None = None
# Each override: {"index": int, "transition": str}
# index = segment boundary index (0 = between segment 0 and 1)
```

### RenderBrief (stage1.py)

```python
# Before
transition: TransitionEffect | None = None

# After
transitions: list[TransitionEffect] | None = None
# Fully resolved list, one per clip boundary
```

## Transition List Resolution

Pipeline (pipeline_runner.py, stage2.py) builds the full `list[TransitionEffect]`:

1. Start with N-1 copies of the default transition (one per clip-to-clip boundary)
2. Map segment boundary overrides to clip boundary indices:
   - Transitions between clips *within* the same segment → use default
   - Transition at segment boundary (last clip of segment N, first clip of segment N+1) → use override if set
3. Calculate overlap: `sum(t.duration for t in transitions if t.name != NONE)` (replaces `n_transitions * single_duration`)

## Preview GIFs

### Generator: `scripts/generate_transition_gifs.py`

- Input: two solid-color frames (blue #3B82F6 → orange #F97316)
- For each TransitionType (excluding NONE): run ffmpeg xfade, output ~1.5s GIF
- Output: `src/ui/static/transitions/{name}.gif` (e.g., `dissolve.gif`)
- Skip if GIF already exists for a given name
- Regenerate only when called explicitly or when enum has values without matching GIFs

### Curated Set (~15 transitions for primary selector)

dissolve, fade, fadeblack, fadewhite, wipeleft, wiperight, wipeup, wipedown, slideleft, slideright, circleopen, circleclose, radial, pixelize, zoomin

### Full Set (48 transitions, grouped by category)

| Category | Transitions |
|---|---|
| Fades | fade, fadeblack, fadewhite, fadegrays, fadefast, fadeslow, dissolve |
| Wipes | wipeleft, wiperight, wipeup, wipedown, wipetl, wipetr, wipebl, wipebr |
| Slides | slideleft, slideright, slideup, slidedown |
| Smooth | smoothleft, smoothright, smoothup, smoothdown |
| Cover | coverleft, coverright, coverup, coverdown |
| Reveal | revealleft, revealright, revealup, revealdown |
| Geometric | circlecrop, rectcrop, circleopen, circleclose, vertopen, vertclose, horzopen, horzclose, diagtl, diagtr, diagbl, diagbr, radial, distance |
| Slices | hlslice, hrslice, vuslice, vdslice |
| Wind | hlwind, hrwind, vuwind, vdwind |
| Other | hblur, pixelize, squeezeh, squeezev, zoomin |

## UI Changes

### Step 1 — Brief Input

- Remove transition dropdown and duration slider from sidebar (app.py)
- Add below Creative Direction in Step 1 form:
  - "Default Transition" selectbox: `["None"] + curated_list`, default "dissolve"
  - "Transition Duration (s)" slider: 0.1–2.0, default 0.3, hidden when None

### Step 2 — Review Segments

No changes.

### Step 3 — Review Assets

Between each scene expander, render a **transition row**:

- Preview GIF of current transition (~80px height)
- Compact selectbox with curated transitions + "More..." option
- When "More..." selected: `st.expander("All Transitions")` opens below with full categorized grid of GIF thumbnails — clicking one selects it
- Defaults to Step 1 default; visual indicator when overridden (bold label or badge)
- Overrides stored in `st.session_state["transition_overrides"]` as list of `{"index": int, "transition": str}`

### Form Persistence

- Transition overrides saved to session state, survive step navigation
- Cleared when brief is re-processed (Step 1 → Step 2) or assets re-selected

## Pipeline Changes

### pipeline_runner.py & stage2.py

- Read `brief.default_transition` + `brief.transition_overrides`
- Build full `list[TransitionEffect]` (length = total_clips - 1)
- Map segment boundary overrides to clip boundary indices
- Overlap = `sum(t.duration for t in transitions if t.name != NONE)`
- Pass list to RenderBrief.transitions

### stage1.py

- Remove broadcast (`[brief.transition] * n_transitions`)
- `brief.transitions` is already the resolved list
- Pass directly to composer and audio_mixer

### composer.py & audio_mixer.py

No changes — already accept `list[TransitionEffect]` and handle per-transition types.

## Documentation

- **ADR-004:** "Per-transition type selection" — documents move from single global to per-transition with default fallback
- **ARCHITECTURE.md:** Update pipeline flow to reflect `transitions: list[TransitionEffect]` and override merge

## Testing

- Unit: build transitions list from default + overrides, verify merge
- Unit: overlap calculation with mixed types (some NONE, varying durations)
- Integration: 3 segments with different transitions, verify ffmpeg xfade filters
- GIF generator: all enum values have corresponding GIFs

## What's NOT Changing

- `TransitionType` enum — already complete (48 types)
- `TransitionEffect` dataclass — unchanged
- ffmpeg xfade filter chain logic — already per-transition
- Audio mixer crossfade logic — already per-transition
