# ADR-004: Per-Transition Type Selection

**Status:** Accepted

**Date:** 2026-03-30

**Context:** Users could only apply a single transition type uniformly across all clip boundaries. Different scenes benefit from different transitions — e.g., a soft dissolve between emotional scenes but a hard wipe before a CTA.

**Decision:** Replace the single `transition` field with a default-plus-overrides model:

1. `CreativeBrief` gains `default_transition`, `default_transition_duration` (default 0.3s), and `transition_overrides` (list of per-segment-boundary overrides).
2. `RenderBrief.transition` (singular `TransitionEffect | None`) becomes `transitions` (plural `list[TransitionEffect] | None`), a fully resolved list with one entry per clip boundary.
3. The pipeline builds the list by starting with N-1 copies of the default, then applying overrides at segment boundary positions (mapped to clip boundary indices).
4. Transition overlap calculation changes from `n * duration` to `sum(t.duration for non-NONE t)` to handle mixed types including NONE (hard cut).
5. The Streamlit UI moves the default transition picker from the sidebar to Step 1 (with animated GIF preview and "Browse all transitions" grid showing all 58 transitions), and adds per-transition selectors with GIF previews between scene expanders in Step 3.

**Consequences:**

- Users can customize each scene transition independently.
- The default-first workflow is preserved — set one transition and it applies everywhere unless overridden.
- Preview GIFs (generated once, committed to repo) show what each transition looks like.
- Overlap calculation is now exact rather than assuming uniform duration.
- `composer.py` and `audio_mixer.py` required no changes — they already accepted `list[TransitionEffect]`.
- Supersedes the single-transition parts of the pipeline established in earlier ADRs.
