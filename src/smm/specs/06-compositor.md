# Sub-spec 06 — Compositor (port + R3/R5 extensions)

**Parent:** `00-architecture.md`
**Module:** `src/smm/compositor/ffmpeg_graph.py`
**Replaces:** `scripts/build_color_combos_ffmpeg.py`
**Roadmap reference:** R3 (bigger model row), R5 (transitions + SFX).

## Goal

Generate the ffmpeg `filter_complex` command from a Brief and run it. Port the existing POC's compositing logic, replace its hardcoded SEGMENTS with Brief-driven configuration, add hooks for R3 sizing and R5 transition variety.

## Public API

```python
# src/smm/compositor/ffmpeg_graph.py

def compose(
    brief: Brief,
    matted_speaker: Path,
    back_overlays: dict[int, Path],   # state_idx → back PNG
    front_overlays: dict[int, Path],  # state_idx → front PNG
    out_path: Path,
    sfx_paths: list[Path] | None = None,
) -> Path:
    """Run ffmpeg compositing per the Brief. Returns out_path on success."""

def build_filter_complex(brief: Brief, n_back: int, n_front: int) -> str:
    """Pure function: Brief → filter_complex string. Snapshot-tested."""
```

`build_filter_complex` is the heart of the snapshot test — pure function, deterministic, easy to diff when graph logic changes.

## Brief-driven changes from POC

1. **Replace hardcoded SEGMENTS.** Read `brief.segments` and `brief.source.artifacts.srt_path`; resolve cue ranges to seconds via `heygen.srt.cue_range_to_seconds(cue_range, srt_cues)`.
2. **Replace hardcoded model row sizing.** Read `brief.compositor.model_row` (`slot_w`, `slot_h`, `overlap`, `y_offset`).
3. **Replace hardcoded transition.** Read `brief.compositor.transitions` to choose per-boundary filter chain.
4. **Add SFX mixing.** Read `brief.compositor.sfx`; mix whoosh samples at segment boundaries.

## R3 — bigger model row

Default in `Brief.compositor.model_row`:
```python
{ slot_w: 460, slot_h: 700, overlap: 0.35, y_offset: 60 }
```
Matches roadmap option (d): "bigger but everyone visible". Override per reel via brief.

`models_row_overlap()` (helper from POC) is ported as `compose_state.compute_model_positions(slot_w, slot_h, overlap, canvas_size)` — pure function, unit-tested.

Caption position must move up to avoid collision with the bigger model row. Rule: `caption_y = canvas_h - slot_h - y_offset - 220`. Tested in `compose_state` unit tests.

## R5 — transition variety + SFX

**Visual transitions.** Two boundary types exist:
- **Mid-segment (half→half within one segment):** uses `transitions.default` (`"alpha_fade"` by default — subtle, matches the POC).
- **Segment→segment (or segment→outro):** uses `transitions.segment_boundary` (`"light_leak"` by default — more dramatic, signals a content shift).

Per-boundary override is not in v1; both kinds are global per reel. Implemented as named filter-chain factories:

```python
TRANSITIONS = {
    "alpha_fade": lambda dur: f"fade=t=in:st=0:d={dur}:alpha=1",
    "slide_left": lambda dur: f"...crop+pad math...",
    "zoom_in": lambda dur: f"zoompan=...",
    "light_leak": lambda dur: f"overlay=<light_streak.png>",
}
```

`light_leak` uses a pre-rendered PNG sequence at `assets/smm/sfx/light_leak/*.png`.

**Transition SFX.** When `brief.compositor.sfx.enabled`, mix one whoosh per segment boundary into the audio chain:
```
[N:a]adelay=<boundary_ms>|<boundary_ms>,volume={sfx_volume}[s_k];
[0:a][s_1][s_2]...amix=inputs=K:dropout_transition=0[aout]
```

SFX library at `assets/smm/sfx/whoosh_*.mp3` (3–5 short samples). Pick deterministically by boundary index modulo library size.

**Default volume:** `-10 dB` below VO. Configurable via brief.

## Tests

```
tests/test_compositor_graph.py
  - test_build_filter_complex_snapshot           # known brief → known string
  - test_filter_complex_segment_count_matches_brief
  - test_filter_complex_includes_sfx_when_enabled
  - test_filter_complex_no_sfx_when_disabled
  - test_compute_model_positions
  - test_caption_y_avoids_model_row_collision
  - test_transition_factory_alpha_fade
  - test_transition_factory_light_leak

tests/integration/test_compositor_render.py
  - test_render_minimal_brief_produces_mp4      # 5s fixture brief, real ffmpeg
```

Snapshot test is the linchpin — any change to graph generation diffs against the golden string. Update with `pytest --snapshot-update` and review the diff in code review.

## Out of scope

- Audio normalization on the SFX library (assume sources are already leveled).
- Custom transition authoring (users write graph fragments) — v1 ships the four named transitions only.
- Per-cue text animation (e.g., kinetic typography for the `feels {adj}` line) — extension hook exists but no implementation.
