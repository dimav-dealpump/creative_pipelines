# Sub-spec 06b — Per-element directional transitions

**Date:** 2026-05-06
**Parent spec:** `src/smm/specs/06-compositor.md`
**Source feedback:** FB6 in `docs/superpowers/specs/2026-05-06-smm-demo-feedback-tasks.md`
**Branches off:** `main` HEAD `e451c54` (post-FB2 audio-speedup merge)
**Branch name:** `smm-fb6-transitions`
**Status:** designed 2026-05-06 (this doc); not yet implemented.

This document records the scope and design locked during brainstorming on 2026-05-06. The parent spec `06-compositor.md` enumerates four named transition factories (`alpha_fade`, `slide_left`, `zoom_in`, `light_leak`) as deferred R5 work; this sub-spec lands four directional factories (`slide_left`, `slide_right`, `slide_down`, `alpha_fade`) and explicitly defers `light_leak` and `zoom_in`.

## Goal

Replace the uniform alpha-fade with per-element directional transitions, matching the visual intent in FB6:

- Left Pantone card slides off to the left.
- Right Pantone card slides off to the right.
- Model row slides down (off the bottom).
- Caption fades (alpha_fade) — keeps the existing behavior on the text layer.

The directional transitions ship without per-element SFX variety; the existing whoosh library and timing rule (visual midpoint, `start_s - transition_s/2`) stay unchanged.

## Scope

### Schema (Q2: stay on v1, additive fields)

`brief.compositor.transitions` extends to a per-element map. Stay on `schema_version: 1` with optional fields and graceful defaults — matches the precedent set by FB1/FB2/FB3.

```python
# src/smm/brief.py
@dataclass
class TransitionsConfig:
    left_card: str = "alpha_fade"
    right_card: str = "alpha_fade"
    model_row: str = "alpha_fade"
    caption: str = "alpha_fade"
    segment_boundary: str = "alpha_fade"
```

The unused `default` field is dropped (was informational-only in v1, never wired). Validation in `validate_brief`: each value must be in `{"slide_left", "slide_right", "slide_down", "alpha_fade"}` — raise `BriefValidationError` otherwise.

YAML form for the demo brief:

```yaml
compositor:
  transitions:
    left_card: slide_left
    right_card: slide_right
    model_row: slide_down
    caption: alpha_fade
    segment_boundary: alpha_fade
```

### Layer split (Q3: per-element PNGs, same `_spec_cache_key` digest)

Today `render_back_state` returns one PNG (left+right Pantone cards combined) and `render_front_state` returns one PNG (caption+model_row combined). Per-element transitions need each layer as its own ffmpeg input so they can be transformed independently.

`src/smm/overlays/compose_state.py` is restructured:

- `render_left_card_state(spec, *, palette, canvas_size, cards_dir=None) -> Image` — RGBA, only the left Pantone card.
- `render_right_card_state(spec, *, palette, canvas_size, cards_dir=None) -> Image` — RGBA, only the right Pantone card.
- `render_caption_state(spec, *, palette, canvas_size, caption_y) -> Image` — RGBA, only the caption.
- `render_models_row_state(spec, *, cutouts, canvas_size, slot_w, slot_h, overlap, y_offset) -> Image` — RGBA, only the model row.
- `render_cta_state(spec, *, canvas_size, cta_y, cta_title=None, cta_subtitle=None) -> Image` — RGBA, the outro CTA (unchanged in spirit).

For non-outro states, `_render_state_pngs` emits 4 PNGs under the same `_spec_cache_key` digest:

```
state_NN_<hash>/
    left_card.png
    right_card.png
    caption.png
    models_row.png
```

For outro states it emits 1:

```
state_NN_<hash>/
    cta.png
```

The existing `render_back_state` and `render_front_state` functions are removed (their callers move to the new per-element renderers).

**Cache key payload is unchanged.** `_spec_cache_key` keeps hashing the same `(base, contrast, adj, cutouts_tuple, geometry)` payload — only the file layout under that hash changes. The FB3 pinned regression guard `test_sample_models_pinned_output_for_known_spec` stays green by construction.

The recolor cache (`recolor/<base>__<contrast>/<n>.png`) is **not touched**; FB6 does not force the deferred structural cache-key rework.

### Transition factories (Q1: 4 directional, defer light_leak)

The directional factories cannot do the slide entirely in the prep step — `setpts` doesn't translate position, and `pad`+`crop` is brittle. The cleanest shape is: prep step normalizes the stream and tags it; the per-element overlay step uses `enable=between(...)` plus an `x=`/`y=` expression for the directional motion. Each factory function returns BOTH the prep substring AND the overlay-expression metadata in a small dataclass; `build_filter_complex` assembles them into the final graph.

```python
@dataclass(frozen=True)
class TransitionGraph:
    prep: str             # e.g. "[3:v]format=rgba,fade=...,setpts=PTS+1.234/TB[lc0]"
    prep_tag: str         # the bracketed output tag from prep, e.g. "[lc0]"
    overlay_x_expr: str   # e.g. "0" for static, or "if(lt(t,A), -W+W*(t-A)/D, ...)"
    overlay_y_expr: str
    enable: str           # e.g. "between(t,1.234,5.678)"


def _filter_alpha_fade(
    in_idx: int, state_idx: int, *,
    start_vis: float, end_vis: float, dur: float, transition_s: float,
    suppress_in_fade: bool = False,
) -> TransitionGraph: ...

def _filter_slide_left(
    in_idx: int, state_idx: int, *,
    start_vis: float, end_vis: float, dur: float, transition_s: float,
    canvas_w: int, suppress_in_fade: bool = False,
) -> TransitionGraph: ...

def _filter_slide_right(
    in_idx: int, state_idx: int, *,
    start_vis: float, end_vis: float, dur: float, transition_s: float,
    canvas_w: int, suppress_in_fade: bool = False,
) -> TransitionGraph: ...

def _filter_slide_down(
    in_idx: int, state_idx: int, *,
    start_vis: float, end_vis: float, dur: float, transition_s: float,
    canvas_h: int, suppress_in_fade: bool = False,
) -> TransitionGraph: ...
```

Each factory's behavior:

**`_filter_alpha_fade`** preserves today's exact behavior. Prep substring: `[in_idx:v]format=rgba,fade=t=in:st=0:d=transition_s:alpha=1,fade=t=out:st=dur-transition_s:d=transition_s:alpha=1,setpts=PTS+start_vis/TB[<tag>]`. `overlay_x_expr = overlay_y_expr = "0"` (static position). `suppress_in_fade=True` for the first state's transition (matches today's behavior — no in-fade for state 0).

**`_filter_slide_left`** (and mirror `slide_right`): prep substring is `[in_idx:v]format=rgba,setpts=PTS+start_vis/TB[<tag>]` (no alpha fade — motion replaces fade for energy). The directional translate is in the overlay's `x=` expression, driven by `t`:

- `slide_left` x-expr: in-translate from `x=-W` to `x=0` over `[start_vis, start_vis + transition_s]`, hold at `x=0` mid-state, exit-translate from `x=0` to `x=-W` over `[end_vis - transition_s, end_vis]`. Off-canvas at start and end.
- `slide_right` x-expr: mirror — enter from `x=+W`, exit to `x=+W`.
- `slide_down` y-expr: enter from `y=-H`, hold at `y=0`, exit to `y=+H` (the spec calls for "slides down off the bottom" on exit; entry from above keeps the "downward" motion direction consistent through the visible window).

The `enable` field is `between(t, start_vis, end_vis)` for all factories; this matches today's per-state visibility window.

### Per-element routing in `build_filter_complex` (Q1+Q3: 4 streams/state, fixed Z-order)

The signature gains a `transitions: TransitionsConfig` keyword:

```python
def build_filter_complex(
    state_specs: list[StateSpec],
    inputs: FilterInputs,
    *,
    transitions: TransitionsConfig,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
    sfx_volume_db: float = -10.0,
    canvas_size: tuple[int, int] = (1080, 1920),
) -> str: ...
```

`FilterInputs` extends to per-element index tuples:

```python
@dataclass(frozen=True)
class FilterInputs:
    bg_idx: int
    speaker_idx: int
    left_card_idxs: tuple[int, ...]   # one per non-outro state; outro -1 sentinel
    right_card_idxs: tuple[int, ...]
    caption_idxs: tuple[int, ...]
    models_row_idxs: tuple[int, ...]
    cta_idxs: tuple[int, ...]         # one per outro state; non-outro -1 sentinel
    sfx_idxs: tuple[int, ...]
```

(Sentinel `-1` for "this state doesn't have this layer" — non-outro states have `cta_idx == -1`, outro states have `left_card_idx == -1` etc. Cleaner than per-state variant tuples.)

Z-order in the overlay chain (bottom→top): bg → left_card → right_card → speaker → caption → models_row → cta. Matches today's "back layer cards under speaker, front layer caption+model_row over speaker, CTA on top for outro," with the cards now individually transformed.

### Outro states (CTA layer)

Outro states still emit one composed CTA PNG (one ffmpeg input per outro state). The CTA layer's transition is `transitions.segment_boundary` (no per-element override needed — outro CTA is a single visual unit). Phase 2's directional factories apply only to non-outro layers; the CTA layer always uses `_filter_alpha_fade`.

### SFX (Q4: timing unchanged, Q5: enabled default unchanged)

The SFX rule from sub-spec 06 v1 is preserved verbatim:

- Boundary `i` fires at `max(0.0, state_specs[i+1].start_s - transition_s/2)` (visual midpoint).
- Sample picked deterministically: `library[boundary_idx % len(library)]`.
- `compositor.sfx.enabled` default stays `False`; briefs that want SFX opt in.
- `compositor.sfx.volume_db` default stays `-10.0`.
- `amix` audio chain stays as-is (`normalize=0`, mixed against `bg` audio + delayed SFX streams).

Sub-spec 06b does **not** change SFX timing under directional transitions. If after rendering the whoosh feels mistimed against the slide energy, that's a one-line tuning change in a follow-up.

## Two-phase staging

Both phases land on the same `smm-fb6-transitions` branch, single sub-spec, single merge.

### Phase 1 — Behavior-preserving layer split

All four element transitions stay `alpha_fade` (the schema default). Goal: the composited output is **byte-equivalent** to today's reel.

1. Schema fields added (all default `alpha_fade`); validation rejects unknown values.
2. `compose_state.py` split into 5 per-element renderers; old `render_back_state` / `render_front_state` removed.
3. `_render_state_pngs` emits per-element PNGs under same `_spec_cache_key` digest; cache layout updated.
4. `build_filter_complex` accepts the new `FilterInputs` shape and `transitions: TransitionsConfig`; with all-`alpha_fade` config the assembled filter graph reduces to today's combined graph (or close enough that real-ffmpeg byte-equivalence holds).

**Regression guard for Phase 1:** the existing `test_compositor_graph_snapshot` continues to pass with the snapshot updated to match the new per-element graph topology, and a real-ffmpeg smoke compares md5 of the composited mp4 against a known baseline (gated `RUN_FFMPEG=1`).

Note: the all-alpha-fade graph won't be character-equivalent to today's combined-back-PNG graph (4 stream prep blocks instead of 2, different `[bN]/[fN]` stream tags, etc.); the existing snapshot regenerates. Byte-equivalence is enforced at the rendered-mp4 level, not the filter-string level.

### Phase 2 — Directional factories + per-element routing

5. The 4 transition factory functions added in `ffmpeg_graph.py` (single dispatch — they share a file and live next to each other).
6. `build_filter_complex` reads `transitions.<element>` and dispatches per-element to the right factory; new directional snapshot test added; FB3 pinned regression guard re-verified green; real-ffmpeg smoke runs the directional config end-to-end.
7. Spec docs: this file (`06b-transitions.md`) is referenced from `06-compositor.md`'s status line; `00-architecture.md` schema example shows the new transitions map.

## Plan structure preview

7 implementer dispatches total (matches the design recap):

| # | Phase | Description | Files | Notes |
|---|-------|-------------|-------|-------|
| T1 | – | Schema fields + validation | `brief.py`, `tests/test_smm_brief_*.py` | Wiring is inert (no behavior change); can pipeline-overlap with T2 prep |
| T2 | 1 | Split compose_state into 5 renderers | `compose_state.py`, `tests/test_smm_compose_state.py` | Per-element renderers + their unit tests |
| T3 | 1 | render_pipeline emits per-element PNGs | `render_pipeline.py`, `tests/test_smm_render_pipeline.py` | Cache layout updates |
| T4 | 1 | build_filter_complex new FilterInputs shape; all-alpha-fade default | `ffmpeg_graph.py`, `tests/test_smm_compositor_graph.py` | Snapshot regenerates; real-ffmpeg byte-equivalence smoke |
| T5 | 2 | 4 transition factory functions | `ffmpeg_graph.py`, `tests/test_smm_compositor_graph.py` | Batched: all 4 factories in one dispatch |
| T6 | 2 | Per-element routing + directional snapshot | `ffmpeg_graph.py`, `tests/test_smm_compositor_graph.py`, `tests/integration/test_smm_compose_real.py` | Directional snapshot + real-ffmpeg smoke |
| T7 | – | Spec docs | `src/smm/specs/06-compositor.md`, `src/smm/specs/00-architecture.md`, references to this file | Documentation-only commit |

Pipelining levers (per the parallel-execution preference): T1's spec-compliance review can run while T2 prep is queued; final cross-cutting review covers both phases at the end.

## Error handling

| Failure | Behavior |
|---|---|
| `transitions.<element>` value not in supported set | `BriefValidationError` at `validate_brief`, message lists supported names |
| Per-element PNG missing on disk at compose time | `CompositorError` (existing pattern from sub-spec 06 v1) |
| `FilterInputs` per-element tuple length doesn't match state count | `ValueError` in `build_filter_complex` (existing pattern) |
| Sentinel `-1` in a non-outro state's outro slot or vice versa | `ValueError` in `build_filter_complex` |
| Phase 1 byte-equivalence regression | Real-ffmpeg smoke fails with mp4 md5 diff |

## Testing

### Unit tests

- `compose_state` per-element renderers: output size, alpha channel non-zero where expected, deterministic for fixed inputs (5 tests, one per renderer).
- Transition factories: filter-string contains the expected directional translate term and time bounds (4 tests, one per factory).
- `TransitionsConfig` validation: each unknown value raises `BriefValidationError` (parametrized).
- `_render_state_pngs` per-element cache layout: emits expected PNG names under expected hash directory; cache hit checks all files (2-3 tests).
- `_filter_alpha_fade` byte-for-byte equivalent to today's filter-string for the same state (1 regression test).

### Snapshot tests

- **One** assembled-graph snapshot for the all-alpha-fade config (Phase 1 regression guard, replaces today's combined snapshot).
- **One** assembled-graph snapshot for the directional config (`left_card=slide_left, right_card=slide_right, model_row=slide_down, caption=alpha_fade, segment_boundary=alpha_fade`) — Phase 2.

No per-factory snapshot matrix (per Q1: keep test surface tight).

### Integration smokes (gated)

- Existing `RUN_FFMPEG=1` real-ffmpeg compose smoke updates to assert Phase 1 byte-equivalence (mp4 md5 against baseline).
- New `RUN_FFMPEG=1` directional-config smoke (Phase 2): renders 3-state fixture with all 4 transition kinds, asserts mp4 duration matches, audio stream present, byte size > 0.

### Regression guards (untouched)

- `test_sample_models_pinned_output_for_known_spec` (FB3 pinned hash) — green by construction (cache-key payload unchanged).
- FB1 palette tests — green (no palette changes).
- FB5 prompt-version tests — green (no prompt changes).

## Out of scope

- **`light_leak` factory.** Defer again. Needs a user-supplied PNG sequence at `assets/smm/sfx/light_leak/*.png` and a different ffmpeg graph shape (overlay PNG sequence over the layer during the transition window). Future sub-spec 06c or later.
- **`zoom_in` factory.** Listed in parent `06-compositor.md` as deferred R5 work. Not requested by FB6. Future work.
- **Structural cache-key rework** (`<base>__<contrast>` → `<base>__<contrast>__M-<model>__v<prompt_version>`). Deferred from sub-specs 05/06 for scope reasons; FB6 does not force it. Future sub-spec.
- **Schema version bump** (`schema_version: 1 → 2`). Stay on v1 with optional fields and graceful defaults. Matches FB1/FB2/FB3 precedent.
- **SFX timing under directional transitions.** Keep current rule (`start_s - transition_s/2`). Re-tune in a follow-up if rendered output sounds mistimed.
- **`SfxConfig.enabled` default flip.** Stays `False`. Briefs opt in to SFX explicitly.
- **Per-element SFX variety.** One whoosh per boundary stays; no per-element sound effects.
- **Caption directional transitions.** Caption stays `alpha_fade` per the FB6 description; sliding text is not requested. The schema field exists for future overrides but defaults to `alpha_fade`.

## Open follow-ups (not in this sub-spec)

- If rendered output reveals timing or directionality issues, follow-ups land as one-line tuning changes (`transition_s` increase, alternate factory assignment in demo brief.yaml).
- The directional translate expressions use linear interpolation over `t`; an `easing` knob (ease-in/ease-out cubic) is parked as future work — the linear motion is the simplest correct shape and matches the FB6 description.
- The `caption_y` stash on `smm-fb2-speedup` is unrelated and stays parked; FB6 does not pop it.
