# Sub-spec 06 — Compositor (port + R3/R5 extensions)

**Parent:** `00-architecture.md`
**Module:** `src/smm/compositor/ffmpeg_graph.py` + `src/smm/compositor/sfx.py`
**Replaces:** `scripts/build_color_combos_ffmpeg.py`
**Roadmap reference:** R3 (bigger model row), R5 (transitions + SFX).
**Status:** v1 implemented 2026-05-05 — see `docs/superpowers/specs/2026-05-05-smm-sub-spec-06-v1-scope.md`. R5 visual transition variety implemented 2026-05-06 (sub-spec 06b: 4 directional factories — slide_left, slide_right, slide_down, alpha_fade) — see `docs/superpowers/specs/2026-05-06-smm-sub-spec-06b-transitions.md`. light_leak still deferred.

## Goal

Generate the ffmpeg `filter_complex` command from a Brief and run it. Port the existing POC's compositing logic, replace its hardcoded SEGMENTS with Brief-driven configuration, add hooks for R3 sizing and R5 transition variety.

## Public API

```python
# src/smm/compositor/ffmpeg_graph.py

@dataclass(frozen=True)
class FilterInputs:
    bg_idx: int                    # clean source video (blurred bg + audio)
    speaker_idx: int               # matted speaker MOV (RGBA)
    back_idxs: tuple[int, ...]     # back-overlay PNGs, one per state
    front_idxs: tuple[int, ...]    # front-overlay PNGs, one per state


def brief_to_state_specs(brief: Brief, srt_cues: list[SrtCue]) -> list[StateSpec]: ...


def build_filter_complex(
    state_specs: list[StateSpec],
    inputs: FilterInputs,
    *,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
) -> str: ...


def build_compose_argv(
    *,
    brief: Brief,
    state_specs: list[StateSpec],
    matted_speaker: Path,
    back_overlays: list[Path],
    front_overlays: list[Path],
    out: Path,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
) -> tuple[list[str], FilterInputs]: ...


def compose(
    *,
    brief: Brief,
    srt_cues: list[SrtCue],
    matted_speaker: Path,
    back_overlays: list[Path],
    front_overlays: list[Path],
    out: Path,
    transition_s: float = 0.4,
    blur_sigma: float = 24,
    fps: int = 25,
) -> Path: ...
```

### `FilterInputs` — explicit ffmpeg input-index map

`FilterInputs` records the 0-based `-i` position of every stream in the argv produced by `build_compose_argv`. It exists to decouple the argv builder (`build_compose_argv`) from the filter-graph builder (`build_filter_complex`): both functions receive the same `FilterInputs`, so adding future inputs (audio tracks, transition assets) only requires updating the one place that assembles `-i` flags — the filter graph never has to guess positions.

**Invariant:** every value in `bg_idx`, `speaker_idx`, `back_idxs`, and `front_idxs` is the 0-based index of a corresponding `-i` flag in the argv returned by `build_compose_argv`. The default assignment is `bg=0`, `speaker=1`, `back=2…N+1`, `front=N+2…2N+1` where N = number of states.

`build_filter_complex` is the heart of the snapshot test — pure function, deterministic, easy to diff when graph logic changes.

## Brief-driven changes from POC

1. **Replace hardcoded SEGMENTS.** Read `brief.segments` and `brief.source.artifacts.srt_path`; resolve cue ranges to seconds via `heygen.srt.cue_range_to_seconds(cue_range, srt_cues)`.
2. **Replace hardcoded model row sizing.** Read `brief.compositor.model_row` (`slot_w`, `slot_h`, `overlap`, `y_offset`).
3. **Replace hardcoded transition.** Read `brief.compositor.transitions` to choose per-element filter chain. **Per-element transitions** (FB6, sub-spec 06b). `Brief.compositor.transitions` is a per-element map: `left_card`, `right_card`, `model_row`, `caption`, `segment_boundary`. Each value must be one of `{"slide_left", "slide_right", "slide_down", "alpha_fade"}`. Defaults are all `"alpha_fade"` (today's behavior).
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

**Visual transitions.** `Brief.compositor.transitions` is a per-element map (FB6, sub-spec 06b). Each key controls one composited layer:
- `left_card` — back-card on the left half.
- `right_card` — back-card on the right half.
- `model_row` — model cutout row overlay.
- `caption` — caption text overlay.
- `segment_boundary` — segment-to-segment (or segment-to-outro) boundary.

All default to `"alpha_fade"`. The obsolete `transitions.default` global field has been removed from the dataclass. Implemented as named filter-chain factories:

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
tests/test_smm_compositor_graph.py
  - test_brief_to_state_specs_two_segments
  - test_brief_to_state_specs_with_outro_appends_outro_state
  - test_build_filter_complex_snapshot           # diffs against tests/fixtures/smm/expected_filter_complex.txt
  - test_build_filter_complex_includes_bg_and_speaker
  - test_build_filter_complex_state_count_matches
  - test_build_filter_complex_empty_state_specs_raises
  - test_build_compose_argv_snapshot             # diffs against tests/fixtures/smm/expected_compose_argv.txt
  - test_build_compose_argv_overlay_count_mismatch_raises
  - test_build_filter_complex_index_map_mismatch_raises

tests/integration/test_compositor_render.py
  - test_render_minimal_brief_produces_mp4      # 5s fixture brief, real ffmpeg
```

**Snapshot fixtures:**
- `tests/fixtures/smm/expected_filter_complex.txt` — golden filter_complex string; regenerate with `pytest --snapshot-update` and review the diff in code review.
- `tests/fixtures/smm/expected_compose_argv.txt` — golden ffmpeg argv with the `-filter_complex` argument stripped out (filter graph is snapshot-tested separately).

### CLI surface

`cli_render.py` consumes `compose()` as the final step of the `smm render` subcommand. Before calling `compose()`, the CLI renders per-state overlay PNGs via `render_back_state` / `render_front_state` and ensures the speaker matte exists via `matte_speaker`. Orchestration details are in sub-spec 07.

## Outro template — 2-phase ШАБЛОН video composition (2026-05-11)

The OUTRO state composition was redesigned. The previous FB7 static-PNG endcard layers (`endcard_mockup` + `endcard_hero`) are removed entirely; in their place are two **video-clip overlays** driven by pre-split ШАБЛОН clips, plus a per-phase speaker re-positioning:

- **`outro_clothes`** — a clothes-flatlay video clip (`Brief.compositor.outro_template.clothes_clip_path`, default `assets/smm/endcard_clothes.mp4`, 1.5 s) overlaid full-canvas. The clip's input is shifted to the output timeline with `-itsoffset {outro_start} -t 1.500 -i {clip}` at the argv level. No `setpts` is applied; the overlay's `enable='between(t, outro_start, outro_start + 1.5)'` gates Phase A visibility.
- **`outro_quiz`** — a chroma-keyed quiz-card video clip (`Brief.compositor.outro_template.quiz_clip_path`, default `assets/smm/endcard_quiz.mp4`, 3.7 s) scaled to `phase_b_quiz_pct` of canvas width (default 0.22 = 22%) and positioned at the bottom-left corner with `corner_margin_px` inset (default 32 px). The green background is keyed out via `chromakey=green:{chroma_similarity}:{chroma_blend}` (defaults 0.10 / 0.06). Enable window: `between(t, outro_start + 1.5, outro_start + 1.5 + min(3.701, state_duration - 1.5))`. Argv: `-itsoffset {outro_start + 1.5} -t 3.701 -i {clip}`.

The **speaker layer** is split for outro briefs:

- `[speaker_idx:v]split=2[speaker_main][speaker_to_pip]`
- `[speaker_to_pip]scale=W*phase_a_pip_pct:-2[speaker_pip]` (default 25 % canvas width)
- `speaker_main` overlays full-natural with `enable='(1-between(t,a1,b1))*…'` excluding all Phase A windows
- `speaker_pip` overlays at `x=W-w-corner_margin_px:y=H-h-corner_margin_px` (bottom-right) with `enable='between(t,a1,b1)+…'` covering Phase A windows

For briefs without an outro, the split is skipped — `speaker_main_label = "{speaker_idx}:v"` and the existing unconditional overlay applies (byte-identical to pre-2026-05-11 behavior).

**New chain order:** `bg → lc → rc → outro_clothes → outro_quiz → speaker_main → speaker_pip → cap → mr (last=True) → vout` (Phase A and Phase B never overlap because their `enable=` windows are disjoint, so the layered z-order is `bg → clothes → speaker_pip` during Phase A and `bg → quiz → speaker_main` during Phase B).

**Schema:** `Brief.compositor.outro_template: OutroTemplateConfig` replaces FB7's `EndcardConfig`. Fields: `clothes_clip_path`, `quiz_clip_path`, `phase_a_pip_pct=0.25`, `phase_b_quiz_pct=0.22`, `corner_margin_px=32`, `chroma_similarity=0.10`, `chroma_blend=0.06`. `validate_brief` requires both clip paths exist + percentages in (0,1] + non-negative int margin when an outro is present. `render_brief` additionally enforces `outro_state.duration ≥ 1.5 s` at render time (fails loud — no silent truncation of Phase A).

**ШАБЛОН clip audio is dropped** — only HeyGen voice-over plays through the outro.

`compose()` receives `outro_clothes_overlays` and `outro_quiz_overlays` as non-None Path lists of length N when any outro state is present, or `None` when there is no outro. Non-outro states get sentinel `-1` in `FilterInputs.outro_clothes_idxs` / `outro_quiz_idxs` and contribute no `-i` to the argv.

## Global reel speedup (ADR-016, 2026-05-19)

`Brief.compositor.speedup: float = 1.0` — uniform retime of the composited reel. Default 1.0 means no behavior change. Domain `[1.0, 2.0]` (single `atempo` is exact only at ≤ 2.0; slow-down rejected).

### The seam: post-process inside `build_compose_argv`

The retime is applied **inside `build_compose_argv`, after `build_filter_complex` returns** and before `cmd` is constructed. `build_filter_complex`'s signature and output are never modified. When `speedup == 1.0` nothing is appended and no `-map` target changes — the emitted graph and argv are byte-identical to the pre-feature output, so all existing baseline fixtures stay green. This invariant is regression-guarded by `test_speedup_default_is_byte_identical_noop`.

When `speedup != 1.0`:

**Video** — append one filter consuming `[vout]` (the label already produced by the `last=True` overlay chain):
```
;[vout]setpts=PTS/{speedup}[voutspd]
```
Rewrite `-map "[vout]"` → `-map "[voutspd]"`.

**Audio — two cases depending on SFX:**

1. **SFX enabled** — `amix=...[aout]` exists in `fc`; argv already maps `-map "[aout]"`.
   Append `;[aout]atempo={speedup}[aoutspd]`; rewrite map → `-map "[aoutspd]"`.

2. **SFX disabled** — no audio filter exists in `fc`; argv maps the raw stream `-map "{bg_idx}:a:0"`.
   Inject `;[{bg_idx}:a:0]atempo={speedup}[aoutspd]` into `fc` and rewrite the map → `-map "[aoutspd]"`.

**Duration** — `-shortest` is sufficient; no `-t` is needed. Both mapped streams shrink by the same factor, so `-shortest` bounds the output correctly. Verified by the `RUN_FFMPEG=1` smoke: base 33.800 s → speedup=1.5 → 22.560 s (delta 27 ms).

**Sync** — `setpts=PTS/S` (video) + `atempo=S` (audio) retime the entire composited output uniformly. SFX `adelay` values, transition `enable=` windows, and burned captions are baked into the chain before `[vout]`, so they compress proportionally and stay in A/V sync.

### Validation

`validate_brief` rejects `speedup > 2.0` and `speedup < 1.0` with a clear error. The `smm render --speedup` CLI override is additionally range-checked in `render_brief` because a CLI override bypasses `validate_brief` (which only sees the persisted brief value).

### CLI surface

- `smm render brief.yaml --speedup 1.25` — per-render override (does not persist).
- `smm reel script.txt --speedup 1.25` — persisted into the generated `brief.yaml`; reproducible on re-render.

### Scope

Standard reel only. Format-2's hardcoded `SPEED = 1.25` constant (baked into its `filter_complex` pass) is deliberately left untouched — its frame-verified baselines depend on the exact constant.

The mid-pipeline `audio_speedup` (atempo injected by `silence_trim`, stored in `Brief.source.artifacts.audio_speedup`) is superseded by this knob. Leave it at its default (`1.0`) for new work; it remains in the codebase for back-compat but is no longer recommended.

## Out of scope

- Audio normalization on the SFX library (assume sources are already leveled).
- Custom transition authoring (users write graph fragments) — v1 ships the four named transitions only.
- Per-cue text animation (e.g., kinetic typography for the `feels {adj}` line) — extension hook exists but no implementation.

## v1 implementation (2026-05-05)

The v1 scope covers R3 (model row sizing) + SFX (audio mix only) + recolor wiring. Visual transition variety was deferred from v1 and implemented in sub-spec 06b (2026-05-06). See `docs/superpowers/specs/2026-05-05-smm-sub-spec-06-v1-scope.md` for the v1 brainstorm decisions.

**Landed:**

- **R3:** `ModelRowConfig` defaults bumped to `slot_w=460, slot_h=700, overlap=0.35, y_offset=60`. Caption-Y derives from `canvas_h - slot_h - y_offset - 220` via `smm.render_pipeline._caption_y_for_row`.
- **R5 (SFX only):** `src/smm/compositor/sfx.py` enumerates `assets/smm/sfx/whoosh_*.mp3`, picks one sample per state-boundary deterministically (`boundary_idx % len(library)`), and the ffmpeg filter graph mixes them at the configured volume (default `-10 dB`). The `amix` node uses `normalize=0` so the bg VO is not auto-attenuated by the 1/N divide (post-merge fix; without it a 3-boundary reel cuts VO by ~12 dB). Hard-fails with `CompositorError` when `brief.compositor.sfx.enabled=True` but the library is missing/empty.
- **Recolor wiring:** `render_brief` now calls `recolor_for_segment(spec.base, spec.contrast, 4)` per non-outro state (via injectable `recolor_fn`). The `--legacy-rng` flag preserves the old `Random(42).sample(cutouts, k=4)` path but no longer claims POC byte-equivalence (R3 sizing changed pixel layout). The dead `_stable_seed` helper was removed.

**Post-merge tech-review findings (tracked for cleanup branch `smm-compositor-cleanup`):**

- *C2:* Orchestrator path (`smm reel`) collapses every `OrchestratorError` → exit 1, swallowing the new `RecolorError → 5` / `CompositorError → 6` codes that `smm render` exposes. Architectural fix: preserve `cause` through `_run_stage` and re-map in `cli_reel`.
- *I1:* Overlay PNG cache (`assets/smm/combo_overlays/state_NN_front.png`) is keyed by index, not `(base, contrast, kind)`. Editing a brief's `base` / `contrast` and re-running `smm render` composites stale recolored cutouts onto fresh back cards. Fix: hash spec identity into the filename, OR add `--rebuild-overlays` to `smm reel`.
- *I2:* No real-ffmpeg gated smoke for the SFX path. C1 (the amix-attenuates-VO bug) was invisible to unit tests; would have surfaced under `RUN_FFMPEG=1` end-to-end. Add a 5s 2-state, 1-boundary smoke with a stub whoosh fixture.
- *I3:* Whoosh fires at `state_specs[i+1].start_s` exactly — middle of the visual cross-fade. Subjective but worth re-evaluating: shifting to `start_s - transition_s/2` aligns the whoosh peak with the visual midpoint.

**Deferred (future sub-spec):**

- `light_leak` transition factory (requires pre-rendered PNG sequence at `assets/smm/sfx/light_leak/*.png`).
- `zoom_in` transition factory.
- Variable `slot_count` in the model row.
- Structural cache-key rework (`red__black/01.png` → `red__black__M-<model>__v<prompt_version>/01.png`).
- Audio normalization on the SFX library (assume samples are pre-leveled).
- Brief-level validation of `sfx.volume_db` (range guard, `0` = unity-gain footgun) and `model_row` numeric ranges.
- Single source of truth for `transition_s` / `sfx_volume_db` defaults (currently 4 places).
- Caption_y silent-clamp guard (`slot_h + y_offset + 220 > canvas_h` silently overlaps row at y=0).
