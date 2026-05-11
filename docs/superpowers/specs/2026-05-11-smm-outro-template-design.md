# SMM outro template — design

**Date:** 2026-05-11
**Status:** Draft, awaiting user review
**Scope:** Replace FB7's static-PNG end-card layers with a 2-phase video composition driven by two pre-split ШАБЛОН clips. Retires `EndcardConfig` / `render_endcard_mockup_state` / `render_endcard_hero_state` / `_sample_hero_for_outro`.

## Context

FB7 (merged 2026-05-08 at `f903e78`) introduced a static end-card composition for the outro state: a fixed mobile-mockup PNG on the left and a recolored model cutout PNG on the right, both painted on top of the speaking avatar. That landed as scaffolding while we figured out the right end-card visual language.

The 2026-05-11 demo review concluded the static composition is wrong for these reels. The reference asset `assets/smm/ШАБЛОН.mp4` (5.2 s, HEVC, 1080×1920) is itself a two-phase animated end card:

- **Phase 1** (0 → ~1.5 s, white background): "ready to build / your signature style?" + an animated clothes flatlay collage.
- **Phase 2** (~1.5 → 5.2 s, chroma-green background): a "Meet Jennifer" quiz card with a fade through several quiz screens, ending in a "Follow / and don't forget to follow my page" pill.

The new design treats those two phases as the actual end card, played as live video clips on top of the existing speaking-avatar layers — not as flattened PNGs. Recolored model cutouts no longer appear in the outro at all.

## Asset prep (already done)

`assets/smm/ШАБЛОН.mp4` was split into two h264 yuv420p clips at frame 45 (t = 1.500 s, byte-clean transition between the white-bg clothes phase and the green-bg quiz phase):

```
assets/smm/endcard_clothes.mp4   1.500 s   45 frames   1080×1920 h264
assets/smm/endcard_quiz.mp4      3.701 s  111 frames   1080×1920 h264
```

Both files live in `assets/smm/` (gitignored — same handling as the source ШАБЛОН.mp4). They carry their original AAC audio tracks; the compositor drops them at render time.

## Hard rules this design honors

- **Layered video compositing is one ffmpeg `filter_complex` pass** (CLAUDE.md hard rule 2). The two new video layers slot into the existing graph; no per-clip Python video manipulation.
- **No silent fallbacks in SMM** (`src/smm/specs/00-architecture.md`). When an outro is present and either clip path is missing or unreadable, the whole render fails.
- **Strictly additive brief schema changes** for backward compat. The old `EndcardConfig` block is *removed* (not deprecated alongside) — see "Migration" below for why this is acceptable.
- **No `ffmpeg-python`** (ADR-001). The new layers reuse the existing argv-list compositor.

## Composition

```
Outro state runs from outro_start_time for outro_duration_s seconds.
Internally split into two phases:

  PHASE A   t = 0 → 1.5 s of outro   (fixed by clothes-clip duration)
    z-order, bottom → top:
      L0  blurred speaker bg            (existing layer)
      L1  endcard_clothes.mp4           full canvas 1080×1920, native scale
      L2  speaker @ 25% width PiP       bottom-right corner, 32 px margin

  PHASE B   t = 1.5 s → outro_end       (capped at clip duration 3.701 s)
    z-order, bottom → top:
      L0  blurred speaker bg            (existing layer)
      L1  endcard_quiz.mp4 + chromakey  22% width, bottom-left, 32 px margin
                                         chromakey=green:similarity=0.10:blend=0.06
                                         duration = min(3.701, outro_remainder)
                                         if clip ends before outro: layer disappears,
                                         L0+L2 fill the gap
      L2  speaker @ full natural size   same scale as the main segments
```

Audio: the AAC tracks on the two end-card clips are **dropped**. Only HeyGen voice-over plays through the outro.

## Brief schema

`Brief.compositor.endcard: EndcardConfig | None` is **replaced** by `Brief.compositor.outro_template: OutroTemplateConfig | None`.

```python
# src/smm/brief.py
@dataclass
class OutroTemplateConfig:
    clothes_clip_path: Path | None = None
    quiz_clip_path:    Path | None = None
    phase_a_pip_pct:    float = 0.25     # speaker PiP width / canvas width, range (0, 1]
    phase_b_quiz_pct:   float = 0.22     # quiz overlay width / canvas width, range (0, 1]
    corner_margin_px:   int   = 32       # safe-area inset for both corner overlays
    chroma_similarity:  float = 0.10     # ffmpeg chromakey "similarity" param
    chroma_blend:       float = 0.06     # ffmpeg chromakey "blend" param
```

YAML form:

```yaml
compositor:
  outro_template:
    clothes_clip_path: "assets/smm/endcard_clothes.mp4"
    quiz_clip_path:    "assets/smm/endcard_quiz.mp4"
    # phase_a_pip_pct, phase_b_quiz_pct, corner_margin_px,
    # chroma_similarity, chroma_blend → all use dataclass defaults
```

`validate_brief` requires, when `Brief.outro` is non-None:

1. `outro_template` is non-None.
2. Both clip paths are set, exist on disk, and ffprobe-readable.
3. `0 < phase_a_pip_pct ≤ 1.0` and `0 < phase_b_quiz_pct ≤ 1.0`.
4. `corner_margin_px ≥ 0`.
5. **Outro duration is at least 1.5 s** (so Phase A can play in full). Fail loud — "outro must be ≥ 1.5 s for the clothes phase to play in full". Cleaner than silently truncating Phase A. Note: at exactly `outro_duration_s == 1.5 s`, Phase B has zero duration and the outro is Phase-A-only; that is a valid (if unusual) configuration.

When `Brief.outro is None`, the outro_template block is silently ignored (matches the existing FB7 behavior for the no-outro case).

## Compositor changes

### 1. Video-clip overlay inputs

Today `build_compose_argv` only emits looped-PNG inputs:

```
-loop 1 -t {dur} -i {png_path}
```

Add support for windowed video inputs:

```
-itsoffset {phase_start_in_outro} -t {phase_duration} -i {clip_path}
```

The two end-card clips have known fixed durations (1.500 s and 3.701 s). Phase A always starts at outro_start_time + 0; Phase B always starts at outro_start_time + 1.5 s.

### 2. Filter chain

Per outro state, two new sub-graphs:

```
# Phase A clothes overlay (full canvas, native scale)
[clothes_clip:v]setpts=PTS-STARTPTS[clothes_v];
[<base>][clothes_v]overlay=x=0:y=0:enable='between(t,outro_start,outro_start+1.5)'[base_a];

# Phase B quiz overlay (22% width, bottom-left, chromakey)
[quiz_clip:v]
  setpts=PTS-STARTPTS,
  scale=W*phase_b_quiz_pct:-2,
  chromakey=green:phase_b_chroma_similarity:phase_b_chroma_blend
[quiz_v];
[base_a][quiz_v]
  overlay=x=corner_margin_px:y=H-h-corner_margin_px
         :enable='between(t,outro_start+1.5,outro_start+1.5+min(3.701,outro_duration_s-1.5))'
[base_b];
```

`W` and `H` are the canvas dimensions (1080×1920); ffmpeg evaluates them per overlay.

### 3. Speaker per-phase positioning

Today the speaker layer is rendered once at full natural scale and overlaid for every state, including outro. Phase A needs the speaker scaled to 25 % width and pinned to the bottom-right corner; Phase B and all non-outro states need the speaker at full natural scale.

Approach: split the speaker stream into two outputs (one for the PiP scale, one for the full-natural overlay) and gate each with `enable=` clauses.

```
[speaker_full]split=2[speaker_main][speaker_to_pip];
[speaker_to_pip]scale=W*phase_a_pip_pct:-2[speaker_pip];

# Speaker PiP — only during Phase A
[base_a][speaker_pip]
  overlay=x=W-w-corner_margin_px:y=H-h-corner_margin_px
         :enable='between(t,outro_start,outro_start+1.5)'
[stage_a];

# Speaker full — everywhere except Phase A
[stage_a][speaker_main]
  overlay=x=...natural...:y=...natural...
         :enable='between(t,0,outro_start)+between(t,outro_start+1.5,outro_end)'
[final];
```

Note: ffmpeg's `split` consumes the input stream once and produces N labeled outputs. The pre-fix syntax `[speaker_full]split[a][b]; [speaker_full]scale=...` would error — the stream can only be referenced again via one of split's outputs.

(The exact natural-position overlay parameters carry over unchanged from the current main-segment speaker overlay.)

### 4. `_spec_cache_key`

Outro state cache key adds:

```
outro_template = clothes_path|clothes_mtime|quiz_path|quiz_mtime
                |phase_a_pct|phase_b_pct|margin|chroma_sim|chroma_blend
```

This invalidates when any clip changes on disk or any tunable shifts. Replaces the FB7 `endcard=mockup_path|mtime|mockup_box|hero_box` payload.

Non-outro states drop the FB7 endcard payload entirely (no replacement needed). The digest will change for all specs as a result — re-pin `test_spec_cache_key_includes_row_v2_marker` and `test_sample_models_pinned_output_for_known_spec` after wiring up.

## Migration: FB7 endcard removal

The FB7 end-card composition was only ever used by the demo brief at `assets/smm/tmp/demo_run/brief.yaml` and the in-flight `briefs/full_color_combos.yaml`. No production reels shipped against it. Therefore the migration is a clean replace, not a deprecation:

**Delete** (whole file or specific symbols):
- `EndcardConfig` dataclass and validation in `src/smm/brief.py`
- `render_endcard_mockup_state` and `render_endcard_hero_state` in `src/smm/overlays/compose_state.py`
- `_sample_hero_for_outro` in `src/smm/render_pipeline.py`
- `FilterInputs.endcard_mockup_idxs` and `endcard_hero_idxs` in `src/smm/compositor/ffmpeg_graph.py`
- All `endcard_*` argv-construction code in `compose()` / `build_compose_argv()`
- Endcard hashing in `_spec_cache_key`
- The orphan static asset `assets/smm/endcard_mockup.png` — leave on disk (no code path references it; user can `rm` later if they want)

**Update** the two existing briefs that reference `endcard:`:
- `briefs/full_color_combos.yaml` — swap `compositor.endcard` → `compositor.outro_template` with the new clip paths
- `assets/smm/tmp/demo_run/brief.yaml` — same swap

## Test impact

| File | Change |
|---|---|
| `tests/test_smm_brief.py` | Delete 6 FB7 endcard schema+validation tests. Add 8 new tests for `OutroTemplateConfig` (defaults, explicit, validate-clip-paths-set, files-must-exist, percent-bounds, margin-bounds, outro-min-duration, ignored-when-no-outro). |
| `tests/test_smm_compose_state.py` | Delete 6 FB7 PNG-layer renderer tests (no static endcard PNGs anymore). |
| `tests/test_smm_render_pipeline.py` | Delete 4 `_sample_hero_for_outro` tests + 2 endcard cache_key tests. Add 2 new e2e tests for outro_template kwargs flowing into `compose()`, plus 1 test that the cache key changes when each tunable changes. |
| `tests/test_smm_compositor_graph.py` | Replace endcard FilterInputs fields and overlay-chain tests with video-input fields (`outro_clothes_idx`, `outro_quiz_idx`) and new chain tests covering the two video overlays + chromakey + per-phase speaker `enable=` clauses. |
| `tests/test_smm_render_pipeline_random_models.py` | Re-pin cache-key digest (drops FB7 payload). |
| **New** `tests/test_smm_outro_template.py` (optional) | Could host integration tests for the outro branch end-to-end. Decide during plan-writing — may be cleaner to spread across the existing files. |

Real-ffmpeg smoke tests (gated by `RUN_FFMPEG=1`):
- One smoke that renders a short reel with an outro and verifies the output mp4 has the expected duration + no green pixels in the final outro frame (chromakey applied).

## Open items deferred to plan phase

- Exact ffmpeg filter graph syntax for the per-phase speaker `enable=` clauses (esp. handling of multiple disjoint windows). May need `enable='not(between(t,outro_start,outro_start+1.5))'` for the full-speaker case rather than a `+`-disjunction. Validate during implementation.
- Whether to add a brief-level `outro_template_enabled` toggle (when False, no outro overlays; bg+speaker only). YAGNI by default — the user can always omit `outro_template` from the brief and let validation fail loudly, or set the outro itself to None.
- Cleanup of the orphan `assets/smm/endcard_mockup.png`. Leaving on disk for now; user can decide later.
- Whether the natural-scale speaker overlay coordinates differ between the main segments and Phase B. They should be identical; if a regression appears, the compositor may need to share a single overlay-position helper.

## Acceptance criteria

A reel rendered against `assets/smm/tmp/demo_run/brief.yaml` (with the brief migrated to `outro_template`) using `--rebuild-overlays` should:

1. Show the speaking avatar throughout the body.
2. At outro start: avatar shrinks to a small bottom-right corner thumbnail; the clothes flatlay animation plays full-canvas behind/around it for 1.5 s.
3. At outro_start + 1.5 s: avatar pops back to full natural size; a small chroma-clean (no green) "Meet Jennifer" / "Follow" quiz card appears in the bottom-left corner; both continue until the outro ends or the quiz clip runs out.
4. No FB7-style static mockup PNG or recolored model cutout appears anywhere in the outro.
5. Total outro duration matches the brief's `outro_duration_s` exactly (no overrun, no premature cut of speaker).
