# SMM demo-feedback bundle 2 — design

**Date:** 2026-05-08
**Status:** Draft, awaiting user review
**Scope:** Three demo-feedback findings from 2026-05-08 — end-card overlay (FB7), more aggressive pause cutting + brief-configurable speedup (FB8), and uniform model-row alignment (FB9).

## Context

After the 2026-05-06 demo, a fresh review of the produced reels and the user-supplied reference assets surfaced three independent issues. Two reference videos were provided alongside the feedback:

- `assets/smm/df221f59890e4c53a6c9d33ddf078cf1.MOV` (24.7 s, 720×1280) — a finished reel in the target style. The body of the reel matches what our pipeline already produces; the **ending** (~22 s onward) is materially different from ours: a floating mobile-app screenshot beside the speaking avatar, with bold yellow CTA text overlays driven by the avatar's speech ("take the QUIZ", "link in BIO").
- `assets/smm/ШАБЛОН.mp4` (5.2 s, 1080×1920, HEVC, chroma-green background) — an end-card overlay template. The green channel is meant to be keyed out so that the floating UI elements (mobile profile mockup, "Following ↓" pill, baked-in captions, a beige-outfit model still) appear on top of the speaking avatar. ШАБЛОН demonstrates the **idea** rather than being a literal drop-in asset; we rebuild the same visual structure in our own renderer using the operator-supplied mockup PNG, the same recolored cutout pool already used for the body of the reel, and the avatar's outro speech.

The three changes are independent of each other: each can ship alone and be reverted alone. They share one bundle because they all came from the same demo review.

## Hard rules this design honors

- **Layered video compositing is one ffmpeg `filter_complex` pass** (CLAUDE.md hard rule 2). New end-card layers slot into the existing graph; no new per-clip ffmpeg subprocess work.
- **No silent fallbacks in SMM** (`src/smm/specs/00-architecture.md`). When an outro is present and the end-card mockup PNG is missing, the whole render fails.
- **Strictly additive brief schema changes.** New fields default such that existing committed briefs keep working without edits.
- **No `ffmpeg-python`** (ADR-001). The new layers reuse the existing argv-list compositor.
- **Subprocess + filter_complex** for everything ffmpeg.

## Feature 1 — End-card overlay (FB7)

### Goal

Replace the current text-only outro CTA with a ШАБЛОН-style end card: speaking avatar in the background, a fixed mobile-mockup PNG on the left, one full-body recolored model on the right. The avatar's HeyGen audio carries the CTA copy; no rendered text overlays in the end card.

### Current state

- `Brief.outro: Outro | None` exists with `cue_range`, `text`, `cta_subtitle`.
- During an outro state, the compositor's "outro branch" turns off the four normal layers (left card, right card, caption, models row) and renders a single text CTA via `render_cta_state` in `src/smm/overlays/compose_state.py:67-90` and `:211-230`.
- `cta_idxs` in `FilterInputs` (`src/smm/compositor/ffmpeg_graph.py:39`) carries the per-state CTA overlay path; non-outro states have sentinel `-1`.

### New behavior

The outro branch composites two new layers on top of the speaking avatar — `endcard_mockup` and `endcard_hero` — and renders no text overlay. Non-outro states are unchanged.

#### Brief schema additions

A new optional `endcard` block on `Brief.compositor`:

```yaml
compositor:
  endcard:
    mockup_path: "assets/smm/endcard_mockup.png"   # absolute or repo-relative
    mockup_box: [60, 380, 580, 1480]                # [x0, y0, x1, y1] in canvas coords
    hero_box:   [560, 480, 1020, 1920]              # [x0, y0, x1, y1] in canvas coords
```

Defaults (when `endcard` is omitted entirely):

```python
DEFAULT_ENDCARD_MOCKUP_BOX = (60, 380, 580, 1480)
DEFAULT_ENDCARD_HERO_BOX   = (560, 480, 1020, 1920)
```

Boxes mirror ШАБЛОН's framing: mockup on the left half (vertically centered slightly above middle), hero bottom-anchored on the right half. Boxes are in canvas-pixel coordinates on the 1080×1920 working canvas.

#### Validation

`validate_brief()` adds the following checks (only when `brief.outro is not None`):

1. `compositor.endcard` block is present (KeyError → `BriefValidationError` "outro present but `compositor.endcard` missing").
2. `mockup_path` resolves to an existing file relative to CWD (operator-supplied path semantics, consistent with brief paths). Missing file → `BriefValidationError`.
3. Both boxes are 4-tuples of ints with `0 ≤ x0 < x1 ≤ 1080` and `0 ≤ y0 < y1 ≤ 1920`. Otherwise → `BriefValidationError`.

When `brief.outro is None`, the `endcard` block is ignored entirely (it's harmless metadata).

#### Layer rendering

`compose_state.py` gets two new functions and loses one:

- `render_endcard_mockup_state(spec, *, mockup_path, mockup_box, canvas_size) -> Image.Image` — for non-outro states, returns a fully transparent canvas. For outro states, opens the mockup PNG, fits-inside the `mockup_box` (preserve aspect, center within the box), pastes onto a transparent canvas at the box position. RGBA.
- `render_endcard_hero_state(spec, *, hero_cutout, hero_box, canvas_size) -> Image.Image` — for non-outro states, returns transparent. For outro states, opens the hero cutout (already alpha-bbox-cropped by the recolor pipeline), scales so the visible body fits inside `hero_box` height (uniform-body-height per Feature 3 below), bottom-anchors at `hero_box[3]`, and centers horizontally on `(hero_box[0] + hero_box[2]) // 2`. RGBA.
- `render_cta_state` is **removed**, along with its callers, the `cta_*.png` artifact path in `render_pipeline.py:225`, the `cta_paths` list, the `cta_overlays` parameter to `compose()`, and the `cta_idxs` channel in `FilterInputs`.

The ffmpeg graph's z-order chain becomes (`ffmpeg_graph.py:385-426`):

```
bg → left_card → right_card → speaker → caption → models_row → endcard_mockup → endcard_hero → vout
```

For non-outro states, `endcard_mockup` and `endcard_hero` overlay-chain entries are skipped via the same `-1` sentinel pattern (`_emit_layer_inputs(..., skip_for_kind="non-outro")`). For outro states, the four normal layers are skipped (existing pattern preserved).

#### Hero cutout selection

The hero is one entry from the **same recolored pool used by the last segment of the brief**. Implementation lives in `render_pipeline.py`:

```python
last_segment = brief.segments[-1]
hero_pool = active_recolor_fn(last_segment.base, last_segment.contrast, brief.compositor.model_pool_size)
hero_path = _sample_hero_for_outro(outro_spec, pool=hero_pool, model_row=brief.compositor.model_row)
```

`_sample_hero_for_outro` is a sibling of `_sample_models_for_state` that picks **one** path deterministically using the outro spec's `_spec_cache_key` digest as the seed. Same outro spec → same hero on every re-render.

Cost: one extra recolor-pool lookup. With the existing cache, this is a zero-cost cache hit on second-and-later runs of any given (base, contrast) pair. First-run cost adds N image-edit calls only if the last segment's combo wasn't already cached; in practice the orchestrator pre-bakes all segment combos so the outro reuses cached cutouts.

#### Cache key invalidation

`_spec_cache_key` in `render_pipeline.py:51-96` currently hashes outro copy (`outro_text`, `outro_cta_subtitle`) into the digest for outro states. With CTA text rendering removed, those fields no longer affect the rendered overlay PNGs — but they DO still appear in the brief and affect HeyGen audio (the avatar speaks the outro text). We **stop hashing outro copy** into the overlay key (no behavioral effect on overlay PNGs) and **start hashing endcard fields**: `mockup_path` (path string + mtime), `mockup_box`, `hero_box`. This is one literal `f"endcard=..."` line in the payload, appended only when `is_outro`. Any change to those fields invalidates the corresponding outro overlay PNGs deterministically.

Composes cleanly with Feature 3's `row_v2=1` marker: Feature 1's line is conditional on `is_outro`, Feature 3's line is unconditional. They share the same `payload` list but never collide.

### Failure modes

| Trigger | Outcome |
|---|---|
| `outro` set, `compositor.endcard` missing | `BriefValidationError` at `validate_brief` |
| `mockup_path` doesn't resolve | `BriefValidationError` at `validate_brief` |
| Boxes malformed (wrong arity, out of canvas bounds) | `BriefValidationError` at `validate_brief` |
| Recolor for last-segment combo fails for hero pool | `RecolorError` propagated; whole render fails |
| Mockup PNG corrupt / unreadable | `RuntimeError` from PIL `Image.open`; whole render fails |

### Test plan

New unit tests:

- `test_endcard_validation_*` — outro requires `compositor.endcard`; missing file fails; malformed boxes fail; valid case loads cleanly.
- `test_render_endcard_mockup_state_outro` — outro state produces a layer with the mockup PNG positioned at `mockup_box`; non-outro state produces transparent canvas.
- `test_render_endcard_hero_state_outro` — outro state produces a layer with the hero cutout bottom-anchored at `hero_box`; non-outro state produces transparent canvas.
- `test_sample_hero_for_outro_deterministic` — same outro spec + same pool → same hero pick on multiple invocations; differing outro specs → different picks where pool > 1.
- `test_filter_complex_outro_endcard_layers` — generated `filter_complex` graph for an outro state references the two new overlay slots and not `cta`.

Existing tests touched:

- `test_render_pipeline_outro_state_writes_one_png` → updated to expect mockup + hero PNGs (two writes), no CTA PNG.
- Any test importing `render_cta_state` is updated; the symbol is removed.

Gated tests (`RUN_FFMPEG=1`):

- `test_endcard_real_ffmpeg_smoke` — produce a 2-state reel (one segment + outro) with a fixture mockup + fixture cutout pool; assert the rendered MP4 has the mockup pixel-color present in the outro frame at the expected canvas coordinates.

## Feature 2 — Pause cutting + brief-configurable speedup (FB8)

### Goal

Cut shorter pauses by default, and let operators tune both the silence-trim parameters and the audio-speedup multiplier per reel via the brief.

### Current state

- `silence_trim` in `src/smm/source_prep/silence_trim.py:352-365` defaults `threshold_db=-30.0`, `min_silence_s=0.4`, `audio_speedup=1.0`.
- The orchestrator (`src/smm/orchestrator.py:101-128`) calls `trim_silence` with these defaults; `audio_speedup` is forwarded from a top-level orchestrator parameter that the CLI plumbs from `--audio-speedup`.
- The brief carries no record of which trim parameters were applied.

### New behavior

#### Default change

`silence_trim.trim_silence` default for `min_silence_s` shifts from `0.4` to `0.2`. Threshold stays `-30.0`. This single edit is the core "cut shorter pauses" lever.

#### Brief schema addition

New `Brief.source_prep` block (parallel to `Brief.compositor`):

```yaml
source_prep:
  min_silence_s: 0.2          # optional
  threshold_db: -30.0         # optional
  audio_speedup: 1.15         # optional
```

Defaults when the block is omitted: `(0.2, -30.0, 1.0)` — i.e. unchanged trim, no speedup, matching the new `silence_trim` defaults.

`SourcePrepConfig` lives next to `CompositorConfig` in `src/smm/brief.py`; a frozen dataclass with three fields. Loaded by `load_brief()` from `d.get("source_prep", {})`.

Validation bounds:

- `min_silence_s`: `0.05 ≤ x ≤ 2.0`
- `threshold_db`: `-60.0 ≤ x ≤ -10.0`
- `audio_speedup`: `0.5 ≤ x ≤ 2.0` (matches `atempo`'s safe single-pass range)

Out-of-range → `BriefValidationError`.

#### Wiring

There are two entry points that need to honor the brief's `source_prep`:

1. **`smm reel` (orchestrator)** runs HeyGen → `trim_silence` → `extract` → `render_brief`. Trim happens **before** the brief exists for a fresh reel. The new flow:
   - If the canonical brief path (`<run_dir>/brief.yaml`) already exists from a prior partial run, **read its `source_prep` block** and use those values for the trim. Otherwise use CLI defaults.
   - After the trim runs, the **extractor** stamps the applied `(min_silence_s, threshold_db, audio_speedup)` values into the new brief's `source_prep` block. The brief is now reproducible: re-running the orchestrator with the same script and the same brief on disk yields the same trim.

2. **`smm render` (pure render)** does **not** re-trim. The brief's `source_prep` block is read-only / informational at this stage. If an operator edits `audio_speedup` and runs `smm render`, the source MP4 stays as-is. This is intentional — re-trimming requires the un-trimmed source to be available, which would mean threading additional state through the brief and is not worth the complexity for v1. To re-trim, run the orchestrator. (See **Out of scope** below.)

#### CLI surface

The orchestrator's `--audio-speedup` and any future `--min-silence-s` / `--threshold-db` flags **override** the brief's values when explicitly passed. Resolution order (highest → lowest):

1. CLI flag if explicitly passed.
2. Brief's `source_prep` block if a brief exists at the canonical path.
3. Hardcoded default.

#### Cache invalidation

The recolor cache and overlay cache key off `(base, contrast)` and overlay spec content — not source-prep parameters. `audio_speedup` is applied **after** HeyGen by `atempo` inside `silence_trim` (see `silence_trim.py:299-307`); the HeyGen audio itself is unchanged. But the trimmed audio's duration *is* changed, so `silence_trim` re-times the SRT cues onto the trimmed-and-sped-up timeline. Different cue timestamps → different state-spec timestamps → different overlay cache keys. The invalidation happens through ordinary content-hashing of the spec; no source-prep-aware key needed.

### Failure modes

| Trigger | Outcome |
|---|---|
| `min_silence_s` out of range | `BriefValidationError` |
| `threshold_db` out of range | `BriefValidationError` |
| `audio_speedup` out of range | `BriefValidationError` |
| Trim ratio above `max_remove_ratio` (existing safety) | `TrimError` — unchanged |

### Test plan

New unit tests:

- `test_source_prep_config_defaults` — omitted block → `(0.2, -30.0, 1.0)`.
- `test_source_prep_config_validation` — out-of-range values raise.
- `test_source_prep_round_trip` — load brief, mutate source_prep, save, reload, values preserved.
- `test_orchestrator_reads_brief_source_prep` — when brief exists at canonical path, orchestrator uses brief's values for trim (test injects a fake `trim_silence` to assert the kwargs).
- `test_orchestrator_cli_overrides_brief` — explicit `--audio-speedup` overrides brief.

Existing tests touched:

- `test_silence_trim_defaults` (any test asserting `min_silence_s=0.4`) → updated to 0.2.

Gated tests (`RUN_FFMPEG=1`):

- `test_source_prep_real_speedup_smoke` — small fixture reel with `audio_speedup=1.15`, assert ffprobe duration drops by the expected ratio.

### Out of scope (future)

Allowing `smm render` to re-trim when the brief's `source_prep` differs from what was applied. This would require:
- Storing the un-trimmed source path alongside the trimmed one in `Brief.source.artifacts`.
- A "trim is stale" check in `render_brief` that compares brief `source_prep` to a stamp on the trimmed source.
- A re-trim path inside `render_brief`.

Estimated half-day of work. Defer until an operator explicitly asks for it.

## Feature 3 — Uniform model-row alignment (FB9)

### Goal

In the current model row, all four cutouts bottom-anchor to roughly the same line, but heads land at very different heights (because each cutout has different proportions). The user wants both heads and feet aligned across the row.

### Current state

`render_models_row` in `src/smm/overlays/compose_state.py:100-135`:

```python
m = Image.open(p).convert("RGBA")
m.thumbnail((slot_w, slot_h), Image.LANCZOS)     # fit inside, aspect preserved
alpha_bbox = m.split()[-1].getbbox()
if alpha_bbox is not None:
    m = m.crop(alpha_bbox)
center_x = step * (i + 1)
x = center_x - m.size[0] // 2
y = y_top + (slot_h - m.size[1])                  # bottom-anchor only
_alpha_paste(canvas, m, (x, y))
```

After alpha-bbox crop, each cutout has a different `m.size[1]` (visible body height). Bottom-anchoring puts feet at the same Y but heads scatter by tens of pixels. Direct visual confirmation: `assets/smm/combo_overlays/state_02_94c89f20_models_row.png` shows ~80–100 px head-Y spread across four entries.

### New behavior

Reorder operations: alpha-bbox crop **first**, then resize so the visible body height equals `slot_h` exactly. Both heads and feet land on shared Y lines.

```python
MAX_UPSCALE = 2.0

m = Image.open(p).convert("RGBA")
alpha_bbox = m.split()[-1].getbbox()
if alpha_bbox is None:
    continue                                        # skip fully-transparent cutout
m = m.crop(alpha_bbox)
desired_scale = slot_h / m.size[1]
scale = min(desired_scale, MAX_UPSCALE)             # clamp pathological upscales
target_w = max(1, round(m.size[0] * scale))
target_h = max(1, round(m.size[1] * scale))
m = m.resize((target_w, target_h), Image.LANCZOS)
center_x = step * (i + 1)
x = center_x - target_w // 2
y = y_top + (slot_h - target_h)                     # heads at y_top when target_h == slot_h
_alpha_paste(canvas, m, (x, y))
```

In the common path (no clamp), `scale == desired_scale`, so `target_h == slot_h` and `y == y_top` — heads share `y_top`, feet share `y_top + slot_h`. Width is whatever the source's body proportions dictate. Adjacent slots may overlap horizontally; this is acceptable and matches the look of the reference MOV.

The upscale clamp protects against degenerate inputs (e.g. a head-only crop that would otherwise be inflated 5× to fill the slot). When the clamp engages, `target_h < slot_h` — the cutout is smaller than the slot, bottom-anchored via `y = y_top + (slot_h - target_h)`. Its head sits below `y_top` and its feet still share `y_top + slot_h`. This is rare for the curated pool but cheap insurance against bad inputs.

### `overlap` parameter retirement

`render_models_row`'s `overlap` argument has been a no-op since the 4-card layout overhaul (see comment at `compose_state.py:115-117`). It stays in the function signature and `ModelRowConfig.overlap` stays in the brief schema for back-compat — neither is read in the new layout code. Documented as deprecated; deletable in a future cleanup.

### Cache invalidation

`_spec_cache_key` in `render_pipeline.py:84-96` already includes `slot_w, slot_h, overlap, y_offset` in its payload. The new layout interprets `slot_h` differently (exact body height instead of max bounding height), so cached `_models_row.png` files are visually stale even though their cache keys match. Bump the row layout version: append `"row_v2=1"` to the key payload. One literal-string addition; deterministically invalidates every existing cached row PNG.

### Failure modes

None new. `getbbox() is None` is now a skipped entry instead of a crash (current behavior is undefined since the subsequent crop returns the original image).

### Test plan

New unit tests:

- `test_models_row_uniform_body_height` — given fixture cutouts with varying dimensions, the rendered row has all four pasted images with `target_h == slot_h` (read alpha bboxes of the rendered PNG's slots).
- `test_models_row_heads_aligned` — head Y of every entry equals `y_top` (within ±1 px of resize rounding).
- `test_models_row_feet_aligned` — foot Y of every entry equals `y_top + slot_h` (within ±1 px).
- `test_models_row_upscale_clamp` — given a tiny-bbox cutout, the rendered width is ≤ 2× the original cropped width.
- `test_models_row_skips_empty_alpha` — fully-transparent input doesn't crash; entry is skipped.
- `test_spec_cache_key_includes_row_v2` — adding `row_v2=1` to the digest payload changes existing test fixtures' expected keys (regression fixture is updated as part of this commit).

Existing tests touched:

- `test_sample_models_pinned_output_for_known_spec` — recompute the pinned key now that `row_v2=1` is in the digest. Re-pin the fixture once.
- Any test asserting bottom-anchored layout pixel coords → updated to head-aligned coords.

## Implementation order

The three features are independent. Recommended order (smallest blast radius first):

1. **Feature 3** (model row) — pure rendering change, contained to `compose_state.py` + cache key. Visual regression caught by re-pin tests.
2. **Feature 2** (pause + brief speedup) — touches `silence_trim`, `brief.py`, `orchestrator.py`. No layout change. `RUN_FFMPEG=1` smoke validates default change.
3. **Feature 1** (end card) — largest surface: `compose_state.py`, `compositor/ffmpeg_graph.py`, `render_pipeline.py`, `brief.py`, plus new asset wiring. Removes the `cta_*` channel.

Each feature can be its own branch, its own PR, its own review pass.

## Open questions / explicit deferrals

- **End-card layout boxes**: defaults proposed match ШАБЛОН framing visually. If the user wants tighter or looser framing after seeing the first render, the boxes are brief-editable without code changes.
- **Speedup re-trim from `smm render`**: deferred (see Feature 2 "Out of scope").
- **Hero pool source**: tied to last segment's `(base, contrast)`. If the reel has only one segment, this is also the first segment — fine. If a future change makes the outro use a different palette, this rule needs revisiting.

## Non-goals

- Adding multi-phase outro animation (e.g. ШАБЛОН's "Following ↓" pill phase). Single-phase end card with mockup + hero is v1.
- Procedurally generating the mobile mockup. Operator supplies one fixed PNG.
- Supporting chroma-keyed video templates as a generic compositor input (we rebuild the same idea in PIL/ffmpeg-overlay; we do not add a `colorkey` filter to the graph).
- Person/face detection for cutout alignment. Alpha-bbox-based uniform-height is sufficient for the curated pool.
