# Sub-spec 06 — v1 implementation scope

**Date:** 2026-05-05
**Parent spec:** `src/smm/specs/06-compositor.md`
**Branches off:** `main` HEAD `a7661e8`
**Prior context:** sub-spec 05 merged `f9364f9` (recolor pipeline + cache shipped but not wired); post-merge tech-review fixups `258a4d6` + `a7661e8`.

This document records the scope decisions locked during brainstorming on 2026-05-05. The existing `06-compositor.md` spec captures the full ambition; this doc carves the v1 subset and lists what is intentionally deferred.

## Goal

Close the loop on sub-spec 05 — the recolor pipeline produces PNGs into a cache that nothing reads. v1 of sub-spec 06 makes those cached cutouts actually appear in the rendered reel, plus two adjacent improvements (bigger model row, segment-boundary SFX).

## Scope (v1)

### 1. R3 — bigger model row

Bump `ModelRowConfig` defaults in `src/smm/brief.py` to spec values:

| Field      | Before (POC) | After (v1) |
|------------|--------------|------------|
| `slot_w`   | `360`        | `460`      |
| `slot_h`   | `540`        | `700`      |
| `overlap`  | `0.28`       | `0.35`     |
| `y_offset` | `20`         | `60`       |

`slot_count` is **not** added to the brief schema — `n=4` stays hardcoded in render_pipeline (it's also the recolor `n`). Variable slot counts are deferred until a brief actually needs them.

Caption-Y collision: `compose_state.render_front_state` already accepts `slot_h` + `y_offset` as kwargs and positions the caption above the row. Verify rendered output looks correct with new defaults; adjust caption-Y rule in `compose_state` if needed (`caption_y = canvas_h - slot_h - y_offset - 220` per spec).

Snapshot fixtures (filter_complex string, compose argv, PNG md5 baselines) regenerate.

### 2. R5 — segment-boundary SFX (audio only, no transition variety)

Add audio-side SFX mixing when `brief.compositor.sfx.enabled = True`:

- One whoosh sample per segment boundary (between halfA/halfB of one segment counts as a boundary too — every state→state transition).
- Sample library at `assets/smm/sfx/whoosh_*.mp3` (3–5 files; user adds these out-of-band — pipeline does not generate them).
- Pick deterministically by `boundary_index % library_size`.
- Default volume `-10 dB` (configurable via `brief.compositor.sfx.volume_db`).
- Mix into the audio chain via `adelay` + `amix` filters (see existing pattern in `scripts/build_color_combos_ffmpeg.py` if applicable, otherwise build from spec).
- If `sfx.enabled = False` (default), no audio changes — backward-compatible.
- If `sfx.enabled = True` but library directory is missing or empty: raise `CompositorError` with actionable message. No silent fallback.

**Visual transitions stay as-is.** Current per-state alpha fade in/out (in `build_filter_complex`) does the visual job. The 4 named transition factories (`alpha_fade`, `slide_left`, `zoom_in`, `light_leak`) and the light_leak PNG sequence are deferred to a future sub-spec. `transitions.default` and `transitions.segment_boundary` brief fields stay informational in v1.

### 3. Recolor wiring

Replace the random-pool cutout selection in `src/smm/render_pipeline.py:108` with a call to `recolor_for_segment`. Wired **render-pipeline-side** (not orchestrator-side) so the `smm render` CLI gets recolor for free.

#### `render_brief` signature change

Add a `recolor_fn` injection parameter:

```python
RecolorFn = Callable[[str, str, int], list[Path]]
"""Type alias: (base, contrast, n) → list of recolored cutout PNG paths.
Production default: smm.recolor.recolor_for_segment.
Tests inject a stub returning fixture paths."""

def render_brief(
    brief_path: Path,
    out_path: Path,
    *,
    rebuild_matte: bool = False,
    rebuild_overlays: bool = False,
    legacy_rng: bool = False,
    recolor_fn: RecolorFn | None = None,   # NEW; default = recolor_for_segment
) -> Path:
```

#### Behavior

For each non-outro `StateSpec`:

- If `legacy_rng=True` (existing flag): keep the legacy random-pool path **unchanged** (POC byte-equivalence preserved).
- Else: call `recolor_fn(spec.base, spec.contrast, 4)` and use the returned paths as `seg_models` for `render_front_state`.
- Outro state: still uses `seg_models = []` (unchanged).

The `_stable_seed` function and the per-state RNG path are removed in the non-legacy branch (recolor returns deterministic paths from the cache, so RNG seeding is no longer needed). `_stable_seed` itself stays in the module (still consumed by the legacy path).

#### Test injection contract

Tests pass `recolor_fn=stub_recolor` where `stub_recolor` returns 4 fixture PNG paths. This keeps `test_smm_render_pipeline.py` and any new render_brief tests free of Gemini/RVM.

#### CLI surface

`smm render brief.yaml` exercises the recolor path by default. Cost surface (~$1 / 6-segment cold cache run, free thereafter) is documented in the existing spec docs and `--help`. No new CLI flags in v1 — `--no-cache` continues to mean per-run render artifacts only (the recolor cache at `assets/smm/recolored_cache/` is preserved across runs).

### 4. Structural cache-key rework — DEFERRED

Per f9364f9 tech review, the on-disk cache layout (`red__black/01.png`) does not include `gemini_model` or `prompt_version`, so model upgrades evict the prior model's PNGs. Reviewer recommended `red__black__M-<model>__v<prompt_version>/01.png`.

**Not in 06 v1.** Reasons:

- 06 already has 3 substantive workstreams (R3 + SFX + recolor wiring).
- `_PROMPT_VERSION` bump remains the v1 invalidation knob.
- A/B model rollouts are not a current need.
- Cache rebuild on model upgrade is ~$1 + ~5 min — tolerable.

Reconsider when/if A/B rollouts become a real workflow.

## Out of scope (deferred to future sub-spec)

- Visual transition variety (slide_left, zoom_in, light_leak factories).
- Light_leak PNG asset sequence at `assets/smm/sfx/light_leak/*.png`.
- Per-boundary transition override (currently global per reel).
- Variable `slot_count` in the model row.
- Structural cache-key rework (see Decision 4).
- Audio normalization on the SFX library (assume samples are pre-leveled).
- `prebake` CLI implementation (still a stub returning rc=2; lazy-fill via `smm reel` continues as the v1 workaround).

## Test surface

| Layer | What's added |
|---|---|
| `tests/test_smm_render_pipeline.py` (new or extend existing) | render_brief calls recolor_fn for each non-outro state; legacy_rng still works; outro skips recolor |
| `tests/test_smm_compositor_graph.py` | snapshot fixtures regenerate for new ModelRowConfig defaults; SFX filter chain snapshot when `sfx.enabled=True` |
| `tests/test_smm_brief.py` | new ModelRowConfig defaults assertions |
| `tests/test_smm_overlays_compose_state.py` | caption-Y rule with new defaults |
| `tests/integration/test_smm_compositor_render.py` (gated `RUN_FFMPEG=1`) | extend existing or add SFX-enabled smoke |

Ruff clean, no new pre-existing violations introduced.

## Spec doc updates at merge

After implementation lands and is merged:

- `src/smm/specs/00-architecture.md` — sub-spec 06 status row updated with merge SHA + "v1 (R3 + SFX + recolor wiring)".
- `src/smm/specs/06-compositor.md` — Status line updated; "v1 scope" subsection added pointing at this doc; "Out of scope (v1)" subsection adds the deferred items above.
- `~/.claude/.../memory/project_color_combos_smm.md` — bump.
- New session handoff memory.

## Process

1. Write implementation plan via `superpowers:writing-plans` → save to `docs/superpowers/plans/2026-05-05-smm-sub-spec-06-compositor.md`.
2. Parallel plan-review pass (subagent reviews plan before dispatch).
3. Branch `smm-compositor` off `a7661e8`.
4. `superpowers:subagent-driven-development` execution: implementer (sonnet) → spec-compliance reviewer → code-quality reviewer per task. Quota fallback per silence-trim/orchestrator precedent.
5. Final cross-cutting code review.
6. `--no-ff` merge to main.
7. Spec doc updates + memory handoff.
8. Optional post-merge deep tech review (recommended given the integration scope).
