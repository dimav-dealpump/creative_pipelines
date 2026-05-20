# SMM standard reel — global speedup as graph post-process

**Date:** 2026-05-19
**Status:** Design approved, pending spec review
**Scope:** Standard color-combos reel only (`python -m smm render` / `reel`). Format-2 untouched.

## Problem

The standard color-combos `compose()` applies **no global speed** at all. Format-2
already tightens its reel with a hardcoded `SPEED = 1.25`
(`src/smm/format2/compositor.py:154`) baked into its single filter_complex pass via
`setpts=PTS/SPEED` + `atempo=SPEED`. We want the same global tightening available for
the standard reel, but as a **per-reel configurable knob, opt-in, off by default**.

The previously-available mid-pipeline `audio_speedup` (`atempo` in `silence_trim`) is
explicitly **not** the chosen path — it rewrites SRT cue timestamps and interacts with
silence-trim caching. Decision recorded in memory `project_no_audio_speedup`. This
feature replaces that approach with a clean, final, graph-level retime.

## Non-goals

- Slow-down (`speedup < 1.0`) — rejected.
- `speedup > 2.0` — rejected (single `atempo` is exact only to ≤ 2.0; chaining is YAGNI).
- Touching format-2's `SPEED` constant or its frame-verified baselines.
- A separate post-pipeline re-encode stage (rejected: full second H.264 re-encode →
  generational quality loss + extra wall-time; the in-graph approach is what format-2
  already proves in production).

## Architecture — the careful seam

**The retime is a pure post-process applied in `build_compose_argv`, *after*
`fc = build_filter_complex(...)` is assembled and *before* `cmd` is constructed.
`build_filter_complex`'s signature and output are NEVER modified.**

This is the load-bearing decision: when `speedup == 1.0` (the default) nothing is
appended and no `-map` target changes, so the emitted filter graph and argv are
**byte-identical to today**. Every existing standard and format-2 baseline fixture
stays green untouched. The retime only engages when the knob is set.

When `speedup != 1.0`, in `build_compose_argv`:

### Video
The final video label is always `[vout]` (mapped at `ffmpeg_graph.py:768`). The
`last=True` overlay-chain logic that renames the terminal filter's tag to `[vout]`
(line 471–472) is **left untouched**. We append one filter consuming `[vout]`:

```
;[vout]setpts=PTS/{speedup}[voutspd]
```

and rewrite `-map "[vout]"` → `-map "[voutspd]"`.

### Audio — two cases (the trap)

The standard graph maps audio one of two ways depending on SFX:

1. **SFX enabled** — `amix=...[aout]` exists in `fc`; argv maps `-map "[aout]"`.
   Append `;[aout]atempo={speedup}[aoutspd]`; rewrite map → `-map "[aoutspd]"`.

2. **SFX disabled** — there is **no audio filter at all** in `fc`; argv maps the raw
   stream `-map "{bg_idx}:a:0"` (no `[aout]` label exists). Inject
   `;[{bg_idx}:a:0]atempo={speedup}[aoutspd]` into `fc` and rewrite the map →
   `-map "[aoutspd]"`. So the engaged-knob, SFX-off path gains an audio filter the
   default path never has. `bg_idx` is available in `build_compose_argv` as
   `inputs.bg_idx`.

### Duration

Keep `-shortest`. Add **no** `-t`. Both mapped streams shrink by the same factor, so
`-shortest` bounds output correctly off the retimed base stream. (Format-2 adds
`-t duration/SPEED` as belt-and-suspenders.) The `RUN_FFMPEG` smoke verifies
`-shortest`-only is sufficient; only if it shows tail drift do we add the optional
`-t input_duration/speedup`.

### Sync correctness

`setpts=PTS/S` (video) + `atempo=S` (mixed audio) retime the *entire* composited
output uniformly. SFX `adelay` (absolute ms at original boundaries), outro Phase-B
`ass` burned captions, transition `xfade`/`overlay enable=` windows are all baked into
the chain *before* `[vout]`, so they compress proportionally and stay in A/V sync —
identical to how format-2's globally-retimed content already behaves in production.

## Config surface

- **New brief field:** `brief.compositor.speedup: float = 1.0`. Default 1.0 → no
  behavior change for any existing brief.
- **CLI flag `--speedup`** on both `smm render` and `smm reel`:
  - `smm reel` — flows through extraction, **persisted into `brief.yaml`**
    (reproducible re-renders).
  - `smm render brief.yaml` — overrides the brief's persisted value in-memory for
    that render. CLI override beats brief value.
- **Threading:** `--speedup` → `render_brief` reads effective `brief.compositor.speedup`
  → passes `speedup=` to `compose()` → `build_compose_argv(speedup=...)`.
  `build_filter_complex` signature **unchanged**.

## Validation

Domain: `1.0 ≤ speedup ≤ 2.0`.

- `speedup > 2.0` → reject with a clear error (single `atempo` exactness bound).
- `speedup < 1.0` → reject (slow-down out of scope).
- Enforced in **both** brief validation (`validate_brief`) and CLI argument parsing,
  so a hand-edited `brief.yaml` is caught at load.

## Testing

- **Unit — no-op regression guard:** `speedup=1.0` produces filter graph + argv
  byte-identical to current output (both SFX-on and SFX-off).
- **Unit — engaged:** `speedup=1.5` appends exactly the two filters and rewrites
  exactly the two map targets, asserted separately for SFX-on (`[aout]`-based) and
  SFX-off (`{bg_idx}:a:0`-based) cases.
- **Validation:** `>2.0` rejected; `<1.0` rejected; brief round-trips the field;
  CLI `--speedup` overrides the persisted brief value.
- **Gated `RUN_FFMPEG=1` smoke:** render a short real reel at `speedup=1.5`; assert
  output duration ≈ input/1.5 and `ffprobe` video vs audio duration match within
  tolerance (decides whether the optional `-t` is needed).
- All existing `test_smm_compositor_graph.py` and format-2 baseline fixtures must
  remain green **without modification**.

## Documentation

- `src/smm/specs/06-compositor.md` — new speedup post-process step + the two-case
  audio seam.
- `CLAUDE.md` — SMM CLI examples + speed-knob landscape (note `audio_speedup`
  deprecated in favor of this).
- **ADR-016** "Global reel speedup as graph post-process" — load-bearing: documents
  why the seam is post-`build_filter_complex` (baseline safety) and why standard-only
  (format-2 frame-verified, deliberately left untouched).

## Risks & mitigations

| Risk | Mitigation |
|---|---|
| Breaking the most baseline-sensitive code | Seam is post-`build_filter_complex`; 1.0 no-op path byte-identical; explicit regression guard test |
| SFX-off audio map is a raw stream, not a pad | Explicitly handled as case 2; injects `[{bg_idx}:a:0]atempo` + map rewrite |
| `-shortest`-only tail drift after retime | `RUN_FFMPEG` smoke verifies; optional `-t` fallback documented |
| `atempo` > 2.0 distortion | Hard-rejected at brief + CLI validation |
| Curly-quote / escaping hazard in appended filter (prior WS5 incident) | Plain ASCII filter strings; `RUN_FFMPEG` smoke is the byte-level guard |
