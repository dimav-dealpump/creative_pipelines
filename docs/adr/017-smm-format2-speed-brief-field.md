# ADR-017: SMM format-2 reel speed as a per-brief field

**Status:** Accepted
**Date:** 2026-05-21

## Context

Format-2 reels were retimed by a hardcoded module-level constant
`SPEED = 1.25` inside `src/smm/format2/compositor.py`, applied via
`setpts=PTS/SPEED` on the composited video and `atempo=SPEED` on the audio at
the tail of the single filter_complex pass. The value was frame-verified
against `reel_format_2.mp4` and shipped as the only supported tempo. ADR-016
added an analogous knob to the standard reel as `compositor.speedup` (default
1.0); the asymmetry — format-1 brief-configurable, format-2 hardcoded — became
visible as soon as users asked to render the same celebrity at a slightly
different pace ("can we run with x1.2?"). We needed a per-render override that
preserved the historical 1.25× default and didn't break any of the
frame-verified format-2 baselines.

## Decision

Promote `SPEED` to a brief field: `Format2CompositorConfig.speed: float = 1.25`,
parsed from `compositor.speed` in YAML and bounds-checked to `[1.0, 2.0]` in
`validate_brief`. `_build_filter_complex(*, captions, speed=SPEED)` threads it
through; `compose_reel` reads `brief.compositor.speed` and passes it explicitly
plus uses it in the `-t duration_s / speed` argv. The module constant `SPEED =
1.25` stays as the default-arg fallback so legacy callers (and tests with
hand-constructed configs that predate the field) get byte-identical output.
A CLI override `--speed FLOAT` overrides the brief value before
`validate_brief` runs, so out-of-range values fail loud at parse time.

Scope: format-2 only. The format-1 speedup knob (ADR-016) is unchanged and
keeps its 1.0 default.

## Consequences

- The 1.25 default reproduces every previously-shipped format-2 baseline —
  identical filter graph string, identical -t, identical encode params.
- Per-brief tuning is now a 1-line YAML change (`compositor.speed: 1.2`) or a
  CLI flag (`--speed 1.2`); no compositor.py edits required.
- `atempo`'s exact range `[0.5, 2.0]` bounds the upper edge; slowdowns below
  1.0 are deliberately disallowed (format-2 has no use case for them and
  raising `atempo` below 1.0 invalidates the `speedup shortens reel` -t math).
- The format-1 `compositor.speedup` and format-2 `compositor.speed` keep
  distinct names because their defaults differ (1.0 vs 1.25) and their bounds
  differ (`[1.0, 2.0]` for both, but the no-op gate at 1.0 is meaningful in
  format-1 only). Don't unify these into a shared field — the format-2
  default of 1.25 is the user-validated reference reel, not a knob to disable.
- The orphan `Format2Brief.run_dir` field surfaced during validation of this
  change: it's persisted by `save_brief` but never consumed by `reel()` unless
  the CLI also passes `--run-dir`. Out of scope here; tracked separately.
