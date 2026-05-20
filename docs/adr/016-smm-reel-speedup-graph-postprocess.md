# ADR-016: SMM standard-reel speedup as filter-graph post-process

**Status:** Accepted
**Date:** 2026-05-19

## Context

The standard color-combos reel had no global speedup. Format-2 already uses a
hardcoded SPEED=1.25 baked into its single filter_complex pass. We wanted a
configurable, opt-in equivalent for the standard reel without destabilising the
most baseline-sensitive code in the SMM tree (build_filter_complex and its
snapshot fixtures), and without the generational quality loss of a second
re-encode pass.

## Decision

Apply the retime (`setpts=PTS/speedup` on `[vout]`, `atempo=speedup` on the
mixed audio) as a post-process on the assembled filter_complex string and the
`-map` targets inside `build_compose_argv`, *after* `build_filter_complex`
returns. `build_filter_complex` is never modified. `speedup == 1.0` (default)
appends nothing and changes no map target, so the emitted graph and argv are
byte-identical to the pre-feature output — every existing baseline stays green.
Audio has two cases: SFX-on retimes the existing `[aout]` amix; SFX-off injects
an `atempo` on the otherwise-raw `{bg_idx}:a:0` stream. Scope is standard reel
only; format-2's frame-verified SPEED constant is deliberately left untouched.
The mid-pipeline `audio_speedup` (atempo in silence_trim) is superseded by this.

## Consequences

- Single ffmpeg pass, no second re-encode, no quality loss; captions/SFX/
  transitions retime uniformly and stay in A/V sync for free.
- The 1.0 no-op gate is load-bearing for baseline safety and is regression-
  guarded by `test_speedup_default_is_byte_identical_noop`.
- `-shortest`-only duration bounding verified by a RUN_FFMPEG smoke (base
  33.800s → speedup=1.5 22.560s, delta 27ms); the optional `-t input_duration/
  speedup` fallback documented in the design spec was not required.
- Domain restricted to [1.0, 2.0] (single-atempo exactness; no slow-down).
- Effective speedup for the override path (`smm render --speedup`) is
  range-checked in `render_brief` itself, since the override bypasses
  `validate_brief` (which only sees the persisted brief value).
