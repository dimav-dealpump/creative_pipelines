# Format-2 CTA insertion — design

**Date:** 2026-05-20
**Status:** Approved, ready for implementation
**Scope:** Append the format-1 quiz outro to the tail of every format-2 reel.

## Goal

Replace the static fullscreen-speaker tail of format-2 reels with the same animated CTA
that format-1 reels end on (clothes flatlay → chroma-keyed quiz card). The user
explicitly chose the "literally crop and paste" route over an integrated overlay.

## Mechanism

A new orchestrator stage runs **after** `compose_reel`. It trims the just-rendered
reel at `t = 14.0 s` and concatenates a pre-baked CTA clip onto it via one ffmpeg
invocation. The compose stage itself is untouched.

```
existing:  ... -> compose_reel -> reel.mp4
new:                 reel.mp4 + cta.mp4 -> append_cta -> reel.mp4 (overwritten)
```

## Pieces

### 1. Static asset

- Path: `assets/smm/format2_cta.mp4` (gitignored, same handling as `endcard_*.mp4`).
- Source: last 5.201 s of `output/full_color_combos_reel.mp4` (current production
  format-1 reel). That window IS the format-1 outro composition (clothes 1.5 s +
  quiz 3.701 s).
- Codec: h264 yuv420p, 1080×1920, 25 fps, AAC 48 kHz stereo 192 k — matches
  `compose_reel`'s output spec, so concat is bit-clean.
- Built reproducibly via `scripts/build_format2_cta.sh` (checked in).

### 2. `append_cta` helper — `src/smm/format2/compositor.py`

```python
CTA_CUT_S: float = 14.0

def append_cta(*, reel_path: Path, cta_path: Path,
               cut_s: float = CTA_CUT_S, out_path: Path) -> Path
```

One ffmpeg call, one filter_complex:

```
[0:v]trim=end={cut_s},setpts=PTS-STARTPTS[v0];
[0:a]atrim=end={cut_s},asetpts=PTS-STARTPTS[a0];
[1:v]setpts=PTS-STARTPTS[v1];
[1:a]asetpts=PTS-STARTPTS[a1];
[v0][a0][v1][a1]concat=n=2:v=1:a=1[v_out][a_out]
```

Encode params identical to `compose_reel` (libx264 crf 18 medium, aac 192k,
-r 25, -pix_fmt yuv420p). Atomic write via `out_path.tmp` + `os.replace`.

Fails loud (`Format2ComposeError`) if:
- `reel_path` or `cta_path` missing,
- `cta_path` shorter than 1 s (sanity),
- ffprobed reel duration < `cut_s + 0.1` (would create empty cut),
- ffmpeg returns non-zero.

### 3. Brief field — `src/smm/format2/brief.py`

```python
@dataclass
class Format2CompositorConfig:
    ...                                # existing fields unchanged
    cta_clip_path: Optional[str] = None   # None ⇒ skip CTA append
```

Validation when non-None: file exists, is ffprobe-readable. No silent fallback.

### 4. Orchestrator wiring — `src/smm/format2/orchestrator.py`

New stage **G: cta-append** after stage F (compose). Skipped entirely when
`brief.compositor.cta_clip_path is None`. When set, runs:

```python
append_cta(reel_path=out_path, cta_path=Path(brief.compositor.cta_clip_path),
           out_path=out_path)
```

Cache key: stage G is idempotent on a given (reel_mtime, cta_mtime) pair; the
existing mtime-recompose check on stage F already forces a re-render when
`brief.yaml` changes, which transitively forces stage G. Simpler than a separate
sentinel artifact: stage G just runs whenever stage F ran. (When stage F is
skipped — output already up to date — stage G is also skipped, since the
already-written reel already had the CTA appended on its last run.)

## What stays the same

- `compose_reel` filter_complex: untouched.
- The 14.0 s cut point: module constant, not a brief field (YAGNI — no
  celebrity-specific tuning planned).
- The ШАБЛОН source clips (`endcard_clothes.mp4`, `endcard_quiz.mp4`) and the
  format-1 outro overlay code: untouched.

## Tests

- `append_cta` argv shape (trim, atrim, concat clauses).
- `append_cta` raises on missing reel / missing cta / reel-shorter-than-cut.
- Brief validation: `cta_clip_path` pointing at a non-existent file → reject.
- Orchestrator: stage G runs iff `cta_clip_path` is set.
- `RUN_FFMPEG=1` smoke: 3 s stub reel + 2 s stub cta → output is exactly 5 s
  (cut_s=3 in the test) and both A/V streams are present.

## Acceptance

Re-render the Jennifer Lawrence brief with `compositor.cta_clip_path:
assets/smm/format2_cta.mp4`. Result:
- 0–14 s: identical to the pre-CTA reel's first 14 s.
- 14–19.2 s: byte-equivalent to `output/full_color_combos_reel.mp4`'s last
  5.201 s (visual + audio).
- Total duration ≈ 19.2 s.

---

## Follow-up (2026-05-21): CLI conveniences + per-brief speed

The CTA-append feature landed as designed (2026-05-20). Two extensions followed
once the new CTA tail proved useful enough to want with zero brief authoring.

### CLI flags

`src/smm/format2/cli.py` exposes:

| flag | effect |
|---|---|
| `--cta-clip PATH` | Sets `brief.compositor.cta_clip_path`, overriding both the brief value and the convenience default. Mutually exclusive with `--no-cta`. |
| `--no-cta` | Forces `brief.compositor.cta_clip_path = None`, disabling CTA append even if the convenience default would apply. |
| `--speed FLOAT` | Sets `brief.compositor.speed`. Range `[1.0, 2.0]` enforced by `validate_brief`. |

**Convenience default for positional mode** — when the CLI runs positional
(`smm format2 <name> <photo>`, no `--inputs`) and the user passed neither
`--cta-clip` nor `--no-cta`, the CLI auto-populates
`brief.compositor.cta_clip_path` with `DEFAULT_CTA_CLIP_PATH =
"assets/smm/format2_cta.mp4"` **only if that file exists on disk**. Inputs-mode
runs never apply this default — the brief author already had a chance to decide.

Precedence: `--no-cta` > `--cta-clip` > convenience default > brief field.

### CTA variants

`assets/smm/format2_cta.mp4` is the convention path. Variants are co-located
with descriptive suffixes (`format2_cta_indigo.mp4`, `format2_cta_old.mp4`,
etc.) and selected per-run via `--cta-clip`. All variants must match the
encode spec from `scripts/build_format2_cta.sh` (h264 yuv420p 1080×1920 25 fps,
AAC 48 kHz stereo 192k) so the concat in `append_cta` stays bit-clean.

### Per-brief compositor speed

`Format2CompositorConfig.speed: float = 1.25` replaces the previously
module-level `SPEED` constant as the source of truth. The constant remains as
the default arg for `_build_filter_complex(speed=...)` so callers that don't
pass `speed` get byte-identical historical output. Validation: `[1.0, 2.0]`
(atempo's exact range; below 1.0 would be a slowdown which we don't support).

See ADR-017 for the rationale — it parallels ADR-016 for format-1 but lands as
a brief field (not a global constant) because format-2 already had a non-1.0
default that we don't want to retire.

### Subprocess deadlock fix (orthogonal but shipped together)

`compose_reel` and `append_cta` invoke ffmpeg via
`subprocess.run(argv, capture_output=True)`. The `-loglevel error` flag does
**not** silence the per-frame `-stats` lines libx264/aac emit while encoding;
those still flow into the captured stderr `PIPE` whose ~64 KB kernel buffer
fills mid-encode and deadlocks ffmpeg waiting for a reader. Symptom: ffmpeg
process at 0 % CPU with the tmp output crawling forward at ~10 KB/s until the
subprocess timeout fires.

Fix: add `-nostats` to the ffmpeg argv. Both compose sites updated. Wall-clock
for the JL compose dropped from "timed out at 1200 s" to ~25 s.
