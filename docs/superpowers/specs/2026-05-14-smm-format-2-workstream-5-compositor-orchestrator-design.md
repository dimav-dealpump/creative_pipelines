# SMM format-2 — workstream 5 (compositor + orchestrator) — design

**Status:** design approved (brainstorming 2026-05-14); awaiting writing-plans pass
**Supplements:** [`docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md`](2026-05-12-smm-format-2-seasonal-portrait-design.md) (umbrella design)
**Predecessors merged on local main:**
- WS1 bootstrap — `a9cc418` (2026-05-12)
- WS2 portrait gen — `aadb4d2` (2026-05-13)
- WS3 splice + matte — `9bc007c` (2026-05-13)
- WS4 overlays — `40e2396` + `79e987c` (2026-05-13)

## Goal

Glue WS1-WS4's building blocks into a working `smm format2 <name> <photo> -o reel.mp4` end-to-end pipeline. Two new modules — `compositor.py` (single `filter_complex` pass) and `orchestrator.py` (stage glue + resume + error wrapping) — plus `Format2Error` umbrella, plus replacing the WS1 CLI stub with the real orchestrator dispatch.

## Decisions captured during brainstorming

| Decision | Choice | Why |
|---|---|---|
| `SPEAKER_PIP_CROP` source | Hardcoded constant in `compositor.py` (one-shot manual measurement) | Cheapest, deterministic, no runtime cost. Re-measure only if template is re-recorded. Spec open item #1 resolved. |
| Stage A name-clip script source | Hardcoded `NAME_CLIP_SCRIPT = "Here's what {name} looks like as a summer."` constant | Template-bound by `template.name_cue_index` already; YAGNI on brief surface. |
| Burned captions on cues 4-7 | Included in WS5 per umbrella spec, via `drawtext` per cue with `enable=between(t,…)` | Spec-complete; honors `BurnedCaptionStyle.enabled`. |
| Compositor architecture | Single `filter_complex` pass | Matches umbrella spec + ADR-001 + format-1 pattern. |
| Stage A/B/C parallelization | Sequential in v1 | Mirrors format-1; easier per-stage debugging. Parallelism noted as a follow-up. |

## Module layout

Two new files in `src/smm/format2/`:

```
src/smm/format2/
├── compositor.py        ~280 lines — single filter_complex pass + ffmpeg invoke
└── orchestrator.py      ~220 lines — stages A-F glue, run-dir layout, resume, Format2Error
```

Edits:
- `__init__.py` — re-export `reel`, `Format2Error`, `compose_reel`, `NAME_CLIP_SCRIPT`, `SPEAKER_PIP_CROP`
- `cli.py` — replace the WS1 stub with `orchestrator.reel(brief, args.out, …)` dispatch + exit-code mapping
- `brief.py` — no schema change (everything WS5 needs is already there)

## Public API

```python
# src/smm/format2/orchestrator.py
def reel(
    brief: Format2Brief,
    out_path: Path,
    *,
    run_dir: Path | None = None,
    no_cache: bool = False,
) -> Path: ...

class Format2Error(RuntimeError):
    """Wraps any stage failure with stage + run_dir context."""
    def __init__(self, *, stage: str, run_dir: Path, cause: BaseException) -> None: ...

# src/smm/format2/compositor.py
def compose_reel(
    *,
    spliced: Path,
    matte: Path,
    overlays_dir: Path,
    brief: Format2Brief,
    srt_cues: list[SrtCue],
    out_path: Path,
) -> Path: ...

NAME_CLIP_SCRIPT: str = "Here's what {name} looks like as a summer."
SPEAKER_PIP_CROP: tuple[int, int, int, int]   # (x, y, w, h), see "Open item: pip crop"
PHASE_TIMINGS: list[PhaseSpec]
CROSSFADE_S: float = 0.20
OUTPUT_FPS: int = 25
```

`compose_reel` is intentionally **thin** — takes pre-built artifact paths + style config + parsed SRT cues; returns the rendered `out_path`. No HeyGen/Gemini/RVM imports. Easy to unit-test with snapshot fixtures.

## Stages (data flow)

| Stage | Inputs | Outputs (run-dir scoped unless noted) | Resume signal | Implementation |
|---|---|---|---|---|
| **A — heygen** | `brief.celebrity.name`, `brief.heygen.{look_id, voice_id, speed}` | `name_clip.mp4`, `name_clip.srt` | both files exist | `smm.heygen.client.render(NAME_CLIP_SCRIPT.format(name=…), look_id, voice_id, run_dir/_heygen, speed=…)` then hardlink `_heygen/source.{mp4,srt}` to `name_clip.{mp4,srt}` |
| **B — portraits** | `brief.celebrity.photo` | 4 PNGs in `FORMAT2_PORTRAITS_CACHE_DIR` (shared cache) | always invoked, internal cache hits are O(ms) | `generate_seasonal_portraits(photo)` |
| **C — matte** | `brief.template.video_path` | matte MOV in `FORMAT2_MATTE_CACHE_DIR` (shared cache) | always invoked, sha-keyed cache | `matte_template(template)` |
| **D — splice** | template MP4, `name_clip.mp4` | `spliced.mp4` | file exists | `splice_name_clip(template, name_clip, spliced, budget=SpliceBudget.default())` |
| **E — overlays** | portraits dict from B, `brief.celebrity.name` | `overlays/collage.png`, `overlays/reveal_<season>.png` × 4 | all 5 PNGs exist | `render_collage(...)` + `render_reveal(...)` × 4 |
| **F — compose** | spliced, matte, overlays/, brief, parsed SRT cues from `brief.template.srt_path` | `out_path` | `out_path` exists AND is newer than both `brief.yaml` and `spliced.mp4` | `compose_reel(...)` |

**Stage order:** A → B → C → D → E → F. A/B/C are independent (no input dependencies on each other); sequential ordering is a logging convenience and mirrors the table above. Stages D/E/F have real dependencies: D needs A's output, E needs B's output, F needs C/D/E's outputs.

**Re-compose mtime check** (mirrors format-1): if `brief.yaml` or `spliced.mp4` is newer than `out_path`, force re-run of F. Without this, hand-edits to brief silently serve the stale reel. PNG mtimes are not part of the recompose check — overlay PNGs only change when stage E re-runs (which itself is artifact-presence-gated), so a separate mtime guard would be redundant.

## Run-dir layout

```
<run_dir>/
├── brief.yaml              # snapshot of the brief actually used (provenance)
├── orchestrator.log        # tee'd via _attach_run_log
├── _heygen/
│   ├── source.mp4          # heygen.client.render writes its own filenames here
│   └── source.srt
├── name_clip.mp4           # hardlink (os.link) of _heygen/source.mp4 — no copy cost
├── name_clip.srt           # hardlink of _heygen/source.srt
├── spliced.mp4
└── overlays/
    ├── collage.png
    ├── reveal_summer.png
    ├── reveal_spring.png
    ├── reveal_autumn.png
    └── reveal_winter.png
```

Default `run_dir`: `HEYGEN_RUNS_DIR / f"{YYYY-MM-DD}_format2_{slugify(name)}"` (mirrors format-1's `_default_run_dir`).

## Compositor — single filter_complex pass

ffmpeg inputs:
```
[0]  spliced.mp4              base speaker video + audio
[1]  matte.mov                ProRes 4444 alpha matte (template-scoped, sha-cached)
[2]  overlays/collage.png     1080×1920 RGBA, transparent pip hole at (378,672,324,576)
[3]  overlays/reveal_summer.png      "      ", transparent pip hole at (770,1400,270,480)
[4]  overlays/reveal_spring.png            "
[5]  overlays/reveal_autumn.png            "
[6]  overlays/reveal_winter.png            "
```

Filter graph (top to bottom — see also the textual diagram below):

```
# 1. Speaker pip — alphamerge + crop, two scaled variants
[0:v][1:v]alphamerge                                                     → [spk_rgba]
[spk_rgba]crop=SPEAKER_PIP_CROP                                          → [spk_crop]
[spk_crop]scale=324:576                                                  → [pip_collage]
[spk_crop]scale=270:480                                                  → [pip_reveal]

# 2. Black base canvas the duration of spliced.mp4
color=c=black:s=1080x1920:r=25:d=DUR                                     → [base]

# 3. Phase 1 — collage hook (0.00 → 3.62, fade out 3.42→3.62)
[2:v]format=yuva420p,fade=t=out:st=3.42:d=0.2:alpha=1                    → [collage_a]
[base][collage_a]overlay=enable='between(t,0,3.62)'                      → [bg1]
[bg1][pip_collage]overlay=x=378:y=672:enable='between(t,0,3.62)'         → [v1]

# 4. Phases 2a-2d — reveals with 200ms crossfades
[3:v]format=yuva420p,
     fade=t=in:st=3.42:d=0.2:alpha=1,
     fade=t=out:st=7.08:d=0.2:alpha=1                                    → [rev_summer]
[v1][rev_summer]overlay=enable='between(t,3.42,7.28)'                    → [v2a]
[v2a][pip_reveal]overlay=x=770:y=1400:enable='between(t,3.42,7.28)'      → [v2a_pip]
# … repeat for spring (st=6.88/8.74), autumn (st=8.54/10.60), winter (st=10.40/11.56) …

# 5. Phase 3 — fullscreen (11.36 → DUR)
[0:v]fade=t=in:st=11.36:d=0.2                                            → [full]
[v_winter_pip][full]overlay=enable='gte(t,11.36)'                        → [v_full]

# 6. Burned captions — one drawtext per cue 4-7 (windows from template SRT)
[v_full]drawtext=text='Cue4 text':enable='between(t,12.58,14.98)':…      → [vc4]
[vc4]drawtext=text='Cue5 text':enable='between(t,15.52,16.92)':…         → [vc5]
[vc5]drawtext=text='Cue6 text':enable='between(t,17.90,20.96)':…         → [vc6]
[vc6]drawtext=text='Cue7 text':enable='between(t,21.40,23.42)':…         → [v_final]

# 7. Audio — just the spliced audio, untouched
[0:a]anull                                                               → [out_a]
```

Output args:
```
-map [v_final] -map [out_a]
-c:v libx264 -pix_fmt yuv420p -crf 18 -preset medium
-c:a aac -b:a 192k
-r 25 -t DUR
```

`DUR` is `_probe_duration_s(spliced)` — avoids hardcoding 23.42/23.88.

### Phase timings (data-driven)

`PHASE_TIMINGS` lives at the top of `compositor.py` as a list of `PhaseSpec` dataclasses, sourced 1:1 from the umbrella spec's Timeline table:

| Phase | overlay input | enable window | crossfade in | crossfade out | pip placement |
|---|---|---|---|---|---|
| collage hook | `[2:v]` | `between(t,0,3.62)` | (none) | `fade=out:st=3.42:d=0.2` | center (378,672) |
| reveal summer | `[3:v]` | `between(t,3.42,7.28)` | `fade=in:st=3.42:d=0.2` | `fade=out:st=7.08:d=0.2` | bottom-right (770,1400) |
| reveal spring | `[4:v]` | `between(t,6.88,8.94)` | `fade=in:st=6.88:d=0.2` | `fade=out:st=8.74:d=0.2` | bottom-right (770,1400) |
| reveal autumn | `[5:v]` | `between(t,8.54,10.80)` | `fade=in:st=8.54:d=0.2` | `fade=out:st=10.60:d=0.2` | bottom-right (770,1400) |
| reveal winter | `[6:v]` | `between(t,10.40,11.76)` | `fade=in:st=10.40:d=0.2` | `fade=out:st=11.56:d=0.2` | bottom-right (770,1400) |
| fullscreen | `[0:v]` | `gte(t,11.36)` | `fade=in:st=11.36:d=0.2` | (none — runs to DUR) | (no pip) |

Pip placement coordinates match the WS4 overlays' transparent-hole positions exactly (`PIP_HOLE_COLLAGE_X=378`, `PIP_HOLE_REVEAL_X=770`, etc).

### Caption escaping

`drawtext` interprets `:`, `'`, `\`, `%` specially. Helper `_escape_drawtext_text(s) -> str` handles them; tested with adversarial fixtures including cue text containing apostrophes (cue 6 "if you want…") and synthetic strings containing colons / percents / backslashes. Cue text is read from the template SRT at compose time (no caching across runs — cheap re-parse).

### Caption style

- `font` — resolved via `_pick_font(FONT_BOLD_CANDIDATES, font_size, bold_idx=1)` (the same helper WS4 overlays use)
- `fontcolor` — from `BurnedCaptionStyle.color` (default `#FFFFFF`)
- `fontsize` — fixed at `64` for v1; not yet brief-configurable (YAGNI)
- `bordercolor` — from `BurnedCaptionStyle.stroke_color` (default `#000000`), `borderw=4`
- Position — bottom-center, with safe-area inset of 200px from bottom: `x=(w-text_w)/2:y=h-text_h-200`

## Error handling

```python
class Format2Error(RuntimeError):
    """Raised by orchestrator.reel when any stage fails. Wraps the underlying
    cause with stage + run_dir context. Inspect .cause for the typed peer
    error (Format2BriefError / Format2SpliceError / etc).
    """
    def __init__(self, *, stage: str, run_dir: Path, cause: BaseException) -> None:
        self.stage = stage
        self.run_dir = run_dir
        self.cause = cause
        msg = (
            f"{stage} failed in run {run_dir}: {cause}. "
            f"Inspect artifacts and re-run smm format2 to resume."
        )
        super().__init__(msg)
```

**Stage names** (string literals, matched by tests): `"validate" | "heygen" | "portraits" | "matte" | "splice" | "overlays" | "compose"`.

**`_run_stage` wraps anything non-Format2Error.** Mirrors format-1:

```python
def _run_stage(*, name, artifacts, run_dir, no_cache, fn):
    if not no_cache and artifacts and all(a.exists() for a in artifacts):
        _log.info("[%s] skip — artifacts present", name); return None
    _log.info("[%s] start", name)
    try:
        result = fn()
    except Format2Error:
        raise
    except Exception as e:
        raise Format2Error(stage=name, run_dir=run_dir, cause=e) from e
    _log.info("[%s] done", name)
    return result
```

Peer types — `Format2BriefError`, `Format2SpliceError`, `Format2OverlayError`, `Format2MatteError`, `Format2PortraitError`, plus `HeygenAPIError` / `HeygenRenderFailedError` family — all get wrapped in `Format2Error`. The peer type stays accessible via `e.cause` for diagnostic code.

**No silent fallbacks** (project rule for SMM, per `CLAUDE.md` and umbrella spec):

- HeyGen returns clip > 3.46s → `Format2SpliceError` from splice → wrapped as `Format2Error("splice", …)`. No retry; suggestion to bump `heygen.speed` lives in the underlying error message.
- Gemini returns garbled portrait for any season → `Format2PortraitError` → wrapped as `Format2Error("portraits", …)`. No partial reels.
- ffmpeg returns non-zero from compose → wrapped as `Format2Error("compose", …)`. tmp output cleaned up; `out_path` is never overwritten with a half-written file (atomic via `.tmp` + `os.replace`).

**Resume:** rerunning `smm format2 …` with the same `run_dir` skips every stage whose artifacts already exist (unless `--no-cache`). A partial failure at stage E leaves stages A-D's artifacts intact; the rerun starts at E.

**CLI exit codes:**
- `0` — success
- `1` — `Format2Error` (any stage). Stage name + run_dir printed to stderr; full traceback in `orchestrator.log`.
- `2` — argparse misuse (existing WS1 behavior preserved).

## Testing strategy

| File | Validates | Mocking | Gating |
|---|---|---|---|
| `tests/test_smm_format2_compositor.py` | filter_complex string matches snapshot for a fixture brief; ffmpeg argv shape (`-c:v libx264`, `-pix_fmt yuv420p`, `-r 25`, `-t` from probe); caption escaping for `:`, `'`, `\`, `%`; `SPEAKER_PIP_CROP` constant has 9:16 aspect ratio; `PHASE_TIMINGS` has 6 entries with monotonic boundaries | `subprocess.run` patched; `_probe_duration_s` patched | default |
| `tests/test_smm_format2_orchestrator.py` | stage skip per artifact-exists check; `Format2Error` wraps non-Format2 peer exceptions; peer Format2*Error pass through with `.cause` preserved; `_attach_run_log` writes `orchestrator.log`; brief.yaml provenance copy; resume after partial failure picks up at the failed stage; `name_clip.mp4` hardlink alias works; mtime-based recompose on brief edit | every external dep monkeypatched (heygen.client.render, generate_seasonal_portraits, matte_template, splice_name_clip, render_collage, render_reveal, compose_reel) | default |
| `tests/test_smm_format2_compositor_smoke.py` | end-to-end real-ffmpeg compose with synthetic 1080×1920 inputs (a black mp4 + a matched-size RGBA matte mov + 5 PNGs); asserts output exists, is non-empty, ffprobe-decodable, has expected duration ± 100ms | none — uses real ffmpeg | `RUN_FFMPEG=1` gated |
| `tests/test_smm_format2_cli.py` (extend WS1) | success path runs orchestrator and exits 0; Format2Error → exit 1 with stage name on stderr; `--no-cache` propagates; `--rebuild-matte` deletes cached matte before run; `-o` is honored | `orchestrator.reel` patched | default |

**Snapshot strategy for compositor:** textual snapshot of the filter graph (full `filter_complex` string + sorted argv) saved as `tests/fixtures/smm_format2_compositor/baseline_filter_graph.txt` and compared via plain `assert`. Easy to regenerate on intentional change (env var `UPDATE_SMM_FORMAT2_BASELINES=1`); no third-party snapshot library.

**No PNG baseline test** for the compositor itself — WS4 already has one for the overlays. The smoke test gives byte-level confidence on a real ffmpeg path.

**No `RUN_EXTERNAL=1` test** for stage A in WS5 — `heygen.client` already has its own real-API smoke under WS2 sub-spec. Adding another would just spend HeyGen credits.

**Test count estimate:** ~18 compositor cases + ~14 orchestrator cases + 1 smoke + 4 CLI = **~37 new tests**. After WS5 the SMM suite should land around **655 pass / 10 skip / 0 fail**.

## Open items (resolved during plan execution, not deferred)

### Item 1: `SPEAKER_PIP_CROP` concrete numbers

The umbrella spec leaves this as TBD. WS5 plan Task 1 is to:

1. Render the matte: `python -c "from smm.format2 import matte_template; from smm.paths import REEL2_TEMPLATE; print(matte_template(REEL2_TEMPLATE))"`.
2. Open a frame that has the host visible (e.g., t=8s when she says "autumn"): `ffmpeg -i <matte.mov> -ss 8 -vframes 1 frame_8s.png`.
3. Eyeball the speaker's head+shoulders bounding box. Aspect ratio MUST be 9:16 (324:576) so the downstream `scale=324:576` and `scale=270:480` don't distort. Round to even pixels.
4. Hardcode as `SPEAKER_PIP_CROP: tuple[int, int, int, int] = (x, y, w, h)` in `compositor.py` with a docstring explaining the derivation method and the date measured.

**Placeholder for plan-writing time:** `(378, 100, 324, 576)` — a reasonable guess centered horizontally (`x=378` mirrors the collage hole anchor) with the speaker's head in the upper-middle. **Aspect ratio is exactly 9:16** (324:576), which is required because the downstream `scale=324:576` and `scale=270:480` filters do not preserve aspect — distortion is invisible only when input ratio equals output ratio. Will be overwritten with measured values during plan execution. The aspect-ratio invariant is asserted in `test_smm_format2_compositor.py` (exact equality, not approximate).

### Item 2: cross-fade landing on syllable boundaries

The 200ms crossfades inside cue 3 (st=6.88, 8.54, 10.40) are timed relative to the SRT cue boundaries, not the spoken syllables ("spring", "autumn", "winter"). If a fade lands mid-syllable rather than between words, it'll feel awkward. Not a blocker; tune by ear after first end-to-end render and adjust constants in `PHASE_TIMINGS` (data-driven, no graph rewrite needed). Track as a polish follow-up if the first render exposes the issue.

### Item 3: voice_id default

Umbrella spec open item #4. Brief defaults `voice_id` to `None`. Orchestrator falls back to `smm.heygen.defaults.DEFAULT_VOICE_ID` when None. If the look-id-paired voice mismatch is audible in early renders, hardcode a paired voice in `defaults.py` or surface as a CLI flag. Not a v1 blocker.

## Out of scope for WS5

- **Stage A/B/C parallelization** — sequential in v1; thread-pool follow-up tracked as a polish commit.
- **Caption font-size brief field** — fixed at 64px; bump to brief if v1 reels look wrong.
- **`smm format2 render brief.yaml` CLI subcommand** — only `smm format2 <name> <photo>` ships in WS5; no separate render-from-brief entry point. Add later if hand-editing a brief becomes useful (mirrors format-1's `smm render`).
- **End-card / outro template** — format-2's "CTA" is just the fullscreen phase showing the host saying the bio-link line. No extra clothes/quiz overlay like format-1 sub-spec 06b.
- **Background music** — not in umbrella spec; not in v1.
- **Multi-celebrity batch mode** — one celebrity per CLI invocation. Batch is a shell-loop concern.

## Post-merge bug fixes (2026-05-18)

The first real prod render (`output/jennifer_lawrence_reel.mp4`) exposed three
compositor defects that the synthetic `RUN_FFMPEG` smoke could not catch (it
asserts duration/streams, not pixels — a white matte + solid PNGs mask all
three). Root-caused via frame extraction + minimal ffmpeg probes; fixed with
red→green regression tests.

1. **Garbled / smeared speaker pip ("model in center destroyed").**
   `_build_filter_complex` emitted `crop={x}:{y}:{w}:{h}` but ffmpeg's `crop`
   syntax is `crop=w:h:x:y`. `SPEAKER_PIP_CROP=(378,100,324,576)` was therefore
   parsed as a 378×100 eye-slice, then `scale=324:576` stretched it into a
   vertical smear. Fixed to emit `crop={w}:{h}:{x}:{y}`. Regression:
   `test_build_filter_complex_crop_uses_ffmpeg_whxy_order`.

2. **Black body after the collage ("missed pictures after first page").**
   The collage + 4 reveal PNGs were passed as plain `-i image.png` — a single
   frame frozen at PTS 0. The reveal phases apply `fade=t=in:…:alpha=1`; on a
   frozen-at-0 frame the fade-in keeps alpha at 0 (fully transparent) for the
   whole reel, so the seasonal portraits never drew. The collage survived only
   because it uses fade-**out** only. Fixed by feeding image overlays with
   `-loop 1` (bounded by the output `-t`). Regression:
   `test_compose_reel_loops_png_overlay_inputs`.

3. **Collage banner overflow (long names clipped at both edges).**
   `render_collage` drew `WHAT SEASON IS {NAME}?` as one unwrapped line; long
   names overflowed the 1080px canvas. Now wrapped to two lines
   ("WHAT SEASON IS" / "{NAME}?") with auto-shrink-to-fit + multiline pill.
   Regression: `test_render_collage_long_name_banner_fits_canvas`.

Additionally, `SPEAKER_PIP_CROP` was re-derived from the matte alpha
silhouette (it had been "measured" against the buggy crop, so the old value
was meaningless): now `(252, 24, 576, 1024)` — a 9:16 head→upper-chest window
centered on the speaker, matching the reference reel's pip framing.

### Second round (2026-05-18, same day)

A second review against the reference exposed three more deviations:

4. **Burned captions ran off-screen.** Cues 4-7 are full sentences;
   `_build_filter_complex` drew each as one 64px `drawtext` line with
   `x=(w-text_w)/2` → text ~2x the 1080px canvas, clipped at both edges.
   Added `_wrap_caption_lines` (greedy word-wrap to
   `_CAPTION_MAX_LINE_CHARS=18`) + per-line stacked, bottom-anchored,
   centered drawtext. Regressions: `test_caption_lines_never_exceed_max_width`,
   updated `test_build_filter_complex_caption_drawtext_args_present`.

5. **Pip showed the speaker's room ("strange parts of video").**
   `[0:v][1:v]alphamerge` used the matte clip's *luma* (≈uniform — its RGB
   is the speaker over a decorative background) as alpha, so the pip was an
   opaque rectangular crop of the spliced video, room and all. Fixed by
   pulling the matte's true alpha first:
   `[1:v]alphaextract[matte_a];[0:v][matte_a]alphamerge[spk_rgba]` → a
   background-free speaker cut-out. Regression:
   `test_speaker_pip_uses_matte_alpha_cutout`.

6. **Black box around the pip cut-out.** `render_collage` / `render_reveal`
   punched a transparent hole at the pip rect; with a black base canvas
   that showed as a black box around the (now background-free) speaker.
   The reference composites the cut-out directly over the full grid /
   portrait. Removed both `_punch_hole` calls (and the dead helper); the
   `PIP_HOLE_*` constants stay as pip-placement documentation. Tests
   `test_render_{collage,reveal}_pip_hole_is_transparent` inverted to
   `…_pip_region_is_opaque`.

7. **Reveal pips after the first showed the speaker's ceiling, not the
   cut-out.** `[spk_crop]` fed two scales and `[spk_crop]scale=270:480
   [pip_reveal]` was consumed by all four reveal overlays. An ffmpeg
   filtergraph link connects one output to exactly one input, so only the
   collage + first reveal (summer) got a real pip; spring/autumn/winter
   received a dangling input and rendered a fixed crop of the speaker's
   wall/ceiling. Fixed by `split`-ing `[spk_crop]` into one dedicated
   stream per consumer (`[sc_collage]` + one `[sc_<season>]` per reveal),
   each scaled independently. Regression:
   `test_reveal_pip_streams_are_split_not_reused`. (This latent WS5 bug
   was masked until round 2 — the broken alphamerge garbled every pip, so
   the per-phase failure was invisible.)

Both filter-graph baselines regenerated. format-2 suite: 215 pass / 5 skip.

### Round 4 (2026-05-18) — user-requested tuning (not bugs)

- **Full-body pip, floating with footroom.** `SPEAKER_PIP_CROP` →
  `(0,0,1080,1920)` — the template is already 1080×1920 (9:16), so the
  full frame is the full-body window; the matte removes the room. The
  speaker template only films head→lap (her thighs sit at the very bottom
  edge of the source frame — no legs were recorded), so a full-bleed pip
  looked chopped. The reveal pip therefore scales the matted figure
  undistorted to `360×640` then transparently pads down to `360×780`
  (`pad=…:color=black@0.0`), overlaid at `(684,1104)`: the cut-out floats
  with portrait-showing footroom below her lap instead of flush at the
  edge. **Final sizing: 1.4× everywhere, position unchanged** — reveal pip
  `504×1092 @ (540,792)` (figure 504×896 + 196 px footroom, bottom-right
  inset 36), collage pip `450×800 @ (315,560)` (centred). A tried 1.8×
  that relocated the reveal pip toward centre was rejected; 1.4× keeps the
  float-with-footroom anchors and just enlarges. (User iterated head→
  torso→full-body→float→1.8×→1.4×; true legs would need a wider re-record.)
  Pip display sizes are now read from `PHASE_TIMINGS.pip_scale_*` (single
  source of truth; `overlays.PIP_HOLE_REVEAL_*` kept in lock-step for the
  geometry-consistency test).
- **Global 1.25× speed-up.** New `SPEED=1.25`. The fully composited video
  is retimed `[v_comp]setpts=PTS/1.25[v_final]` and audio `[0:a]atempo=
  1.25[out_a]`; `compose_reel` bounds output with `-t duration/SPEED`.
  Applied after compositing so every phase/fade/caption window scales
  uniformly and stays in A/V sync. Reel is now ~19.1s (was 23.9s).
- **Winter reveal held +0.6s.** `reveal_winter` visible/enable/fade-out
  +0.6s and `fullscreen` start +0.6s — the winter→fullscreen cut felt
  rushed against the "...and here's winter" audio tail (≈0.5s in the
  sped-up timeline).

Regressions added (`test_reveal_pip_is_larger_and_shows_more_body`,
`test_global_speedup_125x`, `test_winter_reveal_extended_to_align_with_audio`);
coordinate-hardcoded tests made geometry-agnostic; baselines regenerated;
gated smoke expects `input/SPEED`. format-2 suite: 218 pass / 5 skip.

> Operational note: `test_smm_format2_matte.py` calls the real
> `matte_template(REEL2_TEMPLATE)` and `unlink()`s the ~1.3 GB cached MOV
> for cleanup, so the shared `format2_matte_cache` is emptied whenever the
> format-2 suite runs. Renders regenerate it via RVM (~40 s) on the next
> cache miss — correct but slow. Consider pointing that test at a tmp
> cache_dir so it stops evicting the shared cache (follow-up).

### Round 5 (2026-05-19) — reference-alignment pass (reverts Round 4 sizing)

User compared the output to the external reference creative
`assets/smm/reel_format_2.mp4` and asked for **its exact alignments**, not
the Round-4 full-body tuning. Pixel-measured the reference (frames scaled to
1080×1920) and reverted geometry to the reference proportions:

- **Speaker crop → `(378,100,324,576)`** (reference head+torso 9:16 window).
  The `alphaextract`/`alphamerge` clean cut-out is kept (reference is also
  background-free); only the crop window + scales shrank.
- **Collage pip → `324×576 @ (378,232)`.** Upper-centre, not screen-centre:
  bottom (y808) clears the now-centred banner (top ≈869) so the head sits
  *above* it exactly like the reference. (`PIP_HOLE_COLLAGE_Y` is an explicit
  232, no longer the centred formula.)
- **Reveal pip → `270×480 @ (770,1400)`**, bottom-right, 40 px inset. The
  Round-4 footroom `pad=…color=black@0.0` is **removed** — `_reveal_pip` is
  now a plain undistorted `scale=270:480` (crop is 9:16, pip is 9:16).
- **Collage banner vertically centred.** `overlays.render_collage` derives
  `pill_y` from the final pill height + `_COLLAGE_BANNER_CENTER_BIAS=35`
  (reference cy≈995, ~35 px below exact centre); the fixed top `Y=120` is
  gone.
- **Burned captions centred.** Caption block is centred on
  `_CAPTION_CENTER_Y=1356` (pixel-measured reference reveal-caption centre),
  horizontally `x=(w-text_w)/2`; the bottom-margin stack
  (`y=h-text_h-200`) is removed. Multi-line cues fan symmetrically around
  the centre via `_CAPTION_LINE_STEP`.

`SPEED=1.25` and the winter +0.6 s hold are unchanged. Tests:
`test_reveal_pip_full_body_with_footroom` →
`test_reveal_pip_matches_reference_geometry`; new
`test_captions_centered_on_reference_band`,
`test_render_collage_banner_vertically_centered`; caption-args + banner-scan
tests made position-agnostic; both baselines regenerated. format-2 suite:
**220 pass / 5 skip**. Output `output/jennifer_lawrence_reel.mp4` re-rendered
and frame-verified against the reference at collage/reveal/caption.

> Content-model note: the reference's centred "here's Spring/Summer…" text
> is, in this pipeline, the *baked bottom-left season label* of each reveal
> PNG (spec `reveal.label_corner: bottom_left`), a different element from the
> burned outro caption cues 4-7 that Round 5 centred. The label corner was
> left as-specced; revisit if the user wants the season phrase centred too.

### Round 6 (2026-05-19) — speaker pip rendered as an opaque box (root-cause fix)

Round 5's `SPEAKER_PIP_CROP = (378,100,324,576)` was a defect, not just a
size choice. `alphaextract`→`alphamerge` correctly yields a clean full-frame
cut-out (speaker opaque, room transparent), but that crop window sat
*entirely interior* to the matted silhouette (forehead/eyes only), so the
crop discarded **every** transparent pixel — the pip rendered as an opaque
rectangle of video in **both** collage and reveal phases, not a
background-free cut-out. (Reference size is the job of `pip_scale_*`, never
of a tight crop into the figure.)

Root cause confirmed empirically: regenerated the RVM matte into a tmp
cache, composited the staged graph over a magenta key — `matted_full` was a
perfect silhouette; the `(378,100,324,576)` crop was a near-solid
forehead box. Tested three corrected 9:16 windows over the key; picked
`SPEAKER_PIP_CROP = (194,60,612,1088)` — exactly 9:16 (`612·16 == 1088·9`),
even-dimensioned, fits 1080×1920, frames head→upper-torso with see-through
margin above/beside the head (matches the reference reveal pip incl.
necklace). Single constant change fixes both phases (shared `split` source);
display sizes (270×480 reveal / 324×576 collage) and all Round-5 positions
are unchanged. `test_reveal_pip_matches_reference_geometry` rewritten as a
regression guard (asserts the new window + `y<=120` + `w>=560` so a tight
interior box can't reappear); filter-graph baselines regenerated (crop
string only). 220 format-2 pass / 5 skip; reel re-rendered and
frame-verified at collage + 2 reveals.

## References

- Umbrella design: [`docs/superpowers/specs/2026-05-12-smm-format-2-seasonal-portrait-design.md`](2026-05-12-smm-format-2-seasonal-portrait-design.md)
- WS1 plan: [`docs/superpowers/plans/2026-05-12-smm-format-2-workstream-1-bootstrap.md`](../plans/2026-05-12-smm-format-2-workstream-1-bootstrap.md)
- WS2 plan: [`docs/superpowers/plans/2026-05-13-smm-format-2-workstream-2-portrait-gen.md`](../plans/2026-05-13-smm-format-2-workstream-2-portrait-gen.md)
- WS3 plan: [`docs/superpowers/plans/2026-05-13-smm-format-2-workstream-3-splice-matte.md`](../plans/2026-05-13-smm-format-2-workstream-3-splice-matte.md)
- WS4 plan: [`docs/superpowers/plans/2026-05-13-smm-format-2-workstream-4-overlays.md`](../plans/2026-05-13-smm-format-2-workstream-4-overlays.md)
- Format-1 orchestrator (pattern reference): `src/smm/orchestrator.py`
- Format-1 compositor (pattern reference): `src/smm/compositor/ffmpeg_graph.py`
- ADR-001 (subprocess over ffmpeg-python): `docs/adr/0001-subprocess-over-ffmpeg-python.md`
