# SMM format-2 — seasonal-portrait reel — design

**Status:** design approved (brainstorming 2026-05-12); awaiting writing-plans pass
**Related:**
- `src/smm/specs/00-architecture.md` (format-1 SMM color-combos)
- `assets/smm/reel_format_2.mp4` (visual reference for the target output)
- `assets/smm/reel_format_2_speaker_template.mp4` (canonical speaker take, Eva Longoria version)

## Goal

Produce a per-celebrity vertical reel that asks "what season is X?", shows the same celebrity styled as four seasonal color archetypes (summer / spring / autumn / winter), and ends on a CTA. End-state CLI is `smm format2 <name> <photo>`.

## Why this is a new format

Format-1 (`smm reel`) is script-driven: a free-form VO script → LLM extractor → segments → recolored fashion models. Format-2 is the opposite shape: a **fixed script and timeline**, **structured per-celebrity inputs** (one photo + one name), and a single short HeyGen call per celebrity. Trying to extend the format-1 brief to cover this would force format-1's palette / halves / cue-range / outro contract on a pipeline that doesn't share any of those concepts.

Decision: parallel subpackage `src/smm/format2/`, sharing the heavy building blocks (HeyGen client, recolor cache, RVM matte, ffmpeg invocation conventions) but keeping its own brief / orchestrator / compositor.

## End-to-end pipeline

```
                 inputs.yaml                    SHIPPED ONCE WITH REPO
                 ├── name: "Jessica Alba"       ├── reel_format_2_speaker_template.mp4
                 └── photo: jessica.jpg         ├── reel_format_2_speaker_template.srt
                                                ├── reel_format_2_speaker_template_matte.mov   (generate-on-first-run)
                                                └── seasons.json
                       │
                       ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  smm.format2.orchestrator.reel(brief, out_path, *, run_dir, no_cache)    │
  └──────────────────────────────────────────────────────────────────────────┘
       │                       │                          │
       ▼                       ▼                          ▼
   ┌─────────────┐   ┌──────────────────────┐   ┌──────────────────────────┐
   │ STAGE A     │   │ STAGE B              │   │ STAGE C                  │
   │ HeyGen      │   │ Portrait generation  │   │ Speaker matte            │
   │ name clip   │   │ 4 Gemini stylize     │   │ (skipped if matte cached)│
   │ (~2.7s)     │   │ calls, cached by     │   │ RVM matte of template;   │
   │ look_id=    │   │ (photo_sha, season,  │   │ prores+alpha .mov        │
   │ 85f45a...   │   │  prompt_ver)         │   │                          │
   └──────┬──────┘   └──────────┬───────────┘   └────────────┬─────────────┘
          │                     │                            │
          ▼                     ▼                            ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ STAGE D — splice                                                       │
  │ Replace template[3.62 → 6.36] with the new HeyGen clip; pad to 7.08    │
  │ with silence + frame freeze. Produces spliced.mp4 (~23.4s, 1080×1920). │
  └────────────────────────────────────────────────────────────────────────┘
          │
          ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ STAGE E — overlays                                                     │
  │ PIL renders PNG overlays:                                              │
  │   - collage.png         2×2 grid + red "WHAT SEASON IS {NAME}?" banner │
  │   - reveal_<season>.png (×4) full-frame portrait + lowercase label     │
  └────────────────────────────────────────────────────────────────────────┘
          │
          ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ STAGE F — compositor (one filter_complex pass)                         │
  │ Layered timeline; cue-driven; speaker pip cropped from spliced.mp4     │
  │ via cached alpha matte. Burned captions via drawtext on cues 4-7.      │
  └────────────────────────────────────────────────────────────────────────┘
          │
          ▼
      reel.mp4
```

### Three load-bearing choices

1. **Cue indices drive the timeline** — not seconds. If we ever re-record the template, its SRT moves with it and the format keeps working.
2. **Splice produces a single source of truth.** Compositor sees `spliced.mp4` only; it doesn't know HeyGen exists. Easier to reason about, easier to mock.
3. **Speaker matte is template-scoped, not celebrity-scoped.** Built once for the template, cached, reused across every celebrity.

## Brief schema

Lives in `src/smm/format2/brief.py`. Dataclass + YAML load/save + `validate()`.

```yaml
schema_version: 1

celebrity:
  name: "Jessica Alba"            # required; ≤ 40 chars
  photo: "inputs/jessica.jpg"     # required; CWD-relative

template:
  video_path: "assets/smm/reel_format_2_speaker_template.mp4"   # default
  srt_path:   "assets/smm/reel_format_2_speaker_template.srt"   # default
  matte_path: "assets/smm/reel_format_2_speaker_template_matte.mov"  # default
  name_cue_index: 2

heygen:
  look_id: "85f45a9e538d4d5a8af8b33825030367"
  voice_id: null                  # null → smm.heygen.defaults.DEFAULT_VOICE_ID
  speed: 1.0
  aspect_ratio: "9:16"

compositor:
  collage:
    grid_gap_px: 8
    banner_color: "#E10600"
    banner_text_color: "#FFFFFF"
    banner_font_size: 92
  reveal:
    label_font_size: 64
    label_corner: "bottom_left"
  speaker_pip:
    collage:  { width_pct: 0.30, anchor: "center"        }
    reveal:   { width_pct: 0.25, anchor: "bottom_right"  }
  burned_captions:
    enabled: true
    font: "Inter-Bold"
    color: "#FFFFFF"
    stroke_color: "#000000"

run_dir: null                     # default: HEYGEN_RUNS_DIR/<YYYY-MM-DD>_format2_<slug>
```

### Validation rules (enforced in `Format2Brief.validate()`)

1. `celebrity.name` non-empty, ≤ 40 chars.
2. `celebrity.photo` exists and is PIL-openable (fail fast — not at the Gemini call site).
3. `template.video_path` and `template.srt_path` exist; SRT parses; cue at `name_cue_index` exists.
4. `template.matte_path` either exists OR `--rebuild-matte` is passed.
5. No silent fallbacks.

## CLI surface

```
smm format2 <name> <photo> [-o reel.mp4]
                          [--inputs inputs.yaml]
                          [--run-dir DIR]
                          [--no-cache]
                          [--rebuild-matte]
                          [--look-id ID]
                          [--voice-id ID]
                          [--heygen-speed FLOAT]
                          [--burn-captions {on,off}]
```

`--inputs` is mutually exclusive with positional `<name> <photo>`. Other flags override the brief.

## Module layout

```
src/smm/format2/
├── __init__.py                 # re-exports reel, Format2Brief, Format2Error
├── brief.py                    # ~80 lines — dataclass + load/save/validate
├── seasons.py                  # ~50 lines — SEASON_ORDER + seasons.json loader + _PROMPT_VERSION
├── portrait_gen.py             # ~120 lines — Gemini stylize wrapper, cache-first
├── splice.py                   # ~120 lines — ffmpeg pass: template + heygen clip → spliced.mp4
├── overlays.py                 # ~250 lines — PIL collage + reveal PNG renderers
├── compositor.py               # ~250 lines — single filter_complex pass
├── orchestrator.py             # ~200 lines — stage glue + resume + error wrapping
└── cli.py                      # ~80 lines — argparse + dispatch
```

Shared (untouched):
- `smm.heygen.client.render` — called from stage A
- `smm.recolor.cache.RecolorCache` — instantiated with namespace `format2_portraits`
- `smm.source_prep.matte` — called once if matte missing or `--rebuild-matte`
- `smm.paths.*` — adds `REEL2_TEMPLATE`, `REEL2_TEMPLATE_SRT`, `REEL2_TEMPLATE_MATTE`, `SEASON_PROMPTS_PATH`

Tests stay flat in `tests/` with `test_smm_format2_*.py` prefixes.

## Splice rule (stage D)

The HeyGen clip will be close to but not exactly 2.74s. To keep cues 3-7 at their original SRT timestamps:

- **Budget window:** `[3.62, 7.08)` — that's cue 2 (2.74s) + the 0.72s inter-cue pause before cue 3.
- **Rule:** insert HeyGen clip at `t=3.62`; pad trailing audio with silence out to `t=7.08`; video pads with a freeze of the HeyGen clip's last frame.
- **Failure:** if HeyGen clip > 3.46s → `Format2Error("splice", "clip too long for budget")` with suggestion to retry at higher `heygen.speed`. No silent truncation.

This keeps cues 3-7 valid against the *original* template SRT — no downstream re-timing.

## Timeline

Cue boundaries from the whisper-verified `reel_format_2_speaker_template.srt`. Each phase has an `enable=between(t,…)` window in the filter graph; adjacent phases **overlap by 200ms** to drive a cross-fade.

| Phase | Visible (s) | enable window (s) | Layer | Contents |
|---|---|---|---|---|
| 1 — collage hook | 0.00 – 3.42 | [0.00, 3.62) | collage | collage.png + centered speaker pip |
| 2a — summer | 3.42 – 7.08 | [3.42, 7.28) | reveal | reveal_summer.png + corner pip |
| 2b — spring | 7.08 – 8.74 | [6.88, 8.94) | reveal | reveal_spring.png + corner pip |
| 2c — autumn | 8.74 – 10.60 | [8.54, 10.80) | reveal | reveal_autumn.png + corner pip |
| 2d — winter | 10.60 – 11.56 | [10.40, 11.76) | reveal | reveal_winter.png + corner pip |
| 3 — fullscreen | 11.56 – 23.42 | [11.36, 23.42] | fullscreen | spliced template + burned captions (cues 4-7) |

**Cross-fade implementation:** every adjacent pair has a 200ms overlap window. During that overlap, the outgoing phase's PNG fades to 0 alpha via a `format=yuva420p,fade=t=out:st=…:d=0.2` filter and the incoming phase fades in via `fade=t=in:st=…:d=0.2`. No black/dead frames. The collage window has no incoming crossfade (it starts at t=0); the fullscreen window has no outgoing crossfade (it ends with the reel). Between the gap (3.42–3.62) the *cue 2 audio* is from the spliced HeyGen clip, so the visual transition lands inside the spoken-name moment by design.

## Compositor (one filter_complex pass)

Inputs:
```
[0] spliced.mp4               base speaker video + audio
[1] template_matte.mov        alpha matte (camera/crop reused for spliced)
[2] collage.png               1080×1920 with transparent pip hole
[3-6] reveal_<season>.png     1080×1920, season order summer→spring→autumn→winter
```

Filter graph sketch (numbers below are *illustrative only* — authoritative `enable` windows are in the Timeline table above):

```
[0:v][1:v] alphamerge        → [spk_rgba]
[spk_rgba] crop=$SPEAKER_PIP_CROP  → [spk_crop]

# collage phase: pip at 30% width, centered, y-bias -10%
[spk_crop] scale=324:576     → [pip_collage]
[black][2] overlay,fade=t=out:st=3.42:d=0.2  → [bg_c]
[bg_c][pip_collage] overlay=center,enable='between(t,0,3.62)' → [v0]

# reveal phases: pip at 25% width, bottom-right; each phase fades in + out
[spk_crop] scale=270:480     → [pip_reveal]
[3] fade=t=in:st=3.42:d=0.2,fade=t=out:st=7.08:d=0.2 → [r_summer]
[v0][r_summer] overlay,enable='between(t,3.42,7.28)' → [v1]
[v1][pip_reveal] overlay=BR,enable='between(t,3.42,7.28)' → [v2]
# ... repeat per season with shifted timings ...

# fullscreen phase (no overlays beyond captions)
[v_last][0:v] overlay=0:0,enable='between(t,11.36,23.42)' → [v_final]

# burned captions: drawtext per cue 4-7 with enable='between(t,...)'

audio:
[0:a] anull → [out_a]
```

Output: `-map [v_final] -map [out_a] -c:v libx264 -c:a aac -r 25 -t 23.42`.

### Choices worth flagging

- **One pass, no intermediates.** Same ADR-001 discipline as format-1.
- **`drawtext` for captions, not ASS.** Captions are 1-line per cue, short, no karaoke. `drawtext` per-cue with `enable=between(t,…)` is lighter than ASS.
- **Cross-fade duration:** 200ms in each gap (vs format-1's 400ms default) — punchier reels.

### Two pip concepts (don't confuse them)

`compositor.py` uses two related-but-distinct constants. To avoid confusion in implementation:

1. **`SPEAKER_PIP_CROP`** (constant in `compositor.py`): the rectangle inside the *source* `spliced.mp4` frame that contains the host's head+shoulders. Derived once from a frame analysis on the template; same template = same crop. Format: `(x, y, w, h)` in source pixels.
2. **`speaker_pip` (brief config)**: the *output* geometry — where the cropped pip lands in the 1080×1920 reel and at what scale. Per-phase (`collage` vs `reveal`). Exposed so we can A/B layouts without touching code.

## Portrait generation

`portrait_gen.generate_seasonal_portraits(photo, *, cache_dir=None, gemini=None, prompt_version=None) -> dict[season, Path]`.

- Reuses `smm.recolor.cache.RecolorCache` with namespace `format2_portraits`.
- Cache key: `(sha256(photo bytes), season, _PROMPT_VERSION)`.
- Prompts loaded from `assets/smm/seasons.json` at import time (file is JSON, hot-tunable without code change).
- **No RVM rematte** — portraits go into rectangular quadrants, not as cutouts.
- **No silent fallback.** Failure on any season → `Format2Error("portraits", ...)`.

### seasons.json schema

```json
{
  "version": 1,
  "order": ["summer", "spring", "autumn", "winter"],
  "seasons": {
    "summer": {
      "label": "summer",
      "prompt": "Restyle as Color-Analysis Summer archetype: cool, light, muted palette. Soft ashy-blonde or light-brown hair, soft rose lipstick, blue-grey blazer or top. Preserve face geometry, pose, gaze. Photorealistic, fashion editorial."
    },
    "spring": {
      "label": "spring",
      "prompt": "Restyle as Color-Analysis Spring archetype: warm, light, bright palette. Golden-blonde or warm honey hair, peachy-coral lipstick, peach or warm pink top. Preserve face geometry, pose, gaze. Photorealistic, fashion editorial."
    },
    "autumn": {
      "label": "autumn",
      "prompt": "Restyle as Color-Analysis Autumn archetype: warm, deep, muted palette. Rich auburn or copper-red hair, terracotta or warm brick lipstick, olive or rust blazer/top. Preserve face geometry, pose, gaze. Photorealistic, fashion editorial."
    },
    "winter": {
      "label": "winter",
      "prompt": "Restyle as Color-Analysis Winter archetype: cool, deep, bright palette. Jet-black or very dark cool-brown hair, deep berry or cool red lipstick, navy or black jewel-tone top. Preserve face geometry, pose, gaze. Photorealistic, fashion editorial."
    }
  }
}
```

Prompts are starter text — wording will be iterated during implementation, not in this spec. `version` bumps invalidate cache via `_PROMPT_VERSION`.

## Asset contracts (committed in repo)

```
assets/smm/
├── reel_format_2_speaker_template.mp4          # local-only, gitignored (22 MB); see "Manual asset setup" below
├── reel_format_2_speaker_template.srt          # NEW — whisper-built, hand-verified
├── reel_format_2_speaker_template_matte.mov    # generated on first run; gitignored
├── reel_format_2_speaker_template_matte.sha256 # committed; runtime verifies
└── seasons.json                                # NEW
```

The matte `.mov` is too big for git. **Decision:** generate-on-first-run, sha256-pinned, gitignored cache (`assets/smm/cache/`). Same model as the recolor cache today. The `.sha256` file is committed so we can detect cache drift.

### Manual asset setup (for fresh clones)

The 22 MB `reel_format_2_speaker_template.mp4` is gitignored and not part of any commit. On a fresh clone:

1. Obtain the source `.mp4` (re-record via HeyGen with look_id `85f45a9e538d4d5a8af8b33825030367`, or copy from an existing checkout).
2. Place it at `assets/smm/reel_format_2_speaker_template.mp4`.
3. Confirm with `git check-ignore -v assets/smm/reel_format_2_speaker_template.mp4` (should match `assets/`).
4. Tests that need the .mp4 (`test_existing_template_video_present_on_disk`, plus all workstream-3+ rendering tests) skip cleanly if the file is absent.

The committed SRT (`reel_format_2_speaker_template.srt`) is whisper-built from this exact `.mp4` — if you re-record the template, you must re-generate the SRT and verify the cue boundaries still match the spec's seven-cue table.

## Error handling

- Single typed error: `Format2Error(stage, run_dir, cause)`.
- Stages: `validate | heygen | portraits | matte | splice | overlays | compose`.
- **No silent fallbacks.** Any partial failure fails the whole reel.
- Resume rule (copied from format-1): a stage is skipped iff every expected artifact under `run_dir` exists AND `--no-cache` was not passed.
- Logs teed to `run_dir/orchestrator.log` via the same `_attach_run_log` contextmanager pattern format-1 uses.

## Testing strategy

| Test file | Validates | Mocking |
|---|---|---|
| `test_smm_format2_brief.py` | schema load/save/validate, name length, photo-exists check, cue index bounds | none |
| `test_smm_format2_seasons.py` | seasons.json parses; exactly 4 keys; each has label + prompt | none |
| `test_smm_format2_splice.py` | splice math: pre/post boundaries, silence padding, budget overflow → error | mocked ffmpeg invocation; real SRT parse |
| `test_smm_format2_portraits.py` | cache hit returns existing PNGs, cache miss invokes stub, prompt-version bump invalidates | Gemini client stubbed |
| `test_smm_format2_overlays.py` | PIL collage + reveal render 1080×1920 PNGs with correct alpha holes | none |
| `test_smm_format2_compositor.py` | filter_complex string + ffmpeg argv are correct for a fixture brief | snapshot tests |
| `test_smm_format2_orchestrator.py` | stage skipping, resume rule, error wrapping, run-dir layout | every external dep monkeypatched |
| `test_smm_format2_overlay_baseline.py` | md5 baseline for collage + reveal PNGs | `RUN_PNG_BASELINE=1` gated |
| `tests/integration/test_format2_full_render.py` | end-to-end with cached HeyGen+Gemini stubs + real ffmpeg | `RUN_FFMPEG=1` gated |

External-API tests behind `RUN_EXTERNAL=1` — not in default CI.

## Open items (to resolve during writing-plans)

1. **`SPEAKER_PIP_CROP` source-frame coords.** Exact `(x, y, w, h)` derived from a one-shot frame analysis on the template once the matte is rendered. Checked in as a constant in `compositor.py`. Distinct from the brief's per-phase `speaker_pip` output geometry.
2. **Cross-fade easing.** Linear vs ease-out. Start linear; revisit if reels feel mechanical.
3. **Caption text for cues 4-7.** They come straight from the SRT cue text today; consider whether we want to shorten ("write your guess" vs full sentence) for TikTok-style brevity.
4. **Look-id voice pairing.** Look `85f45a9e538d4d5a8af8b33825030367` may be best matched with a non-default voice for vocal continuity with the recorded template. Verify during stage A implementation; record decision in `smm.heygen.defaults` or `brief.heygen.voice_id`.

None of these block the plan; they get resolved with concrete numbers as the implementation lands.

## Sequencing

Five workstreams, mostly parallel:

1. **Bootstrap + brief + seasons.json + CLI scaffolding.** No external calls.
2. **Portrait generation + cache integration.** Independent of HeyGen.
3. **Splice + matte stages.** Pure ffmpeg / RVM.
4. **Overlays (PIL).** Pure compute; PNG baselines.
5. **Compositor + orchestrator integration.** Glues everything.

Each gets its own writing-plans pass when its prerequisites are in.
