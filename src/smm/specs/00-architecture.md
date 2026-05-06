# SMM color-combos pipeline — architecture spec

**Status:** design approved 2026-04-30 (brainstorming session)
**Related:** `docs/color_combos_ffmpeg_pipeline.md` (POC), `docs/color_combos_python_compose.md` (reference)

## Goal

Turn a plain VO script into a finished SMM color-combos reel — HeyGen avatar speaking the script, Pantone cards for the named colors, model cutouts recolored to match each segment's combo. End-state CLI is `smm reel <script.txt> -o reel.mp4`.

## Why

POC scripts in `scripts/build_color_combos*.py` produce great output but are one-shot per reel: the segments table is hardcoded, the speaker MP4 is uploaded by hand, and the model cutouts are random. Scaling to "20 reels from 20 scripts" needs the pipeline to be data-driven, modular, and re-runnable.

## End-to-end pipeline

```
                                            (extractor uses
                                             script + cues to
                                             emit segments)
                                                  │
                                                  ▼
script.txt ──► HeyGen ──► source.mp4 + source.srt ──► extractor ──► brief.yaml
   │           render                                                │
   │                                                                 ▼
   └──► (avatar_id, voice_id config) ──► [avatar/voice resolved] ── ┐
                                                                    │
            ┌───────────────────────────────────────────────────────┘
            ▼
brief.yaml ──► silence_trim ──► trimmed.mp4 + retimed.srt ──► matter (RVM) ──► matted.mov
                                                                                  │
brief.segments[*] ──► pantone_card_renderer ──► card_PNGs ──┐                     │
brief.segments[*] ──► model_recolor (Gemini+cache+RVM) ──► recolored_PNGs ──┐    │
                                                                            │    │
                                                                            ▼    ▼
                                                                          compositor ──► reel.mp4
```

The brief is the central contract. Once it's written, rendering is deterministic. The extraction half (LLM-driven) and the rendering half (ffmpeg + image ops) are independently re-runnable.

## Module layout

```
src/smm/
├── __init__.py
├── cli.py                       # `python -m smm <command>` entry
├── brief.py                     # Brief dataclass + YAML/JSON load/save + validate
├── pantone.py                   # color name → hex lookup, palette validation
├── extraction/
│   ├── extractor.py             # LLM call: (script, srt_cues) → ExtractionResult
│   ├── prompts.py               # system prompt with embedded canonical color list
│   └── gemini_client.py         # GeminiClient (gemini-2.5-flash, JSON-mode)
├── heygen/
│   ├── client.py                # render(): POST + poll + download MP4 + SRT
│   ├── defaults.py              # API_BASE, polling/retry constants, default IDs
│   ├── errors.py                # HeygenError + 4 subclasses
│   ├── _http.py                 # internal: httpx.Client factory + load_api_key + 5xx retry
│   └── srt.py                   # parse_srt + write_srt + SrtCue + cue_range_to_seconds
├── source_prep/
│   ├── silence_trim.py          # trim_silence(): ffmpeg silencedetect → cut + retime SRT
│   └── matte.py                 # RVM matting wrapper (port from POC)
├── overlays/
│   ├── pantone_card.py          # PIL card renderer (port from existing)
│   └── compose_state.py         # back/front state PNG generator (port)
├── recolor/
│   ├── gemini.py                # Gemini image-edit client
│   ├── cache.py                 # (base, contrast, src_idx) → PNG path
│   └── pipeline.py              # cache lookup → Gemini → RVM rematte → cache write
├── compositor/
│   └── ffmpeg_graph.py          # filter_complex generator (port + extend)
├── orchestrator.py              # text → reel end-to-end glue
├── specs/                       # this directory
└── tests/
```

**Conventions**
- Each subpackage has one public surface; orchestrator only touches public surfaces.
- POC scripts in `scripts/` stay as thin entry points that import `src/smm/` modules — preserves single-thing-runnable for debugging without code duplication.
- Tests use host venv pytest (no docker compose), one ffmpeg `filter_complex` pass for compositing, Python only for ML steps.
- All asset paths anchor at `smm.paths.PROJECT_ROOT` (resolved from `__file__`); `smm render` works from any CWD. User-supplied paths in the Brief itself (e.g. `source.artifacts.video_path`) are still interpreted relative to CWD — that's the user's path, not a project constant.

## Brief schema

Color validation uses `assets/smm/palette.json` (the curated SMM palette, ~12 colors). The broader `assets/smm/pantone_colors.json` is the gallery used only by the standalone card generator.

```yaml
schema_version: 1

source:
  script: "Red and black is bold. Cream feels elegant. Pink and white..."
  heygen:
    avatar_id: "abc123"
    voice_id: "xyz789"
    aspect_ratio: "9:16"
    speed: 1.0                  # FB2: HeyGen speech-rate multiplier; 1.0 = no change
  artifacts:                    # populated by HeyGen stage
    video_path: "assets/smm/runs/2026-04-30-color-combos/source.mp4"
    srt_path:   "assets/smm/runs/2026-04-30-color-combos/source.srt"
    duration_s: 33.802

trim:                            # populated by silence-trim stage
  applied: true
  silence_threshold_db: -30
  silence_min_s: 0.4
  removed_total_s: 2.1
  audio_speedup: 1.0            # FB2: post-trim atempo multiplier; range [1.0, 2.0]; 1.0 = no change
  trimmed_video_path: "assets/smm/runs/.../trimmed.mp4"
  retimed_srt_path:   "assets/smm/runs/.../trimmed.srt"

segments:                        # populated by extractor; consumed by compositor
  - cue_range: [1, 1]            # SRT cue index (v1: single-cue, start == end)
    base: "red"                  # must exist in palette.json
    halves:
      - { contrast: "black", adj: "bold" }
      - { contrast: "cream", adj: "elegant" }
  - cue_range: [2, 2]
    base: "pink"
    halves:
      - { contrast: "white", adj: "soft" }
      - { contrast: "navy",  adj: "refined" }

outro:                           # optional
  cue_range: [19, 20]
  text: "FIND YOUR STYLE"        # large CTA title (≤40 chars, non-empty)
  cta_subtitle: 'COMMENT  "QUIZ"  →  BIO'  # smaller pill subtitle (≤60 chars, non-empty)

compositor:
  model_row: { slot_w: 460, slot_h: 700, overlap: 0.35, y_offset: 60 }
  transitions:
    left_card: alpha_fade        # or slide_left
    right_card: alpha_fade       # or slide_right
    model_row: alpha_fade        # or slide_down
    caption: alpha_fade
    segment_boundary: alpha_fade
  sfx: { enabled: true, volume_db: -10 }
  transition_s: 0.4              # cross-fade duration in seconds (default 0.4)
```

**v1 contract**

- Each segment must span exactly one SRT cue (`cue_range[start] == cue_range[end]`). Multi-cue segments are reserved for schema_version >= 2.
- Outro is exempt from this rule and may span multiple cues.
- `outro.text` and `outro.cta_subtitle` are both required when `outro` is present. Max lengths: `text` ≤ 40, `cta_subtitle` ≤ 60.
- `transitions` is a per-element map (`left_card`, `right_card`, `model_row`, `caption`, `segment_boundary`); each value must be one of `{"slide_left", "slide_right", "slide_down", "alpha_fade"}`. All default to `"alpha_fade"` (FB6, sub-spec 06b). The obsolete `transitions.default` global field has been removed.

**Three load-bearing decisions**
1. **`cue_range` instead of seconds.** Timing is computed from `(srt_path, cue_range)` at compositor time. Brief survives a re-render of the source — different HeyGen take, same script → same cue structure → same brief still works.
2. **`halves` is a list of 1–2 entries.** v1 enforces 2; schema allows 1 so future single-color segments don't need a schema bump.
3. **Strict color validation.** Every `base` and `contrast` must be a key in `palette.json`. Off-list emit → fail loudly, no near-match silent fallback.

## CLI surface

```
smm extract <script.txt> <srt_path> [-o output.yaml]
    LLM extraction only; emits a `segments:` + `outro:` YAML fragment
    (NOT a full brief.yaml; the orchestrator stitches it with Source/Compositor).
    No HeyGen/render side effects.

smm render-source <script.txt> [-o run_dir/] [--avatar X --voice Y]
    HeyGen render → source.mp4 + source.srt → optional silence trim.

smm render <brief.yaml> [-o reel.mp4] [--rebuild-matte] [--rebuild-overlays] [--legacy-rng]
    End-to-end render from a finalized brief. Pure rendering — no LLM calls.
    --legacy-rng reproduces the original POC byte-equivalent output by using
    the shared Random(42) cutout RNG; default uses per-state deterministic
    seeds derived from (base, contrast, adj) for cache-stable independent samples.

smm reel <script.txt> [-o reel.mp4]
    Full orchestrator: render-source → extract → render.

smm prebake <colors.txt>
    One-time Gemini batch fill of recolor cache. v1: stub returning rc=2;
    full implementation deferred to a future sub-spec — bumping
    `_PROMPT_VERSION` and re-running `smm reel` warms the cache by
    side-effect in the meantime.
```

Each step is independently runnable; orchestrator is the wrapper.

## Testing strategy

| Layer | What it validates | Mocking |
|---|---|---|
| `test_brief.py` | Schema load/save/validate, color validation, cue-range validation | none |
| `test_extraction.py` | Extractor parses LLM output; rejects bad colors/cue ranges; one-retry behavior | LLM stubbed with canned responses |
| `test_srt.py` | Cue index ↔ timestamp; cue-range → seconds | none |
| `test_cache.py` | Manifest read/write, key lookup, prompt-version invalidation | filesystem only |
| `test_compositor_graph.py` | filter_complex string + ffmpeg argv are correctly generated for a given brief | two snapshot tests (filter graph + argv) |
| `test_smm_overlay_baseline.py` | PNG md5 baseline for compose_state output; catches sub-pixel drift | gated by `RUN_PNG_BASELINE=1` (env-bound) |
| `test_smm_paths.py` | All path constants are absolute; load_palette works from any CWD | none |
| `test_smm_render_rng.py` | `_stable_seed` is process-stable, collision-safe, and per-state independent | none |
| `tests/integration/test_full_render.py` | End-to-end: fixture brief → video of expected duration/dimensions | real ffmpeg + RVM, cached HeyGen+recolor |

External-API tests (HeyGen, Gemini) live behind `RUN_EXTERNAL=1` — not in default CI run, since they cost money and need credentials.

## Error handling philosophy

- Every stage raises typed errors (`HeygenRenderError`, `ExtractionError`, `RecolorError`, `CompositorError`); orchestrator catches at boundaries and surfaces with run directory + failed stage name.
- No silent fallbacks. If recolor fails for one cutout, the whole reel fails — don't ship a half-recolored reel.
- Run artifacts (matte cache, recolor cache, intermediate mp4s) survive failures; re-running the orchestrator picks up where it failed.

## Sub-spec index

| # | Workstream | Spec | Status |
|---|---|---|---|
| 0 | Architecture + module bootstrap (this doc) | `00-architecture.md` | implemented 2026-05-01 (`9325d3a`) + render-cleanup (`0e47500`) + cleanup-v2 (`7396483`) |
| 1 | Script → brief LLM extractor | `01-script-to-brief.md` | implemented 2026-05-04 (`67410e0`) |
| 2 | HeyGen speaker render | `02-heygen-source.md` | implemented 2026-05-04 (`234f082`) |
| 3 | Silence trim + SRT re-time | `03-silence-trim.md` | implemented 2026-05-04 (`00eb4cc`) |
| 4 | Pantone card generator (port) | `04-pantone-cards.md` | implemented via bootstrap (`9325d3a`) — spec doc only |
| 5 | Color-matched models (Gemini+cache) | `05-color-matched-models.md` | implemented 2026-05-05 (`d5d6792`); deep-review backlog cleared (`f9364f9`) |
| 6 | Compositor (port + extend with R3/R5) | `06-compositor.md` | port implemented via bootstrap (`9325d3a`); v1 (R3 + SFX + recolor wiring) implemented 2026-05-05 (`9eed2c0`); 06b (per-element directional transitions) implemented 2026-05-06 (`eec2941`) |
| 7 | End-to-end orchestrator | `07-orchestrator.md` | implemented 2026-05-04 (`4f4e9b4`) |

## Sequencing

1. **Sub-spec 0 (this doc) → implement module bootstrap.** Extract POC scripts into `src/smm/` as-is, no new functionality. Brief schema, CLI scaffolding, compositor wired up to consume Brief instead of hardcoded SEGMENTS.
2. **Sub-spec 1 → implement extractor.** Biggest user-visible win on top of the bootstrap.
3. **Sub-specs 2–7 in any order** as priorities dictate. HeyGen (2) probably next since orchestrator (7) depends on it; recolor (5) is the most expensive lift; compositor (6) extensions are polish.

Each sub-spec gets its own writing-plans pass before implementation.
