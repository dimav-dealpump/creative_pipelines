# CLAUDE.md

Operational handover for Claude Code. Read this first; it points at deeper docs rather than duplicating them.

## What this repo is

Two pipelines living in one Python package, sharing the Poetry env, ffmpeg conventions, and SMM asset folder.

| Pipeline | Code | CLI | Output |
|---|---|---|---|
| **Ad generator** ("creative pipeline") | `src/` (everything except `src/smm/`) | `python -m src ...` | Vertical ad MP4 from a brief, using an asset library (Postgres + pgvector + SigLIP 2 + ArcFace). Streamlit UI. |
| **SMM color-combos** | `src/smm/` | `python -m smm ...` | Reel MP4 with HeyGen avatar speaking + Pantone cards + recolored model cutouts. CLI only. |

They are independent enough that you can work on one and ignore the other. They both produce 1080×1920 vertical video via `ffmpeg` subprocess (never `ffmpeg-python` — see ADR-001).

## 30-second orientation

- **Read first:** `README.md`, `HANDOVER.md`, `docs/ARCHITECTURE.md`. The architecture doc is the canonical module-by-module reference (~966 lines). Don't try to re-derive it.
- **Diagrams:** `docs/ARCHITECTURE-VISUAL.md` + `docs/architecture/index.html` (`python -m http.server 8000 -d docs/architecture`).
- **Design decisions:** `docs/adr/` (16 ADRs, append-only). When you make a load-bearing change, add a new ADR.
- **Specs and plans:** `docs/superpowers/specs/` (design docs) and `docs/superpowers/plans/` (implementation plans). The SMM pipeline has its own spec set under `src/smm/specs/00-architecture.md` … `07-orchestrator.md`.

## Setup

```bash
make install              # poetry install
cp .env.example .env      # then fill in API keys
make docker-up            # postgres + Streamlit UI on :8501 (preferred)
# or for host venv:
make ui                   # Streamlit (needs local Postgres on :5432)
make test                 # poetry run pytest
make lint                 # ruff check
```

API keys you need (see `.env.example`):
- `ELEVENLABS_API_KEY` — TTS
- `GEMINI_API_KEY` — brief processor, vision judge, asset captioner, SMM extractor + recolor
- `OPENAI_API_KEY` — optional fallback brief processor
- `HEYGEN_API_KEY` — required only for `python -m smm` flows
- Google Drive OAuth — `drive-creds/` (gitignored), set up via `make drive-auth`

## Running things

```bash
# --- Ad generator ---
python -m src generate --brief "..." --duration 30 --caption-style bold_white
python -m src render --script "..." --clips a.mp4 b.mp4
python -m src assets ingest file path/to.mp4
python -m src assets stats
python -m src drive ingest-folder --recursive
python -m src backfill-keyframes      # backfill missing embeddings
python -m src backfill-faces          # backfill face / character data
python -m src assets backfill-captions  # backfill dense captions (ADR-013)
python -m src test-ffmpeg             # smoke-check ffmpeg + libass

# --- SMM color-combos ---
python -m smm reel script.txt -o reel.mp4 [--speedup 1.25]   # full: HeyGen → extract → render
python -m smm render-source script.txt -o run_dir/            # HeyGen + silence trim only
python -m smm extract script.txt source.srt -o brief.yaml
python -m smm render brief.yaml -o reel.mp4 [--rebuild-matte] [--rebuild-overlays] [--speedup 1.25]

# --- SMM format-2 (per-celebrity seasonal reels) ---
python -m smm format2 "Name" path/to/photo.jpg -o output/name_reel.mp4   # positional: auto-uses assets/smm/format2_cta.mp4 if present
python -m smm format2 "Name" path/to/photo.jpg -o out.mp4 --cta-clip assets/smm/format2_cta_indigo.mp4   # swap CTA variant
python -m smm format2 "Name" path/to/photo.jpg -o out.mp4 --no-cta --speed 1.2   # skip CTA, retime to 1.2×
python -m smm format2 --inputs brief.yaml -o out.mp4 [--run-dir DIR] [--speed FLOAT]   # full brief control
```

`make` targets and Docker variants are in `Makefile`. `docker-entrypoint.sh` runs `AssetDatabase.migrate()` before each container command.

## Hard rules — do not break

These come from past incidents. Violating them silently re-creates bugs that took real time to diagnose.

1. **DB migrations are strictly additive.** Never `DROP`, `TRUNCATE`, or overwrite columns/rows on `assets`, `source_videos`, `characters`, `generated_videos`. New columns only. Migrations run on every container start via `db.migrate()`.
2. **Layered video compositing is one ffmpeg `filter_complex` pass.** Python is for ML steps (embeddings, face detection, recolor) and graph construction only. Don't introduce per-clip Python video manipulation.
3. **Tests run on host venv pytest.** `poetry run pytest` or `make test`. Avoid spinning up `docker compose` for tests in parallel from the same worktree (they collide on the DB volume).
4. **No `ffmpeg-python` library.** Build argv lists and call `subprocess.run` directly (ADR-001). All ffmpeg modules in this repo follow this.
5. **No silent fallbacks in SMM.** If recolor or HeyGen fails for one segment, fail the whole reel. Half-rendered output is worse than no output. (`src/smm/specs/00-architecture.md` "Error handling philosophy".)
6. **External-API tests are gated** (`RUN_EXTERNAL=1`, `RUN_FFMPEG=1`, `RUN_PNG_BASELINE=1`). Default `pytest` must stay free.
7. **After a significant change**, update `docs/ARCHITECTURE.md` and add an ADR if the decision is load-bearing. The user expects this — see "Feedback" section below.

## Conventions in this codebase

- **Python 3.11**, Pydantic v2 settings, `dataclasses` everywhere, type hints throughout. `from __future__ import annotations` is standard.
- **Logging** via `logging.getLogger(__name__)`. Stage1Pipeline has a `_run_step()` wrapper that times each step and chains exceptions as `RuntimeError(f"Stage1 failed at step '{name}'")`.
- **Caption presets** live in `src/captions/ass_generator.py::CAPTION_PRESETS` (12 presets). Single source of truth — referenced from CLI, Stage2, PipelineRunner, and the Streamlit caption form.
- **Configuration** centralized in `src/config.py::Settings`; one module-level singleton `settings`.
- **SMM paths** all anchor at `smm.paths.PROJECT_ROOT` so the SMM CLI works from any CWD. User-supplied paths inside a brief are CWD-relative.
- **SMM brief contract** (`src/smm/brief.py`): `cue_range: [int,int]` (not seconds) for re-render robustness; `halves` is a list of 1-2 entries; strict palette validation against `assets/smm/palette.json`.

## Repo layout cheat sheet

```
src/
├── __main__.py            # python -m src → src.cli.main
├── cli.py                 # argparse for the ad generator
├── config.py              # Settings (Pydantic) + settings singleton
├── pipeline/              # Stage1 + Stage2, BriefProcessor, AssetSelector,
│                          # ShotPlanner, VisionJudge, NarrationRewriter,
│                          # ScriptAwareRewriter, intermediates, llm_provider,
│                          # hybrid_retrieval, keyframe_cache
├── ffmpeg/                # VideoComposer, AudioMixer, BackgroundMusicMixer,
│                          # TransitionType (58 xfades + NONE)
├── voiceover/             # ElevenLabs TTS + segment_mapper
├── captions/              # ASS generator, 12 presets
├── assets/                # AssetDatabase, EmbeddingService, AssetIngestor,
│                          # FaceDetector, AssetCaptioner, DriveConnector
├── ui/                    # Streamlit wizard (4-step) + pipeline_runner
└── smm/                   # color-combos pipeline (CLI: python -m smm)
    ├── cli.py             # render | extract | render-source | reel | prebake
    ├── orchestrator.py    # text → reel.mp4 glue
    ├── render_pipeline.py # brief → reel render path
    ├── brief.py           # Brief dataclass + YAML load/save/validate
    ├── extraction/        # Gemini-driven script → segments + outro
    ├── heygen/            # API client (render + SRT sidecar) — ADR-style notes inline
    ├── source_prep/       # silence_trim + RVM matte
    ├── overlays/          # pantone_card + compose_state (PNG generation)
    ├── recolor/           # Gemini image-edit + cache + RVM rematte
    ├── compositor/        # ffmpeg_graph (one filter_complex pass) + sfx
    └── specs/             # 8 sub-spec docs (00..07)

tests/
├── test_smm_*.py          # 29 SMM test files (~421 cases)
└── test_*.py              # ad-generator tests (asset_selector, brief_processor,
                           # composer, captions, intermediates, hybrid_retrieval,
                           # script_aware_rewrite, …)
docs/
├── ARCHITECTURE.md         # canonical module-by-module reference
├── ARCHITECTURE-VISUAL.md  # Mermaid diagrams + ER + coverage tables
├── architecture/           # SVG + interactive HTML companions
├── adr/                    # ADR-001..016 + README index
└── superpowers/            # specs/, plans/, reviews/ for major features
prompts/                    # LLM prompts (brief_processor*, narration_rewriter,
                            # script_aware_*, shot_planner, asset_captioner,
                            # SMM uses src/smm/extraction/prompts.py)
scripts/                    # one-shot tools (POC builders, eval harnesses,
                            # Pantone card generation, voice fetcher,
                            # HeyGen probes, RVM matte tests)
briefs/                     # example brief YAMLs (e.g. full_color_combos.yaml)
migrations/                 # raw SQL — only one file; live migrations are in
                            # src/assets/database.py::migrate()
eval/alignment/             # offline eval harness for FAST vs ALIGNED tier
```

## ADRs to know about

- **ADR-001** — `subprocess` over `ffmpeg-python`
- **ADR-002** — two-pass xfade approach
- **ADR-005** — voiceover-driven segment durations (TTS first, then asset selection)
- **ADR-006/011** — background music + post-render music re-edit via intermediates
- **ADR-008** — caption re-editing without re-render via `output/.intermediates/`
- **ADR-009** — multi-vector keyframe embeddings (5 keyframes/asset)
- **ADR-010** — shot list + Gemini vision-judge alignment (the ALIGNED tier)
- **ADR-012** — character consistency (ArcFace + clustering)
- **ADR-013** — dense-caption hybrid retrieval (Gemini caption → SigLIP text embed → RRF fusion). Default ON.
- **ADR-014** — script-aware assembly (pre-TTS rewrite of weakly-covered segments). Default OFF.
- **ADR-015** — SMM palette expansion (curated 29 → ~1037 colors, synonyms retired).
- **ADR-016** — SMM standard-reel speedup as filter-graph post-process. `compositor.speedup` (default 1.0, range [1.0, 2.0]) is the **recommended** speedup mechanism: applied inside `build_compose_argv` after `build_filter_complex` returns, so video + audio + captions + SFX + transitions all retime uniformly in one ffmpeg pass with no second re-encode and no quality loss. The 1.0 default is byte-identical to the pre-feature output — all existing baselines stay green. The earlier `audio_speedup` field (mid-pipeline `atempo` injected by `silence_trim`) is superseded by this knob; leave it at its default (1.0) for new work.
- **ADR-017** — SMM format-2 reel speed as a per-brief field. `compositor.speed` (default 1.25, range [1.0, 2.0]) promotes the previously-hardcoded `SPEED` constant in `src/smm/format2/compositor.py` to a YAML knob, with a CLI override `--speed FLOAT`. The 1.25 default reproduces every previously-shipped format-2 baseline. Format-2 + format-1 keep distinct field names (`speed` vs `speedup`) because their defaults differ and unifying would imply the 1.25 is a knob to disable rather than the user-validated reference reel.

## Test gates

```bash
make test                          # default pytest (no external calls, no ffmpeg subprocess)
RUN_FFMPEG=1 pytest -k smm         # SMM ffmpeg integration
RUN_PNG_BASELINE=1 pytest -k baseline   # md5 baseline for compose_state PNGs
RUN_EXTERNAL=1 pytest -k external  # real HeyGen/Gemini calls (cost money)
```

`tests/conftest.py` and individual test files declare which env vars they require.

## Known in-flight items

These are visible from the working tree and recent commits — confirm by reading the actual files before relying on this list.

- **Uncommitted changes** (`git status`): 7 modified SMM files (`brief.py`, `compositor/ffmpeg_graph.py`, `extraction/prompts.py`, `overlays/compose_state.py` and matching tests). Untracked: `.claude/`, `.superpowers/brainstorm/2973-1777280384/`, `tmp/`. Decide whether to commit/discard before transfer.
- **Many local branches not pushed:** `smm-bootstrap`, `smm-extractor`, `smm-heygen-impl`, `smm-recolor`, `smm-compositor`, `smm-feedback-bundle`, `smm-fb2-speedup`, `smm-fb6-transitions`, plus older `feature/character-consistency`, `feature/keyframe-embeddings`, `feature/alignment-eval-harness`. Most have already been merged to local `main`. Run `git branch --merged main` before deleting.
- **Frozen-frame in aligned mode** (`TODO-frozen-frame-aligned.md`): primary fix shipped 2026-04-17 (tail-filler in `asset_selector._select_for_shot_plan`); document lists 3 secondary contributors that may still need work if the gap regresses past 0.2s.
- **HeyGen v3 transparent avatar:** known broken (avatar_iv engine returns failed transparent webm). Use green-screen fallback or retrain avatar with `avatar_4`. (Memory: 2026-04-27.)
- **SigLIP threshold for script-aware rewrite** is calibrated to 0.18 for the current library (Findies/Amazon UGC). Re-calibrate when the library composition changes substantially.

## Workflow expectations

The previous owner uses a fast LLM-driven workflow with the `superpowers` skill set (brainstorming → writing-plans → executing-plans → requesting-code-review → finishing-a-development-branch). The plan/spec docs in `docs/superpowers/` are the artifacts. If you're working in this repo and the user invokes one of those skills, follow the skill — don't shortcut.

Documentation hygiene the user expects after each significant change:
- Update `docs/ARCHITECTURE.md` for module changes
- Add an ADR for load-bearing decisions
- For SMM, update the relevant `src/smm/specs/0X-*.md` sub-spec doc

## What is NOT in the repo

These live outside the project tree and the new owner will need to re-create them:
- `.env` (API keys — gitignored)
- `drive-creds/token.json` and `client_secret_*.json` (OAuth — gitignored)
- The user's personal Claude Code memory at `~/.claude/projects/-Users-...-creative-pipeline/memory/` — this is local to the previous owner's machine and is **not** transferred with the repo. The new owner's Claude Code will start a fresh memory directory.
- `output/` (gitignored, may contain prior renders)
- `assets/smm/recolored_cache/` (gitignored Gemini recolor cache; rebuilds on first run)
- The Postgres DB volume (`pg_data` named volume) — fresh DB on the new machine.

## When unsure

1. Search `docs/superpowers/specs/` for a design doc on the area you're touching.
2. Search `docs/adr/` for a constraint or decision.
3. For SMM, the sub-specs in `src/smm/specs/` are the source of truth for behavior contracts.
4. Read the corresponding test file — they encode invariants that aren't documented elsewhere.
