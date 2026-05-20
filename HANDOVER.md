# Project Handover

You've inherited `creative-pipeline`. This document is the human-readable orientation: what it is, how it's organized, how to run it, what's done, what's open. Pair it with `CLAUDE.md` (operational notes for AI assistants) and `docs/ARCHITECTURE.md` (the canonical module-by-module reference).

## What this project does

Two distinct video-generation pipelines live in this repo. They share infrastructure (Python 3.11, Poetry, ffmpeg conventions, Docker compose, the `assets/smm/` folder for SMM assets) but very little code.

### 1. Ad generator (the "creative pipeline")

Turns a creative brief into a finished vertical ad. Pulls clips from an asset library, generates a voiceover with ElevenLabs, builds karaoke-style ASS captions, mixes background music, and renders to MP4.

**Entry points**
- Streamlit web UI: `make ui` (or `make docker-up` → http://localhost:8501) — 4-step wizard (brief → segments → assets → render) with human-in-the-loop review.
- CLI: `python -m src generate --brief "..."` or `python -m src render ...`

**Notable capabilities**
- **Two retrieval tiers.** `FAST` is SigLIP-only top-k by content similarity. `ALIGNED` (ADR-010) plans a shot list with an LLM, retrieves candidates per shot via reciprocal-rank fusion (content + style + caption), and re-ranks with a Gemini vision judge. ALIGNED is slower and costs more but produces visibly better matches.
- **Script-aware rewrite (ADR-014).** Pre-TTS pass detects script segments your library can't visually serve, rewrites just those segments, and re-checks coverage. A regression guard reverts rewrites that score worse than the original. Off by default.
- **Character consistency (ADR-012).** ArcFace face detection during ingest clusters recurring people; a brief can target one character so the ad uses footage of that person, falling back to generic clips when on-topic footage of them is missing.
- **Dense-caption hybrid retrieval (ADR-013).** Each asset gets a 1-2 sentence Gemini caption embedded into SigLIP text-space; retrieval blends visual and caption rankings via RRF. On by default.
- **Caption and music re-editing.** After a render, intermediate files are kept in `output/.intermediates/`. Editing captions or swapping background music re-mixes only what changed (~85-90% faster than a full re-render). 6-hour TTL sweep on startup.
- **Google Drive ingest.** `python -m src drive ingest-folder --recursive` pulls raw footage, scene-detects, embeds, auto-tags, runs face detection, and stores in Postgres+pgvector. Single source of truth for the asset library.

**Asset library**
- PostgreSQL 17 with the pgvector extension.
- Schema covers `source_videos`, `assets` (scene clips with dual 1152d SigLIP + 149d HSV embeddings), `asset_keyframes` (5 frames per asset), `characters` + `asset_characters` + `character_face_samples`, `generated_videos` (tracked renders).
- Migrations are additive only; `db.migrate()` runs on container boot via `docker-entrypoint.sh`.

### 2. SMM color-combos (`src/smm/`)

A second pipeline aimed at a single creative format: a HeyGen avatar speaks a script about color combinations while Pantone cards and recolored model cutouts overlay each segment. CLI only — no web UI.

**Entry point**: `python -m smm reel script.txt -o reel.mp4`

**Pipeline shape**
```
script.txt → HeyGen render → source.mp4 + source.srt
       └────────────────────────────┐
                                    ▼
                         LLM extractor → brief.yaml
                                    │
       ┌────────────────────────────┘
       ▼
silence_trim → trimmed.mp4 + retimed.srt
matter (RVM) → matted.mov                 ┐
pantone_card_renderer → card PNGs         │
model_recolor (Gemini + cache + RVM) → cutout PNGs
                                          ▼
                              compositor (1 ffmpeg pass) → reel.mp4
```

The brief is the central contract. Once it's written, the render half is deterministic and pure (no LLM calls). The extraction half (script + SRT cues → segments) is independently re-runnable. Each subcommand is a clean step:

- `smm extract` — LLM extraction only (Gemini 2.5 Flash, JSON mode)
- `smm render-source` — HeyGen API call + silence trim
- `smm render` — pure rendering from a finalized brief
- `smm reel` — full orchestrator
- `smm prebake` — stub for batch cache warming (deferred)

**Sub-specs** (`src/smm/specs/`) are the contract for each module:
- `00-architecture.md` — module layout + brief schema + CLI surface
- `01-script-to-brief.md` — extractor
- `02-heygen-source.md` — HeyGen client
- `03-silence-trim.md` — silence trim + SRT retiming
- `04-pantone-cards.md` — card renderer (port from POC)
- `05-color-matched-models.md` — Gemini recolor + cache + RVM rematte
- `06-compositor.md` (and `06b` follow-up) — ffmpeg compositor with per-element directional transitions
- `07-orchestrator.md` — end-to-end glue + run-dir layout + resume rules

## High-level architecture

`docs/ARCHITECTURE.md` is the canonical module-by-module reference. `docs/ARCHITECTURE-VISUAL.md` has Mermaid diagrams (system context, containers, components, ER, value streams). The interactive HTML version lives at `docs/architecture/index.html`:

```bash
python -m http.server 8000 -d docs/architecture
# then open http://localhost:8000
```

Block view of the ad generator:

```
        ┌─── Streamlit UI ───┐    ┌─── CLI (python -m src) ───┐
        └─────────┬──────────┘    └────────────┬──────────────┘
                  │                            │
                  └────────── Stage2Pipeline ──┘
                                  │
              ┌───────────────────┼───────────────────────────┐
              ▼                   ▼                           ▼
       BriefProcessor      ScriptAwareRewriter           AssetSelector
       (LLM: brief →       (optional pre-TTS)            ├── FAST: SigLIP top-k
        segments + tags)                                 └── ALIGNED:
                                  │                          ShotPlanner →
                                  ▼                          RRF (content+style+caption) →
                          Voiceover (ElevenLabs)             VisionJudge (Gemini)
                                  │
                                  ▼
                          Stage1Pipeline
                          ├── VideoComposer (xfade or hard cut)
                          ├── AudioMixer (transition SFX, clip-audio crossfade)
                          ├── BackgroundMusicMixer (volume / loop / duck / fade)
                          └── CaptionGenerator (ASS, 12 presets)
                                  │
                                  ▼
                              output/*.mp4
                          (intermediates kept for re-edits)
```

External services it talks to:

| Service | Used for | Required? |
|---|---|---|
| ElevenLabs | TTS with word-level timestamps | Yes (ad pipeline) |
| Google Gemini | Brief processor, vision judge, captioner, SMM extractor + recolor, narration rewriter, script-aware rewrite | Yes |
| OpenAI | Optional fallback brief processor | No (set `LLM_PROVIDER=openai` to use) |
| HeyGen | Avatar render (SMM) | Only for SMM |
| Google Drive | Ingest raw footage | Optional |
| HuggingFace Hub | First-run model downloads (SigLIP 2, InsightFace) | Implicit |

## Repo layout

```
creative_pipeline/
├── README.md, CLAUDE.md, HANDOVER.md  ← you are here
├── pyproject.toml, poetry.lock        ← Poetry deps
├── Makefile                           ← canonical commands
├── Dockerfile, docker-compose.yml,
│   docker-entrypoint.sh               ← UI + CLI + Postgres containers
├── .env.example                       ← copy → .env
├── src/                               ← Python package
│   ├── cli.py + __main__.py           ← `python -m src`
│   ├── config.py                      ← Pydantic Settings
│   ├── pipeline/                      ← Stage1, Stage2, brief processing,
│   │                                    asset selection, alignment, infra
│   ├── ffmpeg/                        ← composer, audio mixer, music mixer,
│   │                                    transition catalogue (58 xfades)
│   ├── voiceover/, captions/          ← ElevenLabs + ASS generation
│   ├── assets/                        ← DB, embeddings, ingest, face detect,
│   │                                    captioner, Drive
│   ├── ui/                            ← Streamlit wizard + pipeline_runner
│   └── smm/                           ← second pipeline (CLI: python -m smm)
│       ├── cli.py + orchestrator.py + render_pipeline.py
│       ├── brief.py + pantone.py + paths.py
│       ├── extraction/, heygen/, source_prep/,
│       │   overlays/, recolor/, compositor/
│       └── specs/                     ← 8 sub-spec docs (00-07)
├── tests/                             ← pytest, ~71 files,
│                                        29 SMM-specific
├── docs/
│   ├── ARCHITECTURE.md                ← canonical reference
│   ├── ARCHITECTURE-VISUAL.md +
│   │   architecture/                  ← Mermaid + SVG + interactive HTML
│   ├── adr/                           ← 14 ADRs, append-only
│   └── superpowers/                   ← specs/, plans/, reviews/, HANDOFFs
├── prompts/                           ← LLM prompts for the ad pipeline
├── briefs/                            ← example brief YAMLs
├── scripts/                           ← one-shot tools (POC builders, eval,
│                                        Pantone gen, voice fetcher,
│                                        HeyGen probes, RVM matte tests)
├── eval/alignment/                    ← FAST vs ALIGNED eval harness
├── migrations/                        ← raw SQL (one file; live migrations
│                                        live in src/assets/database.py)
├── assets/                            ← gitignored bulky data; subfolders
│   ├── music/                         ← background music MP3s
│   └── smm/                           ← palette.json, runs/, models/cutouts/,
│                                        recolored_cache/, combo_overlays/,
│                                        combo_cards/, sfx/
└── output/                            ← gitignored render outputs
    └── .intermediates/                ← caption/music re-edit cache
```

## Setup walkthrough for the new owner

1. **Clone, install Poetry deps**

   ```bash
   make install
   ```

2. **Copy `.env.example` → `.env`** and fill in keys you'll actually use. Minimum to render an ad: `ELEVENLABS_API_KEY` + `GEMINI_API_KEY`. For SMM, also `HEYGEN_API_KEY`. For Drive ingest, drop `client_secret_*.json` into `drive-creds/` and run `make drive-auth`.

3. **Pick host or Docker**

   - **Docker** (preferred — gives you Postgres + the UI in one shot):
     ```bash
     make docker-up         # builds, runs migrations, exposes :8501
     make docker-logs       # tail UI
     make docker-down       # stop
     make docker-cli CMD="python -m src assets stats"   # one-off CLI
     ```
   - **Host venv** (assumes you have a local Postgres on :5432 with pgvector and ffmpeg installed):
     ```bash
     # Postgres: createdb creative_pipeline; CREATE EXTENSION vector;
     make ui                # Streamlit
     make test              # pytest
     ```

4. **Smoke-check ffmpeg**

   ```bash
   python -m src test-ffmpeg     # checks ffmpeg, ffprobe, libass
   ```

5. **Ingest some footage** (optional but the asset pipeline needs assets)

   ```bash
   python -m src assets ingest directory path/to/footage --recursive
   # or via Drive:
   make drive-auth
   make drive-ingest
   ```

6. **First render**

   ```bash
   python -m src generate --brief "Your brief text" --duration 30
   # or open the Streamlit wizard
   ```

## Operational notes

**Gitignored / not in transfer.** `.env`, `drive-creds/token.json`, `client_secret_*.json`, `output/`, `assets/smm/recolored_cache/`, the Postgres `pg_data` volume, the previous owner's local Claude Code memory at `~/.claude/projects/-Users-...-creative-pipeline/memory/`. The new machine starts these fresh.

**Branches.** `main` is the integration branch. There is a long list of `smm-*` and `feature/*` branches in the local repo; many are already merged into local `main`. Before transfer, `git branch --merged main` and prune. Per memory, the local `main` was 207 commits ahead of `origin/main` at one point — confirm and push before handing the repo over.

**Working tree state at handover.** `git status` shows seven modified SMM files (`brief.py`, `compositor/ffmpeg_graph.py`, `extraction/prompts.py`, `overlays/compose_state.py` and matching tests) plus untracked `.claude/`, `.superpowers/`, `tmp/`. Decide: commit, stash, or discard before transfer.

**ADR cadence.** When a load-bearing decision is made, write an ADR in `docs/adr/` with the next number and update `docs/adr/README.md`. Existing 14 ADRs cover the major calls (subprocess over ffmpeg-python, voiceover-driven duration, multi-vector keyframes, character consistency, caption hybrid retrieval, etc.).

**Test gates.** Default `make test` is fast and offline. External-API tests are gated:
- `RUN_FFMPEG=1` — exercises real ffmpeg subprocess (SMM compositor smoke tests)
- `RUN_PNG_BASELINE=1` — md5 baseline for compose_state PNGs
- `RUN_EXTERNAL=1` — hits HeyGen / Gemini for real (costs money)

**Costs.** Brief processor with Gemini ~$0.001-0.005 per brief. Asset captioner ~$0.0002 per asset. Vision judge in ALIGNED tier varies. ElevenLabs $0.0003/char. HeyGen avatar render is the dominant SMM cost.

**Performance hot spots.**
- Asset ingest is single-pass per file: ffprobe → SHA-256 → scene detect → 5 keyframe extraction → SigLIP + HSV + face detect + caption. Add concurrency carefully — the embedding model is GPU-bound on first call.
- Render time dominated by ffmpeg `filter_complex` (transitions, audio mix, subtitle burn). Re-burn captions / re-mix music are cheap because they reuse intermediates.
- SMM recolor is Gemini-bound; the per-(base, contrast, src_idx) cache makes repeat reels essentially free.

## What to bring to the new machine

Source code transfers via git. Everything below is gitignored and needs to come across out-of-band — or be rebuilt on the new machine.

**Required**
- `.env` — API keys (`ELEVENLABS_API_KEY`, `GEMINI_API_KEY`, `HEYGEN_API_KEY` for SMM, optionally `OPENAI_API_KEY`).
- `assets/smm/palette.json` and `assets/smm/pantone_colors.json` — the SMM color registry. Tiny, hand-curated. Essential.
- `assets/smm/models/cutouts/` — source PNG cutouts for the model row. Recolor input.
- `assets/smm/sfx/` — transition sound effects used by the SMM compositor.
- `assets/music/` — background music MP3s for the ad pipeline (only ones you want available).

**Strongly recommended (expensive to rebuild)**
- Postgres `creative_pipeline` database content — re-ingesting a Drive folder runs SigLIP, ArcFace, and Gemini caption per asset; for a 100-clip library this is hours plus dollars. Use `pg_dump` / `pg_restore` to ship it.
- `assets/originals/` and `assets/scenes/` — ingested source videos and split scene clips referenced by the DB. Without these, every DB row points at a missing file. Ship together with the DB dump.
- `assets/smm/recolored_cache/` — keyed by `(base, contrast, src_idx)`. Each entry is a paid Gemini call. Rebuilds automatically by re-running `smm reel` but at real cost.

**Optional (regenerate on demand)**
- `assets/smm/combo_overlays/`, `assets/smm/combo_cards/` — pure PNG render outputs; rebuild from the brief.
- `assets/smm/runs/` — past HeyGen render outputs. Skip unless you want the artifacts.
- `output/` and `output/.intermediates/` — past renders + caption/music re-edit cache. Skip.

**Do not transfer**
- `drive-creds/token.json`, `client_secret_*.json` — sensitive OAuth artifacts. The new owner sets up their own Drive app via `make drive-auth`.
- `.venv/`, `.pytest_cache/`, `.ruff_cache/`, `__pycache__/` — Python cruft.
- `.claude/`, `.superpowers/`, `tmp/` — local agent / scratch directories (now gitignored).

## Open / known issues

- **Frozen frame in aligned mode** (`TODO-frozen-frame-aligned.md`) — primary fix shipped 2026-04-17 via tail-filler in `_select_for_shot_plan`. Three secondary contributors are documented in the file in case the gap regresses past 0.2s.
- **HeyGen v3 transparent avatar** is broken (avatar_iv engine returns failed transparent webm). Use a green-screen fallback or retrain the avatar with the `avatar_4` engine. SMM currently uses opaque source video and composites the speaker as-is.
- **SigLIP threshold** for the script-aware rewrite is calibrated to `0.18` for the current asset library mix. If you swap libraries, recalibrate (see ADR-014).
- **README.md** is short and pre-dates SMM. The information in this doc supersedes it.
- **`prune-orphaned` CLI** exists for cleaning up DB rows whose files vanished — useful periodically.

## Where to go from here

If you're picking up active development:

1. Read `docs/ARCHITECTURE.md` end-to-end. It's long but comprehensive.
2. Skim `docs/adr/` to understand load-bearing decisions and avoid re-litigating them.
3. For SMM work, start with `src/smm/specs/00-architecture.md` and the relevant sub-spec.
4. Check `docs/superpowers/specs/` for the most recent design docs — these capture in-progress thinking.

If you're maintaining without major changes:

1. The `Makefile` is the contract. `make test`, `make lint`, `make docker-up` should always work.
2. Migrations are automatic on container boot. Don't hand-edit DB schema.
3. Renders go to `output/` and intermediates live in `output/.intermediates/`. Both are safe to wipe.

## Conventions worth preserving

These are not enforced by tooling but reflect choices that have already cost time once:

- **No `ffmpeg-python` library.** Build argv lists, call `subprocess.run`. (ADR-001)
- **One `filter_complex` per render.** Don't fall back to per-clip Python video manipulation.
- **DB migrations are additive.** Adding nullable columns is fine; dropping or rewriting is not.
- **Tests use the host venv.** Don't fan out parallel `docker compose` runs from the same worktree.
- **No silent fallbacks in SMM.** Half-rendered output is worse than failure.
- **Document significant changes** in `docs/ARCHITECTURE.md` and a new ADR.
