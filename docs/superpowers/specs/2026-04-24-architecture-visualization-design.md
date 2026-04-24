# Architecture Visualization — Design Spec

**Date:** 2026-04-24
**Status:** Approved (brainstorming phase complete)
**Author:** Dmytro + Claude
**Supersedes:** none

---

## 1. Goal

Produce a deeply-validated, two-view visualization of the entire `creative_pipeline` codebase:

- **Tech / architecture view** — what runs, where, and what it talks to. Containers, external APIs, binaries, entry points. No domain concepts.
- **Business / domain view** — the creative-ad value stream and the asset-library value stream. Pipeline stages, decisions, data transformations. No containers, no ffmpeg.

The visualization must be **self-auditable**: every node links to real source, and two coverage tables prove nothing falls through the cracks.

## 2. Audience

All four audiences matter (ordered by weight): future-self context refresh · LLM agents reasoning about the system before edits · new collaborator onboarding · non-technical stakeholders for the domain view only.

Implication: diagrams must be terse and scannable; prose around them minimal but sufficient for cold-start readers.

## 3. Deliverables

Three artifacts, all committed to the repo.

### 3.1 Primary — `docs/ARCHITECTURE-VISUAL.md`

Single Markdown doc with layered Mermaid diagrams in this order:

1. **Tech view** (C4-style): Context → Container → four Component diagrams.
2. **Business / domain view**: ad-generation value stream, asset-library value stream, FAST-vs-ALIGNED decision.
3. **Data model**: `erDiagram` of all seven Postgres tables with vector-column dimensions annotated.
4. **Coverage & validation appendix**: two generated tables (module coverage + external-surface coverage).

Every node uses Mermaid `click` directives pointing at a real relative path + symbol where applicable.

### 3.2 Static companion — `docs/architecture/architecture-overview.svg`

Single SVG rendered via `mmdc` (`npx @mermaid-js/mermaid-cli`). Combines the Container diagram and the Ad-generation value stream on one canvas — the "one-pager" summary of the whole system. Shareable in Slack / email / external docs without GitHub-render context.

### 3.3 Interactive companion — `docs/architecture/index.html`

Self-contained HTML file loading Mermaid from CDN. Tabs: **Tech · Domain · Data Model · Coverage**. Each diagram uses Mermaid's built-in zoom/pan. Node labels include visible relative paths as click-to-copy text (no editor URI scheme — per Q5 decision, works everywhere, zero assumptions about user setup).

Served locally with `python -m http.server 8000 -d docs/architecture` or opened directly as `file://`.

## 4. Diagram inventory

Ten diagrams total, grouped as follows.

### 4.1 Tech view

| ID | Title | Type | Approx nodes |
|----|-------|------|--------------|
| T1 | System Context | Mermaid `flowchart` | ~10 |
| T2 | Containers (docker-compose) | Mermaid `flowchart` | ~6 |
| T3a | Component: `src/pipeline/` | Mermaid `flowchart` | ~15 |
| T3b | Component: render path (`src/ffmpeg/` + `src/captions/`) | Mermaid `flowchart` | ~8 |
| T3c | Component: asset library (`src/assets/`) | Mermaid `flowchart` | ~12 |
| T3d | Component: UI + CLI entry points | Mermaid `flowchart` | ~15 |

**T1 nodes:** User, Creative Pipeline, ElevenLabs TTS, Google Gemini, OpenAI (optional), Google Drive, HuggingFace model hub, PostgreSQL + pgvector, local filesystem (`assets/`, `output/`, `drive-creds/`, `model_cache/`, `.intermediates/`).

**T2 nodes:** `db` container (pgvector/pgvector:pg17), `ui` container (Streamlit, port 8501), `cli` container (profile="cli"), `pg_data` volume, `model_cache` volume, external edges to ElevenLabs / Gemini / OpenAI / Drive / HF. `docker-entrypoint.sh → AssetDatabase.migrate()` annotated on container boot.

**T3a nodes:** `Stage2Pipeline` (orchestrator) → `BriefProcessor`, `ScriptAwareRewriter`, `VoiceoverGenerator` (via `src.voiceover`), `SegmentMapper`, `AssetSelector` → conditional `ShotPlanner` + `VisionJudge` (ALIGNED) + `hybrid_retrieval.reciprocal_rank_fusion`, `NarrationRewriter`, `Stage1Pipeline`, `intermediates`. Sidecar utilities: `LLMProvider` protocol → `GeminiProvider` / `OpenAIProvider`, `gemini_retry.call_with_retry`, `keyframe_cache`.

**T3b nodes:** `Stage1Pipeline.render()` orchestrating `VideoComposer.compose` (ADR-002 xfade two-pass) → `AudioMixer.mix_transition_audio` → `BackgroundMusicMixer.mix_music_with_voiceover` (ADR-006) → `CaptionGenerator.generate` (ADR-008 caption re-edit path) → `VideoComposer.mix_audio` → `VideoComposer.burn_subtitles`. External: ffmpeg + ffprobe (ADR-001 subprocess).

**T3c nodes:** **Ingest lane**: `AssetIngestor.ingest_file / ingest_from_drive / ingest_drive_folder` → `_detect_scenes` (PySceneDetect) → `_split_and_reencode` (ffmpeg) → `EmbeddingService.embed_asset_full` (SigLIP 2 content + HSV style) → `FaceDetector` (InsightFace ArcFace) → optional `AssetCaptioner` (Gemini) → `AssetDatabase.insert_*`. **Retrieval lane**: query → `EmbeddingService.embed_text / embed_image` → `AssetDatabase.search_by_content / search_by_caption_text / search_by_style / search_two_stage / search_by_content_with_character`.

**T3d nodes:** `src/ui/app.py` → three Streamlit pages (Generate wizard / Library / Search) → `PipelineRunner`. `src/cli.py` → argparse tree: `render`, `generate`, `assets {stats, generations, ingest {file, directory, precut, reingest}, backfill-captions, tags add}`, `drive {auth, ls, folders, ingest, ingest-folder, reingest}`, `backfill-keyframes`, `backfill-faces`, `prune-orphaned`, `test-ffmpeg`.

### 4.2 Business / domain view

| ID | Title | Type | Approx nodes |
|----|-------|------|--------------|
| D1 | Ad-generation value stream | Mermaid `flowchart` | ~12 |
| D2 | Asset-library value stream | Mermaid `flowchart` | ~10 |
| D3 | FAST vs ALIGNED decision | Mermaid `flowchart` | ~6 |

**D1 flow:** `Creative Brief` → `BriefProcessor` → `ProcessedBrief` → [optional] `ScriptAwareRewrite` (Phase A coverage check; Phase B judge loop) → `ElevenLabs TTS` (Voiceover + word timestamps) → `SegmentMapper` (real per-segment durations, ADR-005) → `AssetSelector` → [ALIGNED branch] `ShotPlanner` + `VisionJudge` → `SelectionResult` → [optional] `NarrationRewriter` fallback → `Stage1 Render` → `Final MP4` → `generated_videos` row.

Edge annotations: data type moving, cost incurred (LLM $, TTS $, render sec).

**D2 flow:** Raw Video (local or Drive, dedup by SHA256) → `PySceneDetect ContentDetector` (threshold 27.0, min 1.0s / max 5.0s) → `Split + Re-encode` (ffmpeg → 1080×1920 30fps libx264/aac) → 5 evenly-spaced keyframes → parallel fan-out:
- SigLIP 2 content embedding (1152d, medoid selection)
- HSV + stats style embedding (149d)
- Auto-tags (top-3 of 11 scene descriptions, cosine > 0.15)
- [optional] LLM caption via Gemini → SigLIP text embedding (1152d)
- InsightFace ArcFace (512d per face) → character match or cluster

Fan-in: PostgreSQL writes across 7 tables.

**D3 flow:** Tier gate (`PIPELINE_TIER` env) branches into:
- **FAST** — single-pass embedding search → greedy top-K per segment.
- **ALIGNED** — `ShotPlanner.plan_segment` (target 1.5s shots) → `VisionJudge` rerank over `VISION_JUDGE_TOP_K=12` candidates using keyframe JPEGs. Fallback behavior gated by `VISION_JUDGE_ON_ERROR` ("fail" vs "fallback").

### 4.3 Data model

| ID | Title | Type |
|----|-------|------|
| M1 | ER diagram — 7 tables with pgvector columns | Mermaid `erDiagram` |

**M1 relationships:**
- `source_videos (1) ──< assets (many)` — FK `source_video_id ON DELETE SET NULL`
- `assets (1) ──< asset_keyframes (many)` — FK `asset_id ON DELETE CASCADE`
- `assets (many) ──< asset_characters >── characters (many)` — junction table with `confidence` and `is_primary`
- `characters (1) ──< character_face_samples (many)` — FK `character_id ON DELETE CASCADE`
- `character_face_samples (many) ──> assets (1)` — FK `source_asset_id ON DELETE SET NULL`
- `generated_videos` — standalone; `hook_asset_ids UUID[]` is denormalized reference

**Vector dimensions annotated:**
- `assets.content_embedding vector(1152)` — SigLIP 2 image tower
- `assets.style_embedding vector(149)` — HSV histogram (128d) + stats (21d)
- `assets.caption_embedding vector(1152)` — SigLIP 2 text tower
- `asset_keyframes.content_embedding vector(1152)` + `style_embedding vector(149)`
- `characters.face_embedding vector(512)` — InsightFace ArcFace
- `character_face_samples.face_embedding vector(512)`

IVFFlat indexes noted as comments: lazy-created when row-count thresholds are met (200 rows for asset embeddings, 1000 for keyframes, 50 for characters).

## 5. Validation strategy

"Deeply validated" has two concrete tests. Both must pass before the doc is considered complete.

### 5.1 Source-link test

For every Mermaid node that names a code symbol:

1. Mermaid `click NodeId "relative/path#symbol"` directive present.
2. `Glob` confirms the file exists at that relative path.
3. `Grep` confirms the named symbol (class, function, dataclass, enum member) exists in that file.
4. Any failures listed explicitly — no silent gaps.

### 5.2 Coverage tables

Two tables rendered at the end of `ARCHITECTURE-VISUAL.md`:

**Table A — Module coverage.** Column 1: every `.py` file under `src/` discovered via `Glob "src/**/*.py"`. Column 2: which diagram node owns it. Column 3: the diagram ID (T3a/T3b/T3c/T3d, etc.). Any file mapped to "— (utility/glue, not visualized)" must include a one-line reason.

**Table B — External-surface coverage.**
- Every setting in `src/config.py` → consuming diagram node.
- Every third-party service (pyproject.toml dependencies that are external APIs: `elevenlabs`, `openai`, `google-genai`, `google-api-python-client`) → diagram node.
- Every migration file under `migrations/` → ER node in M1.
- Every env var mentioned in `docker-compose.yml` → either a node or an annotation.

Any gap → either add a node or add an explicit "deliberately excluded" line with justification.

## 6. Tooling

- **Mermaid** — rendering engine for all ten diagrams. Native in GitHub, JetBrains PyCharm, VS Code.
- **mmdc** (`npx @mermaid-js/mermaid-cli`) — used once to render the combined SVG companion. First run downloads Chromium (~120 MB).
- **Plain HTML + Mermaid CDN** — the interactive companion. No build step, single file.

No new repo dependencies added to `pyproject.toml`. `mmdc` is invoked ad-hoc via `npx`.

## 7. File layout

```
docs/
  ARCHITECTURE-VISUAL.md                                  # primary deliverable (C)
  architecture/
    architecture-overview.svg                             # static companion (A)
    index.html                                            # interactive companion (B)
  superpowers/specs/
    2026-04-24-architecture-visualization-design.md       # this spec
```

## 8. Non-goals

- Not a replacement for `docs/ARCHITECTURE.md` (the prose architecture reference). Cross-linked, not superseded.
- Not a code-level UML class diagram — component granularity only. Internal class hierarchies within a module (e.g. every field of every dataclass) are out of scope.
- No auto-generation tooling. Diagrams are hand-authored Mermaid, validated against code. If the code drifts, the diagrams drift — intentional, keeps the doc curated rather than auto-generated noise.
- No sequence diagrams unless a specific flow warrants one; the D1/D2 flowcharts are sufficient.
- No code changes. No migrations. No config changes. Pure documentation.

## 9. Out-of-scope files (acknowledged)

These are not visualized; coverage table will call them out:

- `scripts/` — operator scripts (eval_alignment, fetch_voices, etc.). Not part of the runtime system.
- `try_*.py` at repo root — ad-hoc exploration scripts.
- `tests/` — test files excluded by definition.
- `eval/` — evaluation harness, separate system.
- `.venv/`, `__pycache__/`, `.claude/worktrees/` — infrastructure.

## 10. Sequencing (handoff to writing-plans skill)

1. Spec written + committed (this doc).
2. Implementation plan written by `writing-plans` skill based on this spec.
3. Plan execution drafts `ARCHITECTURE-VISUAL.md` with all Mermaid source.
4. Run validation tests (source-link + coverage tables).
5. Fix broken links / coverage gaps.
6. Render SVG companion with `mmdc`.
7. Author HTML companion.
8. User review.

## 11. Decisions made during brainstorming

- **Q1 — output format:** layered Mermaid doc primary (C), static SVG (A) and HTML (B) as companions. All three.
- **Q2 — depth:** layered — C4 context + container up top, component diagrams for the four major subsystems. (Option D.)
- **Q3 — validation gate:** source-link directives on every node AND coverage tables. (Option C.)
- **Q4 — audience:** all four (future-self, collaborator, stakeholder, LLM agents). Implication: terse, scannable.
- **Q5 — clickable-node scheme in HTML:** visible relative paths as click-to-copy text, no editor URI scheme. (Option C.)
- **Q6 — SVG rendering:** render now, commit the file. (Option A.)

## 12. Risks / open questions

- `mmdc` first-run downloads Chromium. If user's environment blocks the download, fall back to committing the Mermaid source and a manual `mmdc` instruction. Will verify during plan execution.
- Mermaid flowcharts with >20 nodes can get cramped. T3a at ~15 nodes is close to the limit — may need to split if rendering is unreadable. Decided at draft time.
- `docs/ARCHITECTURE.md` is currently ~45k tokens. This new doc is *not* a replacement; both coexist, cross-linked.
