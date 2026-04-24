# Architecture Visualization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce `docs/ARCHITECTURE-VISUAL.md` (layered Mermaid diagrams for tech view, domain view, ER, and coverage appendix) plus a static SVG companion and an interactive tabbed HTML viewer, all validated against real source files.

**Architecture:** Three committed artifacts: one Markdown doc with ten Mermaid diagrams + two coverage tables + `click` directives to source files; one combined SVG rendered via Dockerised mermaid-cli; one self-contained HTML file using the Mermaid CDN. No code changes outside `docs/`.

**Tech Stack:** Mermaid (flowchart + erDiagram), `docker run --rm minlag/mermaid-cli` for SVG rendering (Node not installed on host — Docker is), plain HTML + Mermaid CDN for interactive viewer, Bash/Grep/Glob for validation.

**Spec:** `docs/superpowers/specs/2026-04-24-architecture-visualization-design.md` (commit `73498bc`).

**Plan-time correction to spec §6:** Spec assumed `npx` available. Host has Docker but not Node. Use `docker run --rm -u $(id -u):$(id -g) -v $PWD:/data minlag/mermaid-cli -i <input> -o <output>` instead of `npx @mermaid-js/mermaid-cli`. Same output, same CLI flags, no host install.

---

## File Structure

### Created

| Path | Purpose |
|------|---------|
| `docs/ARCHITECTURE-VISUAL.md` | Primary deliverable — 10 Mermaid diagrams + 2 coverage tables |
| `docs/architecture/architecture-overview.svg` | Static single-file summary (combined Container + D1) |
| `docs/architecture/index.html` | Interactive tabbed viewer (Tech / Domain / Data Model / Coverage) |
| `docs/architecture/diagrams/` | Intermediate `.mmd` files for each diagram (sources kept separate so `mmdc` can render per-file; included in repo for reproducibility) |
| `docs/architecture/diagrams/T1-context.mmd` … `M1-er.mmd` | One `.mmd` per diagram (10 files) |

### Modified

| Path | Change |
|------|--------|
| `docs/ARCHITECTURE.md` | Add a single line in the intro linking to `ARCHITECTURE-VISUAL.md`. Nothing else. |

### No changes to

`src/`, `tests/`, `migrations/`, `pyproject.toml`, `docker-compose.yml`, `Dockerfile`, `scripts/`, `eval/`.

---

## Task Ordering Rationale

Tasks 1–11 each produce one diagram (or scaffolding) and commit. This lets you (or a reviewer) see incremental progress. Tasks 12–14 run the validation gates from spec §5. Tasks 15–16 produce the two companions. Task 17 cross-links from the existing `ARCHITECTURE.md` and wraps.

Each task is independently committable. If the implementation is paused mid-plan, the doc still renders in GitHub (Mermaid-native) for whatever's been written so far.

---

## Shared conventions (read once before starting Task 1)

**`click` directive format used throughout:**

```
click NodeId "../src/pipeline/stage2.py" "Stage2Pipeline orchestrator"
```

- First arg: URL **relative to `docs/ARCHITECTURE-VISUAL.md`** (so `src/foo/bar.py` becomes `../src/foo/bar.py`).
- Second arg: hover tooltip.
- We do not use `#L123` line anchors — they break when code moves. Symbol name in the node label is enough.

**Node naming:**
- Component nodes: `PascalCase` matching the class or function name (e.g. `BriefProcessor`, `Stage2Pipeline`).
- External services: ALL-CAPS short names (e.g. `GEMINI`, `ELEVENLABS`).
- Storage: `db/` prefix (e.g. `dbAssets`, `dbKeyframes`).
- Containers: `ctr/` prefix (e.g. `ctrUI`, `ctrDB`).

**Subgraph labels:** Use `subgraph` to visually group nodes inside larger diagrams. Give each subgraph a one-line comment above it explaining the grouping.

**Commit message style** (matches recent repo history — `git log --oneline -5` shows: `docs(...)`, `feat(ui): ...`, etc.):

```
docs(architecture): <what this task adds>
```

Every commit message ends with:

```
Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
```

---

## Task 1: Scaffold directory + doc skeleton

**Files:**
- Create: `docs/ARCHITECTURE-VISUAL.md`
- Create: `docs/architecture/` (empty dir, tracked via diagrams subfolder)
- Create: `docs/architecture/diagrams/` (empty — populated in later tasks)

- [ ] **Step 1: Create `docs/architecture/diagrams/` directory**

```bash
mkdir -p docs/architecture/diagrams
```

- [ ] **Step 2: Create `docs/ARCHITECTURE-VISUAL.md` with full skeleton**

Write (use the Write tool, absolute path `/Users/Dmytro/PycharmProjects/creative_pipeline/docs/ARCHITECTURE-VISUAL.md`):

```markdown
# Architecture Visualization

> **Companion to [ARCHITECTURE.md](ARCHITECTURE.md).** This doc is the diagram-first entry point. Cross-reference for prose descriptions and ADR links.
>
> **Interactive version:** `docs/architecture/index.html` — open with `python -m http.server 8000 -d docs/architecture` then visit `http://localhost:8000`.
>
> **Static single-file summary:** [architecture-overview.svg](architecture/architecture-overview.svg).

## Table of Contents

- [Conventions](#conventions)
- [Tech View](#tech-view)
  - [T1 — System Context](#t1--system-context)
  - [T2 — Containers](#t2--containers)
  - [T3a — Component: `src/pipeline/`](#t3a--component-srcpipeline)
  - [T3b — Component: render path](#t3b--component-render-path-srcffmpeg--srccaptions)
  - [T3c — Component: asset library](#t3c--component-asset-library-srcassets)
  - [T3d — Component: UI + CLI entry points](#t3d--component-ui--cli-entry-points)
- [Business / Domain View](#business--domain-view)
  - [D1 — Ad-generation value stream](#d1--ad-generation-value-stream)
  - [D2 — Asset-library value stream](#d2--asset-library-value-stream)
  - [D3 — FAST vs ALIGNED decision](#d3--fast-vs-aligned-decision)
- [Data Model](#data-model)
  - [M1 — ER diagram](#m1--er-diagram)
- [Coverage & Validation](#coverage--validation)
  - [Table A — Module coverage](#table-a--module-coverage)
  - [Table B — External-surface coverage](#table-b--external-surface-coverage)

## Conventions

- **Node links:** Every node representing a code symbol has a Mermaid `click` directive pointing at the source file. In GitHub rendering these are clickable; in IDEs they render as plain text.
- **Naming:** `PascalCase` for components matching class/function names; `ALL-CAPS` for external services; `db/` prefix for tables; `ctr/` prefix for containers.
- **Path convention:** All paths are relative to this document (`../src/...`).
- **Source of truth:** Spec at [`superpowers/specs/2026-04-24-architecture-visualization-design.md`](superpowers/specs/2026-04-24-architecture-visualization-design.md).

## Tech View

<!-- T1–T3d diagrams inserted in Tasks 2–7 -->

## Business / Domain View

<!-- D1–D3 diagrams inserted in Tasks 8–10 -->

## Data Model

<!-- M1 diagram inserted in Task 11 -->

## Coverage & Validation

<!-- Tables A and B inserted in Tasks 13–14 -->
```

- [ ] **Step 3: Verify the skeleton renders as valid Markdown**

```bash
head -40 docs/ARCHITECTURE-VISUAL.md
```

Expected: TOC section visible, no Mermaid syntax yet (placeholders only).

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE-VISUAL.md docs/architecture/
git commit -m "$(cat <<'EOF'
docs(architecture): scaffold ARCHITECTURE-VISUAL.md skeleton + diagrams dir

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: Diagram T1 — System Context

**Files:**
- Create: `docs/architecture/diagrams/T1-context.mmd`
- Modify: `docs/ARCHITECTURE-VISUAL.md` (replace the `<!-- T1–T3d ... -->` comment with T1 content)

- [ ] **Step 1: Write T1 Mermaid source to `docs/architecture/diagrams/T1-context.mmd`**

```
%% T1 — System Context
%% The Creative Pipeline system as a whole + its external dependencies.
flowchart TB
    User((User<br/>browser or CLI))

    subgraph System [Creative Pipeline]
        App[creative_pipeline<br/>Python app]
    end

    ELEVENLABS[[ElevenLabs TTS API]]
    GEMINI[[Google Gemini API]]
    OPENAI[[OpenAI API<br/>optional]]
    DRIVE[[Google Drive API]]
    HF[[HuggingFace Hub<br/>model downloads only]]
    PG[(PostgreSQL 17<br/>+ pgvector)]
    FS[/Local filesystem<br/>assets, output, intermediates, drive-creds, model_cache/]

    User -->|"brief, CLI commands,<br/>wizard clicks"| App
    App -->|"TTS synthesis,<br/>character $"| ELEVENLABS
    App -->|"brief processing,<br/>shot planning,<br/>vision judging,<br/>captioning"| GEMINI
    App -.->|"brief processing<br/>if LLM_PROVIDER=openai"| OPENAI
    App -->|"OAuth2 read-only"| DRIVE
    App -->|"SigLIP 2, InsightFace<br/>(first-run only)"| HF
    App <-->|"pgvector embeddings,<br/>generated video tracking"| PG
    App <-->|"read clips, write renders,<br/>cache keyframes"| FS

    click App "../src" "src/ — top-level package"
```

- [ ] **Step 2: Inject T1 into `docs/ARCHITECTURE-VISUAL.md`**

Replace the `<!-- T1–T3d diagrams inserted in Tasks 2–7 -->` comment with:

````markdown
### T1 — System Context

One box for the whole app, every outbound and inbound dependency named explicitly. Optional edges dashed.

```mermaid
%% T1 — System Context
flowchart TB
    User((User<br/>browser or CLI))

    subgraph System [Creative Pipeline]
        App[creative_pipeline<br/>Python app]
    end

    ELEVENLABS[[ElevenLabs TTS API]]
    GEMINI[[Google Gemini API]]
    OPENAI[[OpenAI API<br/>optional]]
    DRIVE[[Google Drive API]]
    HF[[HuggingFace Hub<br/>model downloads only]]
    PG[(PostgreSQL 17<br/>+ pgvector)]
    FS[/Local filesystem<br/>assets, output, intermediates, drive-creds, model_cache/]

    User -->|"brief, CLI commands,<br/>wizard clicks"| App
    App -->|"TTS synthesis,<br/>character $"| ELEVENLABS
    App -->|"brief processing,<br/>shot planning,<br/>vision judging,<br/>captioning"| GEMINI
    App -.->|"brief processing<br/>if LLM_PROVIDER=openai"| OPENAI
    App -->|"OAuth2 read-only"| DRIVE
    App -->|"SigLIP 2, InsightFace<br/>(first-run only)"| HF
    App <-->|"pgvector embeddings,<br/>generated video tracking"| PG
    App <-->|"read clips, write renders,<br/>cache keyframes"| FS

    click App "../src" "src/ — top-level package"
```
````

- [ ] **Step 3: Verify diagram syntax**

```bash
grep -c "flowchart TB" docs/ARCHITECTURE-VISUAL.md
```

Expected: `1` (exactly one flowchart so far).

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE-VISUAL.md docs/architecture/diagrams/T1-context.mmd
git commit -m "$(cat <<'EOF'
docs(architecture): T1 system context diagram

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: Diagram T2 — Containers

**Files:**
- Create: `docs/architecture/diagrams/T2-containers.mmd`
- Modify: `docs/ARCHITECTURE-VISUAL.md`

- [ ] **Step 1: Write T2 Mermaid source to `docs/architecture/diagrams/T2-containers.mmd`**

```
%% T2 — Containers (docker-compose topology)
flowchart LR
    User((User))

    subgraph Compose [docker-compose.yml]
        ctrUI["ctrUI<br/>Streamlit<br/>image: from Dockerfile<br/>port 8501"]
        ctrCLI["ctrCLI<br/>profile=cli<br/>same image"]
        ctrDB[(ctrDB<br/>pgvector/pgvector:pg17<br/>internal :5432)]
        volPG[[pg_data<br/>named volume]]
        volModel[[model_cache<br/>named volume]]
        bindAssets[/./assets/]
        bindOutput[/./output/]
        bindDrive[/./drive-creds/]
        bindStreamlit[/./.streamlit/]
    end

    ELEVENLABS[[ElevenLabs]]
    GEMINI[[Gemini]]
    OPENAI[[OpenAI]]
    DRIVE[[Drive]]
    HF[[HuggingFace]]

    User -->|":8501"| ctrUI
    ctrUI -->|"depends_on<br/>service_healthy"| ctrDB
    ctrCLI -->|"depends_on<br/>service_healthy"| ctrDB
    ctrDB --- volPG
    ctrUI --- volModel
    ctrCLI --- volModel
    ctrUI --- bindAssets
    ctrUI --- bindOutput
    ctrUI --- bindDrive
    ctrUI --- bindStreamlit
    ctrCLI --- bindAssets
    ctrCLI --- bindOutput
    ctrCLI --- bindDrive
    ctrUI -->|"API"| ELEVENLABS
    ctrUI -->|"API"| GEMINI
    ctrUI -.->|"API"| OPENAI
    ctrUI -->|"OAuth2"| DRIVE
    ctrUI -->|"first-run<br/>model DL"| HF

    entry["docker-entrypoint.sh<br/>AssetDatabase.migrate()<br/>on boot"]
    ctrUI -.-> entry
    ctrCLI -.-> entry

    click ctrUI "../docker-compose.yml" "ui service"
    click ctrCLI "../docker-compose.yml" "cli service profile"
    click ctrDB "../docker-compose.yml" "db service"
    click entry "../docker-entrypoint.sh" "migration entry"
```

- [ ] **Step 2: Append T2 section to `docs/ARCHITECTURE-VISUAL.md`** (after T1)

````markdown
### T2 — Containers

`docker-compose.yml` plus the `docker-entrypoint.sh` migration hook.

```mermaid
<paste the same Mermaid source from T2-containers.mmd here>
```
````

- [ ] **Step 3: Verify**

```bash
grep -c "^flowchart" docs/ARCHITECTURE-VISUAL.md
```

Expected: `2`.

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE-VISUAL.md docs/architecture/diagrams/T2-containers.mmd
git commit -m "$(cat <<'EOF'
docs(architecture): T2 container topology diagram

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: Diagram T3a — Component: `src/pipeline/`

**Files:**
- Create: `docs/architecture/diagrams/T3a-pipeline.mmd`
- Modify: `docs/ARCHITECTURE-VISUAL.md`

- [ ] **Step 1: Write T3a source**

```
%% T3a — Component: src/pipeline/
flowchart TB
    subgraph Entry [Entry]
        UI[UI / CLI]
    end

    subgraph Orch [Orchestration]
        Stage2[Stage2Pipeline]
        Stage1[Stage1Pipeline]
    end

    subgraph Brief [Brief + script]
        BP[BriefProcessor]
        NR[NarrationRewriter]
        SAR[ScriptAwareRewriter]
        SM[SegmentMapper]
    end

    subgraph Select [Asset selection]
        AS[AssetSelector]
        SP[ShotPlanner<br/>ALIGNED only]
        VJ[VisionJudge<br/>ALIGNED only]
        RRF[hybrid_retrieval<br/>reciprocal_rank_fusion]
        KC[keyframe_cache]
    end

    subgraph Infra [LLM infra]
        LP[LLMProvider<br/>protocol]
        GP[GeminiProvider]
        OP[OpenAIProvider]
        GR[gemini_retry]
        TU[transition_utils]
        IM[intermediates]
    end

    UI --> Stage2
    Stage2 --> BP
    Stage2 --> SAR
    Stage2 -.->|"pre-TTS"| NR
    Stage2 -->|"via src.voiceover"| SM
    Stage2 --> AS
    AS --> SP
    SP --> VJ
    AS --> RRF
    VJ --> KC
    Stage2 --> Stage1
    Stage1 --> IM
    BP --> LP
    NR --> LP
    SAR --> LP
    VJ --> LP
    LP -.-> GP
    LP -.-> OP
    GP --> GR
    VJ --> GR
    Stage2 --> TU

    click Stage2 "../src/pipeline/stage2.py" "Stage2Pipeline.render"
    click Stage1 "../src/pipeline/stage1.py" "Stage1Pipeline.render"
    click BP "../src/pipeline/brief_processor.py" "BriefProcessor.process"
    click NR "../src/pipeline/narration_rewriter.py" "NarrationRewriter.rewrite"
    click SAR "../src/pipeline/script_aware_rewrite.py" "ScriptAwareRewriter"
    click SM "../src/voiceover/segment_mapper.py" "map_words_to_segments"
    click AS "../src/pipeline/asset_selector.py" "AssetSelector.select"
    click SP "../src/pipeline/shot_planner.py" "ShotPlanner.plan_segment"
    click VJ "../src/pipeline/vision_judge.py" "VisionJudge.rank"
    click RRF "../src/pipeline/hybrid_retrieval.py" "reciprocal_rank_fusion"
    click KC "../src/pipeline/keyframe_cache.py" "extract_keyframe"
    click LP "../src/pipeline/llm_provider.py" "LLMProvider protocol"
    click GP "../src/pipeline/llm_provider.py" "GeminiProvider"
    click OP "../src/pipeline/llm_provider.py" "OpenAIProvider"
    click GR "../src/pipeline/gemini_retry.py" "call_with_retry"
    click TU "../src/pipeline/transition_utils.py" "build_transitions_list"
    click IM "../src/pipeline/intermediates.py" "save/load intermediate"
```

- [ ] **Step 2: Append T3a section to `docs/ARCHITECTURE-VISUAL.md`**

````markdown
### T3a — Component: `src/pipeline/`

Every module under `src/pipeline/`. `Stage2Pipeline` is the orchestrator; the ALIGNED tier adds `ShotPlanner` + `VisionJudge`. `LLMProvider` is the abstraction over Gemini/OpenAI.

```mermaid
<paste from T3a-pipeline.mmd>
```
````

- [ ] **Step 3: Verify all click targets exist**

```bash
for f in src/pipeline/stage2.py src/pipeline/stage1.py src/pipeline/brief_processor.py \
         src/pipeline/narration_rewriter.py src/pipeline/script_aware_rewrite.py \
         src/voiceover/segment_mapper.py src/pipeline/asset_selector.py \
         src/pipeline/shot_planner.py src/pipeline/vision_judge.py \
         src/pipeline/hybrid_retrieval.py src/pipeline/keyframe_cache.py \
         src/pipeline/llm_provider.py src/pipeline/gemini_retry.py \
         src/pipeline/transition_utils.py src/pipeline/intermediates.py; do
    test -f "$f" && echo "OK $f" || echo "MISS $f"
done
```

Expected: every line prefixed `OK`. Any `MISS` → path is wrong; fix before committing.

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE-VISUAL.md docs/architecture/diagrams/T3a-pipeline.mmd
git commit -m "$(cat <<'EOF'
docs(architecture): T3a src/pipeline component diagram

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: Diagram T3b — Component: render path (`src/ffmpeg/` + `src/captions/`)

**Files:**
- Create: `docs/architecture/diagrams/T3b-render.mmd`
- Modify: `docs/ARCHITECTURE-VISUAL.md`

- [ ] **Step 1: Write T3b source**

```
%% T3b — Component: render path
flowchart TB
    Stage1[Stage1Pipeline.render]

    subgraph Render [Render pipeline — ordered]
        VC1[VideoComposer.compose<br/>ADR-002 xfade two-pass]
        AM[AudioMixer.mix_transition_audio]
        BMM[BackgroundMusicMixer<br/>ADR-006]
        CG[CaptionGenerator.generate<br/>ADR-008 caption re-edit path]
        VC2[VideoComposer.mix_audio<br/>ADR-003 tpad]
        VC3[VideoComposer.burn_subtitles<br/>libass]
    end

    subgraph Transitions [Transition metadata]
        TT[transitions<br/>TransitionType, 60+ xfade types]
    end

    FFMPEG[[ffmpeg + ffprobe<br/>system binaries]]
    SFX[/transition SFX MP3s/]
    MUSIC[/assets/music/*.mp3/]
    ASS[/_tmp.ass file/]

    Stage1 --> VC1
    VC1 --> AM
    AM --> BMM
    BMM --> CG
    CG --> VC2
    VC2 --> VC3
    VC1 -.-> TT
    VC1 --> FFMPEG
    AM --> FFMPEG
    BMM --> FFMPEG
    VC2 --> FFMPEG
    VC3 --> FFMPEG
    AM --> SFX
    BMM --> MUSIC
    CG --> ASS

    click VC1 "../src/ffmpeg/composer.py" "VideoComposer.compose"
    click AM "../src/ffmpeg/audio_mixer.py" "AudioMixer.mix_transition_audio"
    click BMM "../src/ffmpeg/music_mixer.py" "BackgroundMusicMixer.mix_music_with_voiceover"
    click CG "../src/captions/ass_generator.py" "CaptionGenerator.generate"
    click VC2 "../src/ffmpeg/composer.py" "VideoComposer.mix_audio"
    click VC3 "../src/ffmpeg/composer.py" "VideoComposer.burn_subtitles"
    click TT "../src/ffmpeg/transitions.py" "TransitionType enum"
```

- [ ] **Step 2: Append T3b section to `docs/ARCHITECTURE-VISUAL.md`**

````markdown
### T3b — Component: render path (`src/ffmpeg/` + `src/captions/`)

The six-step ffmpeg chain invoked by `Stage1Pipeline.render()`. Pure subprocess work (ADR-001 decided against `ffmpeg-python`).

```mermaid
<paste from T3b-render.mmd>
```
````

- [ ] **Step 3: Verify click targets**

```bash
for f in src/ffmpeg/composer.py src/ffmpeg/audio_mixer.py src/ffmpeg/music_mixer.py \
         src/captions/ass_generator.py src/ffmpeg/transitions.py; do
    test -f "$f" && echo "OK $f" || echo "MISS $f"
done
```

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE-VISUAL.md docs/architecture/diagrams/T3b-render.mmd
git commit -m "$(cat <<'EOF'
docs(architecture): T3b render path component diagram

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: Diagram T3c — Component: asset library (`src/assets/`)

**Files:**
- Create: `docs/architecture/diagrams/T3c-assets.mmd`
- Modify: `docs/ARCHITECTURE-VISUAL.md`

- [ ] **Step 1: Write T3c source**

```
%% T3c — Component: asset library
flowchart LR
    subgraph Ingest [Ingest lane]
        AI[AssetIngestor]
        SD[_detect_scenes<br/>PySceneDetect]
        SR[_split_and_reencode<br/>ffmpeg]
        ES[EmbeddingService<br/>embed_asset_full]
        FD[FaceDetector<br/>InsightFace ArcFace]
        CAP[AssetCaptioner<br/>optional, Gemini]
        PATHS[paths.resolve]
    end

    subgraph DB [Asset DB]
        ADB[AssetDatabase]
        dbSources[(source_videos)]
        dbAssets[(assets)]
        dbKF[(asset_keyframes)]
        dbChars[(characters)]
        dbAC[(asset_characters)]
        dbCFS[(character_face_samples)]
        dbGen[(generated_videos)]
    end

    subgraph Retrieve [Retrieval lane]
        Q[text or image query]
        ES2[embed_text / embed_image]
        S1[search_by_content]
        S2[search_by_caption_text]
        S3[search_by_style]
        S4[search_two_stage]
        S5[search_by_content_with_character]
        OUT[ranked AssetRecords]
    end

    subgraph Ext [External]
        DRV[DriveConnector]
    end

    AI --> SD --> SR --> ES
    ES --> FD
    ES --> CAP
    AI --> PATHS
    AI --> ADB
    ADB --- dbSources
    ADB --- dbAssets
    ADB --- dbKF
    ADB --- dbChars
    ADB --- dbAC
    ADB --- dbCFS
    ADB --- dbGen
    DRV -.->|"download"| AI

    Q --> ES2 --> S1
    ES2 --> S2
    ES2 --> S3
    ES2 --> S4
    ES2 --> S5
    S1 --> OUT
    S2 --> OUT
    S3 --> OUT
    S4 --> OUT
    S5 --> OUT

    click AI "../src/assets/ingest.py" "AssetIngestor"
    click ES "../src/assets/embeddings.py" "EmbeddingService.embed_asset_full"
    click ES2 "../src/assets/embeddings.py" "embed_text / embed_image"
    click FD "../src/assets/face_detector.py" "FaceDetector + InsightFaceBackend"
    click CAP "../src/assets/captioner.py" "AssetCaptioner.caption_asset"
    click PATHS "../src/assets/paths.py" "resolve_asset_video_path"
    click ADB "../src/assets/database.py" "AssetDatabase"
    click DRV "../src/assets/drive.py" "DriveConnector"
```

- [ ] **Step 2: Append T3c section**

````markdown
### T3c — Component: asset library (`src/assets/`)

Two lanes on one canvas — ingest (top) and retrieval (bottom). All persistence flows through `AssetDatabase` against the seven-table schema (see [M1](#m1--er-diagram)).

```mermaid
<paste from T3c-assets.mmd>
```
````

- [ ] **Step 3: Verify click targets**

```bash
for f in src/assets/ingest.py src/assets/embeddings.py src/assets/face_detector.py \
         src/assets/captioner.py src/assets/paths.py src/assets/database.py \
         src/assets/drive.py; do
    test -f "$f" && echo "OK $f" || echo "MISS $f"
done
```

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE-VISUAL.md docs/architecture/diagrams/T3c-assets.mmd
git commit -m "$(cat <<'EOF'
docs(architecture): T3c asset library component diagram

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: Diagram T3d — Component: UI + CLI entry points

**Files:**
- Create: `docs/architecture/diagrams/T3d-entry.mmd`
- Modify: `docs/ARCHITECTURE-VISUAL.md`

- [ ] **Step 1: Write T3d source**

```
%% T3d — Component: UI + CLI entry points
flowchart TB
    subgraph UI [Streamlit app]
        app[src/ui/app.py<br/>entry + auth + routing]
        state[src/ui/state.py]
        runner[PipelineRunner]
        vGen[views/generate.py<br/>4-step wizard]
        vLib[views/library.py]
        vSearch[views/search.py]
        vStep3[views/step3_helpers.py]
    end

    subgraph CLI [argparse commands]
        cli[src/cli.py]
        cmdRender[render]
        cmdGenerate[generate]
        cmdAssets[assets stats/generations/ingest*/<br/>backfill-captions/tags add]
        cmdDrive[drive auth/ls/folders/ingest/<br/>ingest-folder/reingest]
        cmdBackfill[backfill-keyframes<br/>backfill-faces<br/>prune-orphaned]
        cmdTest[test-ffmpeg]
    end

    main[src/__main__.py<br/>python -m src]

    app --> state
    app --> runner
    app --> vGen
    app --> vLib
    app --> vSearch
    vGen --> vStep3
    runner -->|"drives pipeline"| PipelineModule[src.pipeline.Stage2Pipeline]

    main --> cli
    cli --> cmdRender
    cli --> cmdGenerate
    cli --> cmdAssets
    cli --> cmdDrive
    cli --> cmdBackfill
    cli --> cmdTest

    click app "../src/ui/app.py" "Streamlit entry"
    click state "../src/ui/state.py" "init_state / reset_to_step"
    click runner "../src/ui/pipeline_runner.py" "PipelineRunner"
    click vGen "../src/ui/views/generate.py" "wizard"
    click vLib "../src/ui/views/library.py" "library browser"
    click vSearch "../src/ui/views/search.py" "asset search"
    click vStep3 "../src/ui/views/step3_helpers.py" "step 3 helpers"
    click main "../src/__main__.py" "python -m src"
    click cli "../src/cli.py" "build_parser"
    click PipelineModule "../src/pipeline/stage2.py" "Stage2Pipeline"
```

- [ ] **Step 2: Append T3d section to `docs/ARCHITECTURE-VISUAL.md`**

````markdown
### T3d — Component: UI + CLI entry points

Two entry points into the pipeline: Streamlit wizard (`src/ui/`) and argparse CLI (`src/cli.py`). Both converge on `Stage2Pipeline`.

```mermaid
<paste from T3d-entry.mmd>
```
````

- [ ] **Step 3: Verify click targets**

```bash
for f in src/ui/app.py src/ui/state.py src/ui/pipeline_runner.py \
         src/ui/views/generate.py src/ui/views/library.py src/ui/views/search.py \
         src/ui/views/step3_helpers.py src/__main__.py src/cli.py \
         src/pipeline/stage2.py; do
    test -f "$f" && echo "OK $f" || echo "MISS $f"
done
```

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE-VISUAL.md docs/architecture/diagrams/T3d-entry.mmd
git commit -m "$(cat <<'EOF'
docs(architecture): T3d UI + CLI entry-point diagram

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: Diagram D1 — Ad-generation value stream

**Files:**
- Create: `docs/architecture/diagrams/D1-ad-flow.mmd`
- Modify: `docs/ARCHITECTURE-VISUAL.md` (replace the business-view placeholder)

- [ ] **Step 1: Write D1 source**

```
%% D1 — Ad-generation value stream
flowchart TB
    Brief["Creative Brief<br/>hook + body + CTA<br/>platform, duration, voice, character?"]
    BP[BriefProcessor<br/>LLM segmentation]
    PB[ProcessedBrief<br/>segments + visual queries]
    SAR{ScriptAwareRewrite<br/>optional, pre-TTS<br/>coverage gate}
    TTS[ElevenLabs TTS]
    VOResult["Voiceover +<br/>word timestamps"]
    SMap[SegmentMapper<br/>ADR-005: real durations]
    AS{AssetSelector}
    SP[ShotPlanner]
    VJ[VisionJudge<br/>Gemini vision rerank]
    SelRes[SelectionResult]
    NR{NarrationRewriter<br/>optional, soft-fail<br/>coverage fallback}
    Render[Stage1 Render]
    MP4[/Final MP4/]
    dbGen[(generated_videos row<br/>draft/approved/rejected)]

    Brief -->|"LLM call: $"| BP
    BP --> PB
    PB --> SAR
    SAR -->|"or skip"| TTS
    TTS -->|"TTS cost: $"| VOResult
    VOResult --> SMap
    SMap -->|"real per-segment durations"| AS
    AS -->|"FAST: embedding-only"| SelRes
    AS -->|"ALIGNED branch"| SP
    SP --> VJ
    VJ -->|"LLM vision cost: $"| SelRes
    SelRes --> NR
    NR -->|"rewrite if coverage <= threshold"| Render
    SelRes -->|"or skip NR"| Render
    Render -->|"render time: sec"| MP4
    MP4 --> dbGen

    click BP "../src/pipeline/brief_processor.py" "LLM segmentation"
    click SAR "../src/pipeline/script_aware_rewrite.py" "Phase A + Phase B"
    click TTS "../src/voiceover/elevenlabs_tts.py" "VoiceoverGenerator.generate"
    click SMap "../src/voiceover/segment_mapper.py" "map_words_to_segments"
    click AS "../src/pipeline/asset_selector.py" "AssetSelector.select"
    click SP "../src/pipeline/shot_planner.py" "ShotPlanner.plan_segment"
    click VJ "../src/pipeline/vision_judge.py" "VisionJudge.rank"
    click NR "../src/pipeline/narration_rewriter.py" "NarrationRewriter.rewrite"
    click Render "../src/pipeline/stage1.py" "Stage1Pipeline.render"
```

- [ ] **Step 2: Replace `<!-- D1–D3 diagrams inserted in Tasks 8–10 -->` comment with D1 section**

````markdown
### D1 — Ad-generation value stream

Domain flow from brief to MP4. Every edge annotated with either data moving or cost incurred. ALIGNED branch (dashed-to-tier-gated) adds cost and latency in exchange for better shot-level matching.

```mermaid
<paste from D1-ad-flow.mmd>
```
````

- [ ] **Step 3: Verify click targets**

```bash
for f in src/pipeline/brief_processor.py src/pipeline/script_aware_rewrite.py \
         src/voiceover/elevenlabs_tts.py src/voiceover/segment_mapper.py \
         src/pipeline/asset_selector.py src/pipeline/shot_planner.py \
         src/pipeline/vision_judge.py src/pipeline/narration_rewriter.py \
         src/pipeline/stage1.py; do
    test -f "$f" && echo "OK $f" || echo "MISS $f"
done
```

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE-VISUAL.md docs/architecture/diagrams/D1-ad-flow.mmd
git commit -m "$(cat <<'EOF'
docs(architecture): D1 ad-generation value stream

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: Diagram D2 — Asset-library value stream

**Files:**
- Create: `docs/architecture/diagrams/D2-library-flow.mmd`
- Modify: `docs/ARCHITECTURE-VISUAL.md`

- [ ] **Step 1: Write D2 source**

```
%% D2 — Asset-library value stream
flowchart TB
    Raw["Raw Video<br/>local path or Google Drive"]
    Dedup{SHA256 dedup<br/>source_videos.metadata.file_hash}
    Detect["PySceneDetect<br/>ContentDetector<br/>threshold 27.0, min 1.0s, max 5.0s"]
    Split["Split + re-encode<br/>ffmpeg → 1080x1920 30fps<br/>libx264 / aac"]
    KF["5 evenly-spaced keyframes"]
    Content["SigLIP 2 content<br/>1152d, medoid"]
    Style["HSV + stats style<br/>149d"]
    Tags["Auto-tags<br/>top-3 of 11 scene descriptions<br/>cosine > 0.15"]
    Caption["LLM caption<br/>Gemini 2.5 Flash<br/>optional"]
    CaptionEmb["SigLIP 2 text tower<br/>1152d caption emb"]
    Faces["InsightFace ArcFace<br/>512d per face"]
    CharMatch{"Match to character<br/>cosine >= 0.55?"}
    NewChar["New character record<br/>source_type='unknown'"]
    DB[("PostgreSQL<br/>7 tables")]

    Raw --> Dedup
    Dedup -->|"new"| Detect
    Dedup -.->|"duplicate, skip"| DB
    Detect --> Split --> KF
    KF --> Content
    KF --> Style
    KF --> Tags
    KF --> Caption
    Caption --> CaptionEmb
    KF --> Faces
    Faces --> CharMatch
    CharMatch -->|"yes"| DB
    CharMatch -->|"no, cluster"| NewChar --> DB
    Content --> DB
    Style --> DB
    Tags --> DB
    CaptionEmb --> DB

    click Detect "../src/assets/ingest.py" "_detect_scenes"
    click Split "../src/assets/ingest.py" "_split_and_reencode"
    click Content "../src/assets/embeddings.py" "SigLIP 2 image tower"
    click Style "../src/assets/embeddings.py" "HSV style embedding"
    click Caption "../src/assets/captioner.py" "AssetCaptioner.caption_asset"
    click Faces "../src/assets/face_detector.py" "InsightFaceBackend"
```

- [ ] **Step 2: Append D2 section to `docs/ARCHITECTURE-VISUAL.md`**

````markdown
### D2 — Asset-library value stream

Raw video → PostgreSQL. Fan-out to parallel embedding/detection branches, fan-in to DB writes. Dedup happens by SHA256 before any compute.

```mermaid
<paste from D2-library-flow.mmd>
```
````

- [ ] **Step 3: Verify**

```bash
for f in src/assets/ingest.py src/assets/embeddings.py src/assets/captioner.py \
         src/assets/face_detector.py; do
    test -f "$f" && echo "OK $f" || echo "MISS $f"
done
```

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE-VISUAL.md docs/architecture/diagrams/D2-library-flow.mmd
git commit -m "$(cat <<'EOF'
docs(architecture): D2 asset-library value stream

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 10: Diagram D3 — FAST vs ALIGNED decision

**Files:**
- Create: `docs/architecture/diagrams/D3-tier-decision.mmd`
- Modify: `docs/ARCHITECTURE-VISUAL.md`

- [ ] **Step 1: Write D3 source**

```
%% D3 — FAST vs ALIGNED tier decision
flowchart TB
    Tier{"PIPELINE_TIER env<br/>or UI toggle"}
    Fast[FAST<br/>single-pass embedding search]
    Aligned[ALIGNED<br/>shot-level vision rerank]
    ShotPlan["ShotPlanner.plan_segment<br/>target SHOT_PLANNER_TARGET_SECONDS<br/>default 1.5s"]
    TopK["Top VISION_JUDGE_TOP_K<br/>candidates per shot<br/>default 12"]
    Judge["VisionJudge rank<br/>Gemini vision on keyframe JPEGs"]
    OnErr{"VISION_JUDGE_ON_ERROR"}
    Fail[raise]
    Fallback[fall back to FAST scoring]
    Out[SelectionResult]

    Tier -->|"fast"| Fast
    Tier -->|"aligned"| Aligned
    Aligned --> ShotPlan --> TopK --> Judge
    Judge -->|"error"| OnErr
    OnErr -->|"fail"| Fail
    OnErr -->|"fallback default"| Fallback --> Out
    Judge -->|"ok"| Out
    Fast --> Out

    click Tier "../src/config.py" "PipelineTier enum + config"
    click ShotPlan "../src/pipeline/shot_planner.py" "ShotPlanner.plan_segment"
    click Judge "../src/pipeline/vision_judge.py" "VisionJudge.rank"
```

- [ ] **Step 2: Append D3 section**

````markdown
### D3 — FAST vs ALIGNED decision

Tier selection is a config flag; behavior diverges at `AssetSelector.select()`. ALIGNED adds `ShotPlanner` and `VisionJudge`, both gated on fallback behavior for robustness.

```mermaid
<paste from D3-tier-decision.mmd>
```
````

- [ ] **Step 3: Verify**

```bash
for f in src/config.py src/pipeline/shot_planner.py src/pipeline/vision_judge.py; do
    test -f "$f" && echo "OK $f" || echo "MISS $f"
done
```

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE-VISUAL.md docs/architecture/diagrams/D3-tier-decision.mmd
git commit -m "$(cat <<'EOF'
docs(architecture): D3 FAST vs ALIGNED tier decision

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 11: Diagram M1 — ER diagram

**Files:**
- Create: `docs/architecture/diagrams/M1-er.mmd`
- Modify: `docs/ARCHITECTURE-VISUAL.md` (replace the M1 placeholder)

- [ ] **Step 1: Write M1 source**

```
%% M1 — Data model (7 tables)
erDiagram
    source_videos ||--o{ assets : "source_video_id<br/>ON DELETE SET NULL"
    assets ||--o{ asset_keyframes : "asset_id<br/>ON DELETE CASCADE"
    assets }o--o{ characters : "via asset_characters<br/>(confidence, is_primary)"
    characters ||--o{ character_face_samples : "character_id<br/>ON DELETE CASCADE"
    assets ||--o{ character_face_samples : "source_asset_id<br/>ON DELETE SET NULL"

    source_videos {
        uuid id PK
        text file_path UK
        text filename
        float duration_seconds
        int resolution_w
        int resolution_h
        float fps
        int scene_count
        text drive_file_id UK "nullable"
        jsonb metadata "file_hash for dedup"
        timestamptz ingested_at
    }

    assets {
        uuid id PK
        text file_path UK
        uuid source_video_id FK
        int scene_index
        float start_sec
        float end_sec
        float duration_seconds
        vector content_embedding "vector(1152) — SigLIP 2 image"
        vector style_embedding "vector(149) — HSV+stats"
        vector caption_embedding "vector(1152) — SigLIP 2 text, nullable"
        text caption_text
        text scene_type
        text_array tags
        text source
        jsonb metadata
    }

    asset_keyframes {
        uuid id PK
        uuid asset_id FK
        int frame_index
        float timestamp_sec
        vector content_embedding "vector(1152)"
        vector style_embedding "vector(149)"
    }

    characters {
        uuid id PK
        text name
        vector face_embedding "vector(512) — InsightFace ArcFace"
        text thumbnail_path
        text source_type "real|ai_avatar|unknown"
        jsonb metadata
    }

    asset_characters {
        uuid asset_id PK_FK
        uuid character_id PK_FK
        float confidence
        bool is_primary
    }

    character_face_samples {
        uuid id PK
        uuid character_id FK
        vector face_embedding "vector(512)"
        uuid source_asset_id FK
        float frame_timestamp
    }

    generated_videos {
        uuid id PK
        text status "draft|approved|rejected"
        text output_path
        text external_id UK
        text platform
        float actual_duration
        float style_coherence
        float total_cost
        uuid_array hook_asset_ids "denormalized"
        jsonb settings
        jsonb segments
        jsonb costs
    }
```

- [ ] **Step 2: Replace `<!-- M1 diagram inserted in Task 11 -->` comment with M1 section**

````markdown
### M1 — ER diagram

Seven tables. IVFFlat indexes are lazy-created once row thresholds are met: 200 rows for asset content/style/caption embeddings, 1000 rows for keyframes, 50 rows for character face embeddings. Indexes not shown in the ER but noted in spec §4.3.

```mermaid
<paste from M1-er.mmd>
```

**Migration history:** Initial schema is created idempotently by `AssetDatabase.migrate()` on container boot (see `docker-entrypoint.sh`). Evolutionary changes live under [`migrations/`](../migrations/).
````

- [ ] **Step 3: Verify migrations dir exists**

```bash
ls migrations/ && ls -1 src/assets/database.py
```

Expected: at least one `*.sql` file listed and `src/assets/database.py` exists.

- [ ] **Step 4: Commit**

```bash
git add docs/ARCHITECTURE-VISUAL.md docs/architecture/diagrams/M1-er.mmd
git commit -m "$(cat <<'EOF'
docs(architecture): M1 ER diagram for 7-table schema

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 12: Source-link validation (spec §5.1)

Goal: prove every `click NodeId "<relative-path>"` directive in the doc points at a file that exists in the repo.

**Files:**
- No files modified. This task runs validation commands and fixes any failures in place.

- [ ] **Step 1: Extract every `click` target path from the doc**

```bash
grep -oE 'click [A-Za-z0-9_]+ "[^"]+"' docs/ARCHITECTURE-VISUAL.md \
    | sed -E 's/click [A-Za-z0-9_]+ "\.\.\///; s/"$//' \
    | sort -u > /tmp/visual_click_targets.txt
wc -l /tmp/visual_click_targets.txt
```

Expected: non-zero count (roughly 40–60 unique click targets across the 10 diagrams).

- [ ] **Step 2: Verify each target resolves to a real file in the repo**

```bash
while IFS= read -r target; do
    # strip query/fragment if any, resolve path relative to repo root
    clean="${target%%#*}"
    if [ -e "$clean" ]; then
        echo "OK $clean"
    else
        echo "MISS $clean"
    fi
done < /tmp/visual_click_targets.txt | tee /tmp/visual_click_results.txt | grep -c "^MISS "
```

Expected: `0` (zero misses). If any `MISS` lines appear, re-read `/tmp/visual_click_results.txt` and fix the corresponding `click` directive in `docs/ARCHITECTURE-VISUAL.md`.

- [ ] **Step 3: Spot-check a few named symbols really exist in their target files**

Pick 5 random click directives and verify the symbol in their tooltip string appears in the target file:

```bash
grep -n "class Stage2Pipeline" src/pipeline/stage2.py
grep -n "class BriefProcessor" src/pipeline/brief_processor.py
grep -n "class VideoComposer" src/ffmpeg/composer.py
grep -n "class AssetIngestor" src/assets/ingest.py
grep -n "def reciprocal_rank_fusion" src/pipeline/hybrid_retrieval.py
```

Expected: each prints at least one line. Any empty output → fix the tooltip text.

- [ ] **Step 4: Commit any fixes (only if Step 2 or 3 caught anything)**

```bash
# If fixes were needed
git add docs/ARCHITECTURE-VISUAL.md
git commit -m "$(cat <<'EOF'
docs(architecture): fix source-link targets in visualization

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

If no fixes needed, skip this commit.

---

## Task 13: Coverage Table A — module coverage (spec §5.2)

Goal: every `.py` file under `src/` maps to exactly one diagram node, with reasons for any deliberate omissions.

**Files:**
- Modify: `docs/ARCHITECTURE-VISUAL.md` (replace the `<!-- Tables A and B ... -->` comment with Table A)

- [ ] **Step 1: Enumerate every `.py` file under `src/`**

```bash
find src -name "*.py" -not -path "*/__pycache__/*" | sort > /tmp/src_files.txt
wc -l /tmp/src_files.txt
```

Expected: a deterministic file list (~40–60 files).

- [ ] **Step 2: Build the mapping table**

Open `/tmp/src_files.txt`. For each file, assign a diagram-node label. Start with these rules:

| Path pattern | Owner diagram | Node |
|---|---|---|
| `src/pipeline/stage2.py` | T3a, D1 | Stage2Pipeline |
| `src/pipeline/stage1.py` | T3a, T3b, D1 | Stage1Pipeline |
| `src/pipeline/brief_processor.py` | T3a, D1 | BriefProcessor |
| `src/pipeline/asset_selector.py` | T3a, D1 | AssetSelector |
| `src/pipeline/shot_planner.py` | T3a, D1, D3 | ShotPlanner |
| `src/pipeline/vision_judge.py` | T3a, D1, D3 | VisionJudge |
| `src/pipeline/narration_rewriter.py` | T3a, D1 | NarrationRewriter |
| `src/pipeline/script_aware_rewrite.py` | T3a, D1 | ScriptAwareRewriter |
| `src/pipeline/hybrid_retrieval.py` | T3a | RRF |
| `src/pipeline/keyframe_cache.py` | T3a | keyframe_cache |
| `src/pipeline/intermediates.py` | T3a | intermediates |
| `src/pipeline/transition_utils.py` | T3a | transition_utils |
| `src/pipeline/llm_provider.py` | T3a | LLMProvider |
| `src/pipeline/gemini_retry.py` | T3a | gemini_retry |
| `src/pipeline/__init__.py` | — | package init (glue) |
| `src/ffmpeg/composer.py` | T3b | VideoComposer |
| `src/ffmpeg/audio_mixer.py` | T3b | AudioMixer |
| `src/ffmpeg/music_mixer.py` | T3b | BackgroundMusicMixer |
| `src/ffmpeg/transitions.py` | T3b | TransitionType |
| `src/ffmpeg/__init__.py` | — | empty package init |
| `src/captions/ass_generator.py` | T3b | CaptionGenerator |
| `src/captions/__init__.py` | — | package init |
| `src/assets/ingest.py` | T3c, D2 | AssetIngestor |
| `src/assets/embeddings.py` | T3c, D2 | EmbeddingService |
| `src/assets/face_detector.py` | T3c, D2 | FaceDetector |
| `src/assets/captioner.py` | T3c, D2 | AssetCaptioner |
| `src/assets/database.py` | T3c, M1 | AssetDatabase |
| `src/assets/drive.py` | T3c | DriveConnector |
| `src/assets/paths.py` | T3c | paths utilities |
| `src/assets/__init__.py` | — | package init |
| `src/voiceover/elevenlabs_tts.py` | D1, T3a | VoiceoverGenerator |
| `src/voiceover/segment_mapper.py` | D1, T3a | SegmentMapper |
| `src/voiceover/__init__.py` | — | package init |
| `src/ui/app.py` | T3d | Streamlit entry |
| `src/ui/state.py` | T3d | init_state |
| `src/ui/pipeline_runner.py` | T3d | PipelineRunner |
| `src/ui/views/generate.py` | T3d | generate wizard |
| `src/ui/views/library.py` | T3d | library page |
| `src/ui/views/search.py` | T3d | search page |
| `src/ui/views/step3_helpers.py` | T3d | step 3 helpers |
| `src/ui/__init__.py` | — | package init |
| `src/ui/views/__init__.py` | — | package init |
| `src/cli.py` | T3d | build_parser |
| `src/__main__.py` | T3d | python -m src |
| `src/__init__.py` | — | package init |
| `src/config.py` | T2, D3 | Settings (env surface) |

Reconcile against `/tmp/src_files.txt`. If a file exists in the repo but not in this table, add a row. If a row references a file not in `/tmp/src_files.txt`, remove it.

- [ ] **Step 3: Append Table A to `docs/ARCHITECTURE-VISUAL.md`**

Replace the `<!-- Tables A and B ... -->` comment with:

```markdown
### Table A — Module coverage

Every `.py` file under `src/` → owning diagram node. `__init__.py` files listed with `— (package init)` marker; they hold no behavior.

| File | Diagram(s) | Node | Notes |
|------|------------|------|-------|
<paste the mapping table from Step 2 here>

**Out of scope (not visualized):** `scripts/*.py`, `try_*.py` at repo root, `tests/`, `eval/`, `.venv/`, `.claude/worktrees/`. See spec §9.
```

- [ ] **Step 4: Verify no orphans**

```bash
# Cross-check every file in /tmp/src_files.txt is mentioned in Table A
while IFS= read -r f; do
    grep -q "^| \`$f\`" docs/ARCHITECTURE-VISUAL.md || echo "ORPHAN $f"
done < /tmp/src_files.txt
```

Expected: no output (every `.py` file appears in the table). Any `ORPHAN` line → add the file to the table.

- [ ] **Step 5: Commit**

```bash
git add docs/ARCHITECTURE-VISUAL.md
git commit -m "$(cat <<'EOF'
docs(architecture): coverage Table A — every src module mapped to a diagram

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 14: Coverage Table B — external surface

**Files:**
- Modify: `docs/ARCHITECTURE-VISUAL.md`

- [ ] **Step 1: Extract config surface**

```bash
grep -E "^\s*[a-z_]+:\s*(str|int|float|bool|Literal|Path|PipelineTier)" src/config.py
```

Expected: ~30 lines of settings from `src/config.py`.

- [ ] **Step 2: Extract external service dependencies from `pyproject.toml`**

```bash
grep -E '^(elevenlabs|openai|google-genai|google-api-python-client|google-auth-oauthlib|pgvector|insightface|transformers) =' pyproject.toml
```

Expected: lines for every external-service library.

- [ ] **Step 3: Enumerate migrations**

```bash
ls migrations/
```

Expected: `002_keyframe_embeddings.sql` (plus anything newer).

- [ ] **Step 4: Append Table B to `docs/ARCHITECTURE-VISUAL.md`**

Add after Table A:

```markdown
### Table B — External-surface coverage

#### B.1 Config settings → consumer

| Setting | Consumer node(s) |
|---------|------------------|
| `elevenlabs_api_key` | ELEVENLABS (T1), VoiceoverGenerator (D1) |
| `elevenlabs_voice_id` | VoiceoverGenerator |
| `elevenlabs_model` | VoiceoverGenerator |
| `openai_api_key` | OPENAI (T1), OpenAIProvider |
| `gemini_api_key` | GEMINI (T1), GeminiProvider |
| `llm_provider` | create_llm_provider |
| `llm_model` | create_llm_provider |
| `database_url` | AssetDatabase, ctrDB edge |
| `assets_dir` | AssetIngestor, T1 FS |
| `google_drive_credentials_path` | DriveConnector |
| `google_drive_token_path` | DriveConnector |
| `google_drive_folder_id` | DriveConnector (CLI default) |
| `google_drive_temp_dir` | DriveConnector |
| `google_drive_max_file_size_gb` | DriveConnector |
| `retrieval_top_k` | RRF / AssetSelector |
| `pipeline_tier` | D3 Tier gate |
| `shot_planner_target_seconds` | ShotPlanner |
| `vision_judge_top_k` | VisionJudge / D3 |
| `vision_judge_model` | VisionJudge |
| `vision_judge_on_error` | D3 OnErr gate |
| `judge_review_threshold` | VisionJudge |
| `rewrite_soft_threshold` | NarrationRewriter |
| `enable_script_aware_rewrite` | ScriptAwareRewriter (Phase A toggle) |
| `script_aware_content_threshold` | ScriptAwareRewriter |
| `script_aware_max_rewrites` | ScriptAwareRewriter |
| `script_aware_judge_model` | ScriptAwareRewriter (Phase B) |
| `script_aware_judge_band` | ScriptAwareRewriter (Phase B) |
| `script_aware_max_judge_calls` | ScriptAwareRewriter (Phase B) |
| `enable_script_aware_judge` | ScriptAwareRewriter (Phase B toggle) |
| `enable_caption_retrieval` | RRF / hybrid retrieval |
| `caption_retrieval_k` | RRF |
| `asset_captioner_model` | AssetCaptioner |
| `face_detection_enabled` | FaceDetector |

Cross-check against actual settings list with:

```
grep -E "^\s*[a-z_]+:" src/config.py
```

If any new setting has landed after this doc was written, append a row.

#### B.2 External libraries → consumer

| Library (from pyproject.toml) | Service | Consumer node |
|-------------------------------|---------|---------------|
| `elevenlabs` | ElevenLabs TTS | VoiceoverGenerator |
| `openai` | OpenAI Chat | OpenAIProvider |
| `google-genai` | Gemini | GeminiProvider, VisionJudge, AssetCaptioner |
| `google-api-python-client` + `google-auth-oauthlib` | Drive | DriveConnector |
| `pgvector` + `psycopg2-binary` | Postgres | AssetDatabase |
| `scenedetect` | Scene detection | AssetIngestor._detect_scenes |
| `transformers` + `torch` | SigLIP 2 | EmbeddingService |
| `insightface` + `onnxruntime` | ArcFace | FaceDetector |
| `Pillow` | frame I/O | EmbeddingService |
| `scikit-learn` | dominant color k-means / face clustering | EmbeddingService, FaceDetector |
| `streamlit` | UI framework | src/ui/app.py |

#### B.3 Migrations → ER nodes

| File | Tables affected |
|------|-----------------|
| `migrations/002_keyframe_embeddings.sql` | `asset_keyframes` |
| *(initial schema)* | `source_videos`, `assets`, `characters`, `asset_characters`, `character_face_samples`, `generated_videos` — created via `AssetDatabase.migrate()` at runtime |
```

- [ ] **Step 5: Commit**

```bash
git add docs/ARCHITECTURE-VISUAL.md
git commit -m "$(cat <<'EOF'
docs(architecture): coverage Table B — external surface mapped to nodes

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 15: Render SVG companion with Dockerised mermaid-cli

Goal: produce `docs/architecture/architecture-overview.svg` — a single combined SVG of T2 (Containers) + D1 (Ad-generation flow), the two most information-dense summaries of the system. Shareable without GitHub context.

**Files:**
- Create: `docs/architecture/diagrams/overview.mmd` (combined source for SVG rendering)
- Create: `docs/architecture/architecture-overview.svg` (rendered output)

- [ ] **Step 1: Build the combined source**

Create `docs/architecture/diagrams/overview.mmd` by concatenating T2 and D1 contents into a single flowchart. Mermaid doesn't natively combine two separate flowcharts into one SVG from one file, so use a single flowchart with both subgraphs:

```
%% architecture-overview.svg source
%% Combined Container topology (T2) + Ad-generation flow (D1)
flowchart TB

    subgraph Infra [Runtime — docker-compose]
        ctrUI["Streamlit :8501"]
        ctrCLI["CLI container<br/>profile=cli"]
        ctrDB[(pgvector/pg17)]
        ELEV[[ElevenLabs]]
        GEM[[Gemini]]
        OAI[[OpenAI]]
        DRV[[Drive]]
        HF[[HuggingFace]]
        ctrUI --> ctrDB
        ctrCLI --> ctrDB
        ctrUI --> ELEV
        ctrUI --> GEM
        ctrUI -.-> OAI
        ctrUI --> DRV
        ctrUI --> HF
    end

    subgraph Flow [Ad-generation flow]
        Brief["Creative Brief"]
        BP[BriefProcessor]
        TTS[ElevenLabs TTS]
        Select[AssetSelector]
        SP[ShotPlanner + VisionJudge<br/>ALIGNED only]
        Render[Stage1 Render]
        MP4[/Final MP4/]
        Brief --> BP --> TTS --> Select --> Render --> MP4
        Select -.-> SP -.-> Render
    end

    ctrUI --- Flow
    Select --- ctrDB
```

- [ ] **Step 2: Pull the mermaid-cli Docker image (one-time, ~200 MB)**

```bash
docker pull minlag/mermaid-cli:latest
```

Expected: either "Status: Image is up to date" or a fresh pull completing successfully.

- [ ] **Step 3: Render the SVG**

```bash
docker run --rm -u $(id -u):$(id -g) \
    -v "$(pwd)/docs/architecture:/data" \
    minlag/mermaid-cli \
    -i /data/diagrams/overview.mmd \
    -o /data/architecture-overview.svg
```

Expected: `architecture-overview.svg` created under `docs/architecture/`. If Docker errors out (e.g. no network, image blocked), fall back to:

1. Remove `-o .../architecture-overview.svg` from the task, commit only the `.mmd` source, and document the render command inside `docs/ARCHITECTURE-VISUAL.md` under the "Companion assets" note. Flag to user.

- [ ] **Step 4: Verify the SVG is valid**

```bash
head -1 docs/architecture/architecture-overview.svg
file docs/architecture/architecture-overview.svg
ls -lh docs/architecture/architecture-overview.svg
```

Expected: starts with `<?xml` or `<svg`, `file` reports "SVG Scalable Vector Graphics image", size in the 50–300 KB range.

- [ ] **Step 5: Commit**

```bash
git add docs/architecture/diagrams/overview.mmd docs/architecture/architecture-overview.svg
git commit -m "$(cat <<'EOF'
docs(architecture): rendered static SVG companion (Container + D1 flow)

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 16: Build interactive HTML companion

Goal: `docs/architecture/index.html` — a single self-contained HTML file with tabs for Tech / Domain / Data Model / Coverage. Mermaid from CDN, no build step, no dependencies beyond a browser.

**Files:**
- Create: `docs/architecture/index.html`

- [ ] **Step 1: Write the HTML file**

Write to `/Users/Dmytro/PycharmProjects/creative_pipeline/docs/architecture/index.html`:

```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Creative Pipeline · Architecture</title>
<style>
    body {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, sans-serif;
        margin: 0;
        padding: 1.5rem 2rem;
        max-width: 1400px;
        color: #222;
        background: #fafafa;
    }
    h1 { margin: 0 0 0.25rem 0; font-size: 1.4rem; }
    .subtitle { color: #888; margin-bottom: 1.25rem; font-size: 0.9rem; }
    .tabs { border-bottom: 1px solid #ddd; margin-bottom: 1rem; }
    .tabs button {
        background: none;
        border: none;
        padding: 0.6rem 1rem;
        font-size: 0.95rem;
        color: #555;
        cursor: pointer;
        border-bottom: 2px solid transparent;
        margin: 0;
    }
    .tabs button.active {
        color: #111;
        border-bottom-color: #3a7bd5;
        font-weight: 600;
    }
    .tab-body { display: none; }
    .tab-body.active { display: block; }
    .diagram-block {
        background: white;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    }
    .diagram-block h3 { margin: 0 0 0.5rem 0; font-size: 1.05rem; }
    .diagram-block p.note { color: #666; font-size: 0.85rem; margin: 0 0 0.75rem 0; }
    pre.src-paths {
        font-family: "SF Mono", Menlo, monospace;
        font-size: 0.75rem;
        color: #666;
        background: #f3f3f3;
        padding: 0.5rem 0.75rem;
        border-radius: 4px;
        margin-top: 0.5rem;
        white-space: pre-wrap;
        word-break: break-all;
    }
    .mermaid { background: white; }
    footer { color: #999; font-size: 0.8rem; margin-top: 2rem; }
    a { color: #3a7bd5; }
</style>
</head>
<body>

<h1>Creative Pipeline · Architecture</h1>
<p class="subtitle">Interactive viewer · Mermaid-rendered · see <a href="../ARCHITECTURE-VISUAL.md">ARCHITECTURE-VISUAL.md</a> for source-of-truth.</p>

<div class="tabs">
    <button class="active" data-tab="tech">Tech</button>
    <button data-tab="domain">Domain</button>
    <button data-tab="data">Data Model</button>
    <button data-tab="coverage">Coverage</button>
</div>

<div id="tab-tech" class="tab-body active">
    <div class="diagram-block">
        <h3>T1 — System Context</h3>
        <p class="note">The whole app + every external dependency.</p>
        <div class="mermaid"><!-- PASTE T1 MERMAID SOURCE HERE --></div>
        <pre class="src-paths">src/  (top-level package)</pre>
    </div>

    <div class="diagram-block">
        <h3>T2 — Containers</h3>
        <p class="note">docker-compose topology + migration entry.</p>
        <div class="mermaid"><!-- PASTE T2 MERMAID SOURCE HERE --></div>
        <pre class="src-paths">docker-compose.yml
docker-entrypoint.sh</pre>
    </div>

    <div class="diagram-block">
        <h3>T3a — Component: src/pipeline/</h3>
        <div class="mermaid"><!-- PASTE T3a MERMAID SOURCE HERE --></div>
        <pre class="src-paths">src/pipeline/stage2.py, stage1.py, brief_processor.py, asset_selector.py,
shot_planner.py, vision_judge.py, narration_rewriter.py, script_aware_rewrite.py,
hybrid_retrieval.py, keyframe_cache.py, intermediates.py, transition_utils.py,
llm_provider.py, gemini_retry.py
src/voiceover/segment_mapper.py</pre>
    </div>

    <div class="diagram-block">
        <h3>T3b — Component: render path</h3>
        <div class="mermaid"><!-- PASTE T3b MERMAID SOURCE HERE --></div>
        <pre class="src-paths">src/ffmpeg/composer.py, audio_mixer.py, music_mixer.py, transitions.py
src/captions/ass_generator.py</pre>
    </div>

    <div class="diagram-block">
        <h3>T3c — Component: asset library</h3>
        <div class="mermaid"><!-- PASTE T3c MERMAID SOURCE HERE --></div>
        <pre class="src-paths">src/assets/ingest.py, embeddings.py, face_detector.py, captioner.py,
database.py, drive.py, paths.py</pre>
    </div>

    <div class="diagram-block">
        <h3>T3d — Component: UI + CLI</h3>
        <div class="mermaid"><!-- PASTE T3d MERMAID SOURCE HERE --></div>
        <pre class="src-paths">src/ui/app.py, state.py, pipeline_runner.py
src/ui/views/generate.py, library.py, search.py, step3_helpers.py
src/cli.py, src/__main__.py</pre>
    </div>
</div>

<div id="tab-domain" class="tab-body">
    <div class="diagram-block">
        <h3>D1 — Ad-generation value stream</h3>
        <div class="mermaid"><!-- PASTE D1 MERMAID SOURCE HERE --></div>
    </div>
    <div class="diagram-block">
        <h3>D2 — Asset-library value stream</h3>
        <div class="mermaid"><!-- PASTE D2 MERMAID SOURCE HERE --></div>
    </div>
    <div class="diagram-block">
        <h3>D3 — FAST vs ALIGNED</h3>
        <div class="mermaid"><!-- PASTE D3 MERMAID SOURCE HERE --></div>
    </div>
</div>

<div id="tab-data" class="tab-body">
    <div class="diagram-block">
        <h3>M1 — ER diagram</h3>
        <p class="note">Seven tables. pgvector columns annotated with dimensions.</p>
        <div class="mermaid"><!-- PASTE M1 MERMAID SOURCE HERE --></div>
    </div>
</div>

<div id="tab-coverage" class="tab-body">
    <div class="diagram-block">
        <h3>Coverage Tables</h3>
        <p class="note">See the primary doc for full tables:</p>
        <p><a href="../ARCHITECTURE-VISUAL.md#table-a--module-coverage">Table A — Module coverage</a></p>
        <p><a href="../ARCHITECTURE-VISUAL.md#table-b--external-surface-coverage">Table B — External-surface coverage</a></p>
    </div>
</div>

<footer>
    Generated 2026-04-24 · Spec: <a href="../superpowers/specs/2026-04-24-architecture-visualization-design.md">2026-04-24-architecture-visualization-design.md</a>
</footer>

<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<script>
    mermaid.initialize({ startOnLoad: true, theme: 'default', securityLevel: 'loose' });

    document.querySelectorAll('.tabs button').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.tabs button').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-body').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
        });
    });
</script>

</body>
</html>
```

- [ ] **Step 2: Replace every `<!-- PASTE ... MERMAID SOURCE HERE -->` with the actual Mermaid source**

For each of T1, T2, T3a, T3b, T3c, T3d, D1, D2, D3, M1: open `docs/architecture/diagrams/<ID>-*.mmd`, copy its contents (without the leading `%%` comment lines), and paste between the `<div class="mermaid">…</div>` tags in the corresponding block.

Use the `Read` tool on each `.mmd` file and the `Edit` tool to replace the placeholder comment with the real source.

- [ ] **Step 3: Test render**

```bash
python -m http.server 8000 -d docs/architecture &
SERVER_PID=$!
sleep 1
curl -s http://localhost:8000/index.html | head -20
kill $SERVER_PID
```

Expected: HTML content visible, no 404. Open `http://localhost:8000/index.html` manually in a browser to verify the four tabs render Mermaid correctly. If Mermaid fails to load, check browser console — usually a CSP or CDN issue. Fallback: pin Mermaid to a specific version tag (already done: `mermaid@10`).

- [ ] **Step 4: Commit**

```bash
git add docs/architecture/index.html
git commit -m "$(cat <<'EOF'
docs(architecture): interactive HTML companion with 4 tabs

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 17: Cross-link from ARCHITECTURE.md + final wrap

Goal: a single line added to the intro of `docs/ARCHITECTURE.md` pointing to the new visualization. One-line scope guard — no other edits to the existing doc.

**Files:**
- Modify: `docs/ARCHITECTURE.md` (intro only, one line)

- [ ] **Step 1: Find the current intro of ARCHITECTURE.md**

```bash
head -10 docs/ARCHITECTURE.md
```

Expected: `# Architecture` followed by an overview paragraph.

- [ ] **Step 2: Add a cross-link under the Overview heading**

Use the `Edit` tool. Find the line `## Overview` and insert, *after* the next non-empty paragraph, this line:

```markdown
> **See also:** [ARCHITECTURE-VISUAL.md](ARCHITECTURE-VISUAL.md) — diagram-first companion with tech view, domain view, ER, and coverage appendix.
```

- [ ] **Step 3: Verify**

```bash
grep -n "ARCHITECTURE-VISUAL.md" docs/ARCHITECTURE.md
```

Expected: one line showing the new link inside the Overview section.

- [ ] **Step 4: Final end-to-end verification**

Run all of these in sequence. Each must succeed.

```bash
# 1. No broken click targets
grep -oE 'click [A-Za-z0-9_]+ "[^"]+"' docs/ARCHITECTURE-VISUAL.md \
    | sed -E 's/click [A-Za-z0-9_]+ "\.\.\///; s/"$//' \
    | sort -u \
    | while IFS= read -r t; do
        test -e "${t%%#*}" || echo "BROKEN $t"
      done
# Expected: no "BROKEN" lines

# 2. Every src/*.py appears in Table A
find src -name "*.py" -not -path "*/__pycache__/*" | sort \
    | while IFS= read -r f; do
        grep -q "^| \`$f\`" docs/ARCHITECTURE-VISUAL.md || echo "ORPHAN $f"
      done
# Expected: no "ORPHAN" lines

# 3. SVG exists and is valid
file docs/architecture/architecture-overview.svg | grep -q "SVG" \
    && echo "SVG OK" || echo "SVG MISSING/INVALID"
# Expected: "SVG OK"

# 4. HTML loads without 404
test -f docs/architecture/index.html && echo "HTML OK" || echo "HTML MISSING"
# Expected: "HTML OK"

# 5. All 10 Mermaid source files exist
for d in T1 T2 T3a T3b T3c T3d D1 D2 D3 M1; do
    ls docs/architecture/diagrams/${d}-*.mmd >/dev/null 2>&1 \
        && echo "OK $d" || echo "MISS $d"
done
# Expected: all 10 lines prefixed "OK"
```

If any check fails, fix the underlying issue and re-run before committing.

- [ ] **Step 5: Final commit**

```bash
git add docs/ARCHITECTURE.md
git commit -m "$(cat <<'EOF'
docs(architecture): cross-link ARCHITECTURE.md → ARCHITECTURE-VISUAL.md

Completes the architecture visualization initiative. Spec:
docs/superpowers/specs/2026-04-24-architecture-visualization-design.md

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

- [ ] **Step 6: Summary**

Report to user:
- 10 Mermaid diagrams authored, each with `click` source-links
- 2 coverage tables (module + external surface) with zero orphans
- 1 combined static SVG in `docs/architecture/architecture-overview.svg`
- 1 interactive HTML viewer in `docs/architecture/index.html`
- 1 cross-link added to `docs/ARCHITECTURE.md`
- Roughly 12 commits on `main` (one per diagram + validation + companions + wrap)

Ask the user to `open docs/architecture/index.html` in a browser and review.

---

## Self-review notes

**Spec coverage:** All ten diagrams in spec §4 have a task (Tasks 2–11). Both validation gates from spec §5 have tasks (12–14). Both companions from spec §3.2/§3.3 have tasks (15–16). Cross-link and wrap in Task 17.

**Placeholder scan:** No `TBD`, `TODO`, or hand-waving. Every Mermaid source is complete. Every validation command has expected output. The one `<!-- PASTE ... HERE -->` pattern in Task 16 is an intentional template — Step 2 of that task does the concrete substitution.

**Tooling correction flagged:** Spec §6 said `npx` — host doesn't have Node. Plan swaps to Dockerised `minlag/mermaid-cli`. Same CLI, zero host install. Called out in the plan header so user can't miss it.

**Node naming consistency:** `Stage2Pipeline` / `BriefProcessor` / `AssetSelector` used identically in T3a, D1, and coverage tables. `ctrUI` / `ctrDB` / `ctrCLI` used consistently in T1 and T2. No drift.

**Failure modes covered:**
- Task 15 Step 3 has a Docker-fails fallback (commit source, document render command).
- Task 12 Step 2 has an explicit fix-and-re-run loop.
- Task 13 Step 4 catches files not mapped in the coverage table.
