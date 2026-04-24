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

### T1 — System Context

One box for the whole app, every outbound and inbound dependency named explicitly. Optional edges dashed.

```mermaid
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

### T2 — Containers

`docker-compose.yml` plus the `docker-entrypoint.sh` migration hook.

```mermaid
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

### T3a — Component: `src/pipeline/`

Every module under `src/pipeline/`. `Stage2Pipeline` is the orchestrator; the ALIGNED tier adds `ShotPlanner` + `VisionJudge`. `LLMProvider` is the abstraction over Gemini/OpenAI.

```mermaid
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

### T3b — Component: render path (`src/ffmpeg/` + `src/captions/`)

The six-step ffmpeg chain invoked by `Stage1Pipeline.render()`. Pure subprocess work (ADR-001 decided against `ffmpeg-python`).

```mermaid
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

### T3c — Component: asset library (`src/assets/`)

Two lanes on one canvas — ingest (top) and retrieval (bottom). All persistence flows through `AssetDatabase` against the seven-table schema (see [M1](#m1--er-diagram)).

```mermaid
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

### T3d — Component: UI + CLI entry points

Two entry points into the pipeline: Streamlit wizard (`src/ui/`) and argparse CLI (`src/cli.py`). Both converge on `Stage2Pipeline`.

```mermaid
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

## Business / Domain View

### D1 — Ad-generation value stream

Domain flow from brief to MP4. Every edge annotated with either data moving or cost incurred. ALIGNED branch (dashed-to-tier-gated) adds cost and latency in exchange for better shot-level matching.

```mermaid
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

### D2 — Asset-library value stream

Raw video → PostgreSQL. Fan-out to parallel embedding/detection branches, fan-in to DB writes. Dedup happens by SHA256 before any compute.

```mermaid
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

### D3 — FAST vs ALIGNED decision

Tier selection is a config flag; behavior diverges at `AssetSelector.select()`. ALIGNED adds `ShotPlanner` and `VisionJudge`, both gated on fallback behavior for robustness.

```mermaid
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

## Data Model

### M1 — ER diagram

Seven tables. IVFFlat indexes are lazy-created once row thresholds are met: 200 rows for asset content/style/caption embeddings, 1000 rows for keyframes, 50 rows for character face embeddings. Indexes not shown in the ER but noted in spec §4.3.

```mermaid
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

**Migration history:** Initial schema is created idempotently by `AssetDatabase.migrate()` on container boot (see `docker-entrypoint.sh`). Evolutionary changes live under [`migrations/`](../migrations/).

## Coverage & Validation

### Table A — Module coverage

Every `.py` file under `src/` → owning diagram node. `__init__.py` files are listed with `— (package init)` markers; they hold no behavior and are therefore not visualized.

| File | Diagram(s) | Node | Notes |
|------|------------|------|-------|
| `src/__init__.py` | — | — | package init |
| `src/__main__.py` | T3d | `main` (`python -m src`) | |
| `src/cli.py` | T3d | `cli` (argparse `build_parser`) | |
| `src/config.py` | T2, D3 | Settings / PipelineTier gate | env surface; gates FAST vs ALIGNED |
| `src/assets/__init__.py` | — | — | package init |
| `src/assets/captioner.py` | T3c, D2 | `CAP` (AssetCaptioner) | optional Gemini dense captions |
| `src/assets/database.py` | T3c, M1 | `ADB` (AssetDatabase) | owns all 7 tables |
| `src/assets/drive.py` | T3c | `DRV` (DriveConnector) | Drive v3 read-only |
| `src/assets/embeddings.py` | T3c, D2 | `ES` / `ES2` (EmbeddingService) | SigLIP 2 + HSV style |
| `src/assets/face_detector.py` | T3c, D2 | `FD` (FaceDetector + InsightFaceBackend) | |
| `src/assets/ingest.py` | T3c, D2 | `AI` (AssetIngestor) + `SD` + `SR` | orchestrates ingest lane |
| `src/assets/paths.py` | T3c | `PATHS` (paths.resolve) | |
| `src/captions/__init__.py` | — | — | package init |
| `src/captions/ass_generator.py` | T3b | `CG` (CaptionGenerator) | ASS + karaoke |
| `src/ffmpeg/__init__.py` | — | — | package init (empty) |
| `src/ffmpeg/audio_mixer.py` | T3b | `AM` (AudioMixer.mix_transition_audio) | |
| `src/ffmpeg/composer.py` | T3b | `VC1` / `VC2` / `VC3` (VideoComposer) | compose + mix_audio + burn_subtitles |
| `src/ffmpeg/music_mixer.py` | T3b | `BMM` (BackgroundMusicMixer) | ADR-006 |
| `src/ffmpeg/transitions.py` | T3b | `TT` (TransitionType enum) | |
| `src/pipeline/__init__.py` | — | — | package init |
| `src/pipeline/asset_selector.py` | T3a, D1 | `AS` (AssetSelector) | |
| `src/pipeline/brief_processor.py` | T3a, D1 | `BP` (BriefProcessor) | |
| `src/pipeline/gemini_retry.py` | T3a | `GR` (gemini_retry.call_with_retry) | |
| `src/pipeline/hybrid_retrieval.py` | T3a | `RRF` (reciprocal_rank_fusion) | |
| `src/pipeline/intermediates.py` | T3a | `IM` (intermediates) | caption/music re-edit |
| `src/pipeline/keyframe_cache.py` | T3a | `KC` (keyframe_cache.extract_keyframe) | |
| `src/pipeline/llm_provider.py` | T3a | `LP` / `GP` / `OP` (LLMProvider protocol + GeminiProvider + OpenAIProvider) | |
| `src/pipeline/narration_rewriter.py` | T3a, D1 | `NR` (NarrationRewriter) | |
| `src/pipeline/script_aware_rewrite.py` | T3a, D1 | `SAR` (ScriptAwareRewriter) | ADR-014 Phase A + B |
| `src/pipeline/shot_planner.py` | T3a, D1, D3 | `SP` (ShotPlanner.plan_segment) | ALIGNED only |
| `src/pipeline/stage1.py` | T3a, T3b, D1 | `Stage1` (Stage1Pipeline.render) | render orchestrator |
| `src/pipeline/stage2.py` | T3a, D1, T3d | `Stage2` (Stage2Pipeline.render) | top-level orchestrator |
| `src/pipeline/transition_utils.py` | T3a | `TU` (transition_utils.build_transitions_list) | |
| `src/pipeline/vision_judge.py` | T3a, D1, D3 | `VJ` (VisionJudge.rank) | ALIGNED only |
| `src/ui/__init__.py` | — | — | package init |
| `src/ui/app.py` | T3d | `app` (Streamlit entry) | |
| `src/ui/pipeline_runner.py` | T3d | `runner` (PipelineRunner) | |
| `src/ui/state.py` | T3d | `state` (init_state / reset_to_step) | |
| `src/ui/views/__init__.py` | — | — | package init |
| `src/ui/views/generate.py` | T3d | `vGen` (4-step wizard) | |
| `src/ui/views/library.py` | T3d | `vLib` (library browser) | |
| `src/ui/views/search.py` | T3d | `vSearch` (asset search) | |
| `src/ui/views/step3_helpers.py` | T3d | `vStep3` (step 3 helpers) | |
| `src/voiceover/__init__.py` | — | — | package init |
| `src/voiceover/elevenlabs_tts.py` | D1, T3a | `TTS` (VoiceoverGenerator) | |
| `src/voiceover/segment_mapper.py` | D1, T3a | `SMap` / `SM` (map_words_to_segments) | ADR-005 |

**Out of scope (not visualized):** `scripts/*.py`, `try_*.py` at repo root, `tests/`, `eval/`, `.venv/`, `.claude/worktrees/`. See spec §9.

### Table B — External-surface coverage

#### B.1 Config settings → consumer node

Every attribute defined on `Settings` in [`src/config.py`](../src/config.py).

| Setting | Consumer node(s) |
|---------|------------------|
| `elevenlabs_api_key` | T1 `ELEVENLABS`, D1 `TTS` |
| `elevenlabs_voice_id` | D1 `TTS` |
| `elevenlabs_model` | D1 `TTS` |
| `openai_api_key` | T1 `OPENAI`, T3a `OP` |
| `gemini_api_key` | T1 `GEMINI`, T3a `GP` |
| `llm_provider` | T3a `LP` (`create_llm_provider`) |
| `llm_model` | T3a `LP` (`create_llm_provider`) |
| `database_url` | T3c `ADB`, T1/T2 `PG`/`ctrDB` |
| `assets_dir` | T3c `AI`, T1 `FS` |
| `google_drive_credentials_path` | T3c `DRV` |
| `google_drive_token_path` | T3c `DRV` |
| `google_drive_folder_id` | T3c `DRV` (CLI default) |
| `google_drive_temp_dir` | T3c `DRV` |
| `google_drive_max_file_size_gb` | T3c `DRV` |
| `retrieval_top_k` | T3a `RRF`, T3a `AS` |
| `pipeline_tier` | D3 `Tier` gate |
| `shot_planner_target_seconds` | D3 `ShotPlan`, T3a `SP` |
| `vision_judge_top_k` | D3 `TopK`, T3a `VJ` |
| `vision_judge_model` | T3a `VJ` |
| `vision_judge_on_error` | D3 `OnErr` gate |
| `judge_review_threshold` | T3a `VJ` |
| `rewrite_soft_threshold` | D1 `NR`, T3a `NR` |
| `enable_script_aware_rewrite` | D1 `SAR` (Phase A toggle) |
| `script_aware_content_threshold` | D1 `SAR`, T3a `SAR` |
| `script_aware_max_rewrites` | T3a `SAR` |
| `script_aware_judge_model` | T3a `SAR` (Phase B) |
| `script_aware_judge_band` | T3a `SAR` (Phase B) |
| `script_aware_max_judge_calls` | T3a `SAR` (Phase B) |
| `enable_script_aware_judge` | T3a `SAR` (Phase B toggle) |
| `enable_caption_retrieval` | T3a `RRF` |
| `caption_retrieval_k` | T3a `RRF` |
| `asset_captioner_model` | T3c `CAP`, D2 `Caption` |
| `face_detection_enabled` | T3c `FD`, D2 `Faces` |

Re-run this check after future changes to `src/config.py`:

```bash
grep -E "^    [a-z_]+:" src/config.py | sed -E 's/^    ([a-z_]+):.*/\1/' | sort -u
```

#### B.2 External libraries → consumer node

Every third-party dependency declared in [`pyproject.toml`](../pyproject.toml) that represents an external service or non-trivial subsystem.

| Library | Service / subsystem | Consumer node |
|---------|---------------------|---------------|
| `elevenlabs` | ElevenLabs TTS | T1 `ELEVENLABS`, D1 `TTS` |
| `openai` | OpenAI Chat Completions | T1 `OPENAI`, T3a `OP` |
| `google-genai` | Gemini (chat + vision) | T1 `GEMINI`, T3a `GP` / `VJ`, T3c `CAP` |
| `google-api-python-client` + `google-auth-oauthlib` + `google-auth-httplib2` | Google Drive v3 | T1 `DRIVE`, T3c `DRV` |
| `pgvector` + `psycopg2-binary` | PostgreSQL vector storage | T1 `PG`, T2 `ctrDB`, T3c `ADB`, M1 (all tables) |
| `scenedetect` (opencv-headless) | Scene detection | T3c `SD`, D2 `Detect` |
| `transformers` + `torch` | SigLIP 2 (HuggingFace) | T1 `HF`, T3c `ES`, D2 `Content` / `CaptionEmb` |
| `insightface` + `onnxruntime` | ArcFace face embeddings | T1 `HF`, T3c `FD`, D2 `Faces` |
| `Pillow` | Frame I/O | T3c `ES`, D2 `KF` |
| `scikit-learn` | k-means (dominant colors) + face clustering | T3c `ES`, T3c `FD`, D2 |
| `streamlit` | UI framework | T2 `ctrUI`, T3d `app` |
| `pydantic` + `pydantic-settings` | Settings validation | T3d / all (via `src/config.py`) |
| `ffmpeg-python` | (legacy import, unused per ADR-001 — kept for test fixtures) | T3b (binding to raw `ffmpeg` subprocess instead) |

#### B.3 Migrations → ER nodes

| File | Tables touched |
|------|----------------|
| `migrations/002_keyframe_embeddings.sql` | M1 `asset_keyframes` (adds keyframe-level embeddings) |
| *(initial schema — no dedicated file)* | M1 `source_videos`, `assets`, `characters`, `asset_characters`, `character_face_samples`, `generated_videos` — created idempotently by `AssetDatabase.migrate()` on container boot (see `docker-entrypoint.sh`) |

#### B.4 Environment variables in `docker-compose.yml`

| Env var | Consumer | Notes |
|---------|----------|-------|
| `DATABASE_URL` | T3c `ADB` | Overridden inside `ctrUI`/`ctrCLI` to point at `ctrDB` |
| `ASSETS_DIR` | T3c `AI`, T1 `FS` | Overridden to `/app/assets` inside containers |
| `POSTGRES_DB` / `POSTGRES_USER` / `POSTGRES_PASSWORD` | T2 `ctrDB` | Postgres container bootstrap |
| (everything else) | — | loaded from `.env` — list mirrors Table B.1 above |
