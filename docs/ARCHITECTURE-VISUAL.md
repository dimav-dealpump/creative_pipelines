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

## Business / Domain View

<!-- D1–D3 diagrams inserted in Tasks 8–10 -->

## Data Model

<!-- M1 diagram inserted in Task 11 -->

## Coverage & Validation

<!-- Tables A and B inserted in Tasks 13–14 -->
