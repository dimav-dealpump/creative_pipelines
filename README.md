# creative-pipeline

A pipeline for generating creative video content with voiceovers and captions.

## Setup

### Prerequisites

- Python 3.11+
- [Poetry](https://python-poetry.org/docs/#installation)
- ffmpeg installed on your system

### Installation

```bash
make install
cp .env.example .env
# Fill in your API keys in .env
```

## Usage

```bash
# Web UI
make ui          # Streamlit on localhost:8501

# CLI
python -m src.cli generate --help
python -m src.cli render --help
python -m src.cli ingest --help
```

### Voice Setup

```bash
# Fetch ElevenLabs premade voices (one-time)
python scripts/fetch_voices.py
```

Voices appear in the sidebar with gender markers (e.g., "Sarah - Mature, Reassuring, Confident · W"). Default is Sarah (W).

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full module map and data flow.

## Modules

- `src/config.py` — Centralized settings (Pydantic, loaded from `.env`)
- `src/ffmpeg/` — Video composition, transitions, audio mixing (via ffmpeg subprocess)
- `src/voiceover/` — ElevenLabs TTS with word-level timestamps and segment mapping
- `src/captions/` — ASS subtitle generation with karaoke-style word highlighting
- `src/assets/` — Asset ingestion, scene detection, embedding-based search (pgvector), face detection (InsightFace ArcFace) for character consistency
- `src/pipeline/` — LLM brief processing, asset selection (with optional character-aware filtering), render orchestration
- `src/ui/` — Streamlit web UI with 4-step wizard, human-in-the-loop review, and a Characters tab for curating detected people

## Features

- 4-step ad generation wizard (brief → segments → assets → render)
- Two quality tiers: **Fast** (SigLIP-only retrieval) and **Aligned** (shot-planner + Gemini vision-judge reranker)
- Background music with volume/loop/duck/fade controls and post-render re-mux
- Caption re-editing without re-rendering visuals
- Google Drive ingest (single file or whole folder)
- **Character consistency** — detect recurring people across the library, pick one per brief, auto-fallback to generic clips when the character has no on-topic footage

## Development

```bash
make test    # run tests
make lint    # run linter
make clean   # clean build artifacts
```

## License

TODO
