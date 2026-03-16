# Architecture

## Overview

Creative Pipeline is a Python application for generating creative video content with voiceovers and captions. It orchestrates video clip composition (via ffmpeg), voiceover generation (via ElevenLabs), caption rendering, asset management, and exposes these capabilities through a UI layer. The project is in early development: the ffmpeg video composition module is implemented, while the remaining modules exist as empty scaffolding.

## Module Map

```mermaid
graph TD
    UI[ui]
    Pipeline[pipeline]
    FFmpeg[ffmpeg]
    Voiceover[voiceover]
    Captions[captions]
    Assets[assets]
    Config[config]

    UI --> Pipeline
    Pipeline --> FFmpeg
    Pipeline --> Voiceover
    Pipeline --> Captions
    Pipeline --> Assets
    FFmpeg --> Config
    Voiceover --> Config
    Captions --> Config
    Assets --> Config
```

## Module Details

### config

- **Path:** `src/config.py`
- **Status:** Implemented
- **Purpose:** Centralized application settings loaded from environment variables and `.env` files.
- **Key classes:**
  - `Settings(BaseSettings)` -- Pydantic settings model with fields for `elevenlabs_api_key`, `openai_api_key`, and `database_url`.
  - `settings` -- Module-level singleton instance.

### ffmpeg

- **Path:** `src/ffmpeg/`
- **Status:** Implemented
- **Purpose:** Video composition -- normalizing clips to a target resolution and frame rate, then concatenating them into a single output file.
- **Key classes:**
  - `VideoComposer` -- Main class. `compose(clips, output, resolution)` normalizes each clip (scale, pad, fps, audio track injection) and concatenates them via ffmpeg's concat demuxer.
- **Normalization pipeline:** For each input clip: `fps=30` -> `scale` (fit inside target) -> `pad` (letterbox/pillarbox with black bars) -> `libx264`/`aac`. Clips without audio get a silent track injected via `anullsrc`. All normalized to `yuv420p` pixel format.
- **Tested with real clips:** 3 vertical videos (2160x3840) downscaled to 1080x1920 and merged successfully (~22s for ~185 MB input -> 14.7 MB output).
- **Notes:** Uses `subprocess.run` directly rather than the `ffmpeg-python` wrapper. See [ADR-001](adr/001-subprocess-over-ffmpeg-python.md).

### voiceover

- **Path:** `src/voiceover/`
- **Status:** Skeleton -- not yet implemented
- **Purpose:** Generate voiceover audio from text, likely via the ElevenLabs API (dependency already declared).

### captions

- **Path:** `src/captions/`
- **Status:** Skeleton -- not yet implemented
- **Purpose:** Render timed captions/subtitles onto video frames or as a sidecar file.

### assets

- **Path:** `src/assets/`
- **Status:** Skeleton -- not yet implemented
- **Purpose:** Manage source assets (images, clips, fonts, audio) -- fetching, caching, and organizing them for the pipeline.

### pipeline

- **Path:** `src/pipeline/`
- **Status:** Skeleton -- not yet implemented
- **Purpose:** Top-level orchestrator that wires together ffmpeg, voiceover, captions, and assets into an end-to-end content generation workflow.

### ui

- **Path:** `src/ui/`
- **Status:** Skeleton -- not yet implemented
- **Purpose:** User-facing interface (CLI or web) for triggering pipeline runs and reviewing outputs.

## Data Flow

```mermaid
flowchart LR
    Input["Source clips\n& text script"] --> Assets
    Assets -->|clips| FFmpeg
    Assets -->|script text| Voiceover
    Voiceover -->|audio file| FFmpeg
    FFmpeg -->|composed video| Captions
    Captions -->|captioned video| Pipeline
    Pipeline -->|final output| UI
```

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| python | ^3.11 | Runtime |
| ffmpeg-python | ^0.2.0 | Declared but not used at runtime (see ADR-001); may serve future convenience utilities |
| elevenlabs | ^1.0.0 | Voiceover generation API client |
| pydantic | ^2.0.0 | Data validation and settings schema |
| pydantic-settings | ^2.0.0 | `.env` file and environment variable loading for `Settings` |
| python-dotenv | ^1.0.0 | `.env` file parsing (used by pydantic-settings) |
| pytest | ^8.0.0 | Test runner (dev) |
| ruff | ^0.4.0 | Linter and formatter (dev) |

External system dependency: **ffmpeg** (and **ffprobe**) must be installed on the host (`brew install ffmpeg` on macOS).

## Key Files

| File | Description |
|---|---|
| `pyproject.toml` | Project metadata, dependencies, tool configuration (Poetry) |
| `Makefile` | Shortcuts for install, test, lint, clean |
| `src/config.py` | Application settings (env vars, `.env`) |
| `src/ffmpeg/composer.py` | VideoComposer -- clip normalization and concatenation |
| `tests/test_composer.py` | Tests for VideoComposer (unit + integration) |
| `docs/ARCHITECTURE.md` | This file |
| `try_compose.py` | Quick manual test script -- composes all clips in `assets/` into `output/merged.mp4` |
| `docs/adr/` | Architecture Decision Records |

## Testing

**Framework:** pytest ^8.0.0

**Location:** `tests/` directory (configured in `pyproject.toml` under `[tool.pytest.ini_options]`).

**Running tests:**

```bash
make test          # or: poetry run pytest
```

**Linting:**

```bash
make lint          # or: poetry run ruff check src tests
```

**Current coverage:**

- `src/ffmpeg/composer.py` -- covered by `tests/test_composer.py`:
  - Validation: empty clip list, missing files, missing ffmpeg binary.
  - Integration: multi-clip merge with resolution and duration assertions, silent-clip audio injection.
  - Integration tests are skipped when ffmpeg is not installed (`@requires_ffmpeg` marker).
- All other modules are empty skeletons with no tests yet.

**Manual testing:**

```bash
# Drop clips into assets/, then:
python try_compose.py
# Output: output/merged.mp4
```
