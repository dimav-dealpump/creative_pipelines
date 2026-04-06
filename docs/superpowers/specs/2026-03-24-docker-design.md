# Docker Containerization Design

## Goal

Containerize the creative pipeline with PostgreSQL+pgvector, making it ready to deploy and test without manual dependency installation.

## Architecture

Two-container docker-compose setup: an `app` container (Python 3.11-slim, ffmpeg, all pipeline code) and a `db` container (`pgvector/pgvector:pg17`). Multi-stage Dockerfile keeps the image small. Named volumes for Postgres data and HuggingFace model cache; bind mounts for assets and output.

---

## Dockerfile (Multi-stage)

### Stage 1: Builder

```dockerfile
FROM python:3.11-slim AS builder

ARG DEV=false

RUN pip install poetry==1.8.5
ENV POETRY_VIRTUALENVS_IN_PROJECT=true \
    POETRY_NO_INTERACTION=1

WORKDIR /app
COPY pyproject.toml poetry.lock ./

RUN if [ "$DEV" = "true" ]; then \
      poetry install --no-root; \
    else \
      poetry install --no-root --only main; \
    fi
```

- Poetry installs deps into `/app/.venv`
- `DEV=true` build arg includes pytest/ruff for testing
- `--no-root` skips installing the project itself (we copy source separately)
- Only `pyproject.toml` + `poetry.lock` copied first for layer caching

### Stage 2: Runtime

```dockerfile
FROM python:3.11-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libass9 && \
    rm -rf /var/lib/apt/lists/*

RUN useradd -m appuser

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY pyproject.toml ./
COPY src/ /app/src/
COPY tests/ /app/tests/

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

RUN mkdir -p /app/.cache/huggingface /app/assets /app/output && \
    chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["python", "-m", "src"]
```

- `ffmpeg` + `libass9` installed via apt (libass9 is runtime-only, no -dev)
- Venv copied from builder — no Poetry in final image
- `pyproject.toml` copied for pytest config (`testpaths`, ruff settings)
- Tests always copied (harmless if dev deps absent — just unused files)
- Runs as non-root `appuser` for security
- `HF_HOME` set to app-owned directory for model cache
- No `ENTRYPOINT` override needed for CLI — subcommands passed as CMD/args

---

## Docker Compose

```yaml
services:
  db:
    image: pgvector/pgvector:pg17
    volumes:
      - pg_data:/var/lib/postgresql/data
    environment:
      POSTGRES_DB: creative_pipeline
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 5s
      timeout: 5s
      retries: 5

  app:
    build:
      context: .
      args:
        DEV: "${DEV:-false}"
    depends_on:
      db:
        condition: service_healthy
    volumes:
      - ./assets:/app/assets
      - ./output:/app/output
      - model_cache:/app/.cache/huggingface
    env_file: .env
    environment:
      DATABASE_URL: postgresql://postgres:postgres@db:5432/creative_pipeline
      ASSETS_DIR: /app/assets

volumes:
  pg_data:
  model_cache:
```

### Service Details

**`db`:**
- `pgvector/pgvector:pg17` — Postgres 17 with pgvector pre-installed
- Healthcheck via `pg_isready` — app container waits for this
- Named volume `pg_data` persists database across restarts
- Default credentials (`postgres:postgres`) — override via `.env` for production

**`app`:**
- Built from project root Dockerfile
- `depends_on` with `service_healthy` — waits for Postgres to accept connections
- Bind mounts for `assets/` and `output/` — visible on host filesystem
- Named volume `model_cache` — HuggingFace models persist across rebuilds
- `env_file: .env` — loads API keys (ElevenLabs, Gemini, OpenAI)
- `environment:` sets `DATABASE_URL` to compose `db` service (takes precedence over `.env`)
- `DEV` build arg read from environment: `DEV=true docker compose build`

---

## .dockerignore

```
.git
.env
__pycache__
*.pyc
assets/
output/
.venv
.mypy_cache
.ruff_cache
.pytest_cache
docs/
*.egg-info
.DS_Store
.superpowers/
```

Excludes large/sensitive files from build context. `assets/` and `output/` are bind-mounted at runtime, not baked into the image.

---

## Usage

### Build and run

```bash
# Build production image
docker compose build

# Build with dev dependencies (for testing)
DEV=true docker compose build

# Run any CLI command
docker compose run --rm app render --script "..." --clips clip1.mp4
docker compose run --rm app assets ingest file video.mp4
docker compose run --rm app assets ingest directory ./assets/originals --recursive
docker compose run --rm app assets stats
docker compose run --rm app generate --hook "..." --body "..." --cta "..." --direction "..."

# Run tests (requires DEV=true build)
docker compose run --rm --entrypoint pytest app

# Interactive shell
docker compose run --rm --entrypoint bash app
```

Note: `docker compose run --rm` creates a one-off container that is removed after exit. For long-running operations, `docker compose up app` keeps the container alive.

### First-time setup

```bash
cp .env.example .env
# Edit .env with your API keys
docker compose build
docker compose run --rm app assets ingest directory ./assets/originals --recursive
```

Database migration happens automatically on first ingest command (`database.migrate()` is called by every ingest handler).

---

## Testing

Tests run inside the app container with dev dependencies:

```bash
DEV=true docker compose build
docker compose run --rm --entrypoint pytest app
```

Most tests mock the database and don't need a running Postgres. Tests that do need Postgres get it from the compose `db` service (already running via `depends_on`).

The `test-ffmpeg` smoke test verifies ffmpeg/libass are available:
```bash
docker compose run --rm app test-ffmpeg
```

---

## Environment Variables

| Variable | Required | Default (compose) | Description |
|----------|----------|-------------------|-------------|
| `DATABASE_URL` | Yes | `postgresql://postgres:postgres@db:5432/creative_pipeline` | Set by compose |
| `ASSETS_DIR` | No | `/app/assets` | Set by compose |
| `ELEVENLABS_API_KEY` | For voiceover | — | Via `.env` file |
| `GEMINI_API_KEY` | For generate | — | Via `.env` file |
| `OPENAI_API_KEY` | If using OpenAI | — | Via `.env` file |
| `LLM_PROVIDER` | No | `gemini` | Via `.env` file |
| `LLM_MODEL` | No | (provider default) | Via `.env` file |

---

## Production Considerations

- Override `POSTGRES_PASSWORD` with a strong password
- Use Docker secrets or a vault for API keys instead of `.env`
- Consider adding `restart: unless-stopped` to compose services
- No ports are exposed by default — add port mappings if remote access to Postgres is needed
- GPU support (CUDA) can be added later with `nvidia/cuda` base image and `deploy.resources.reservations.devices` in compose
- Image size estimate: ~2.5GB (Python 3.11-slim + ffmpeg + Python deps including PyTorch CPU). Consider CPU-only PyTorch index (`https://download.pytorch.org/whl/cpu`) to reduce to ~1.2GB.
- For production, remove `DATABASE_URL` from compose `environment` and set it in `.env` instead, so `.env` is the single source of truth

---

## Files Created

- `Dockerfile` — Multi-stage build (builder + runtime)
- `docker-compose.yml` — Two services (app + db) with volumes
- `.dockerignore` — Exclude unnecessary files from build context
