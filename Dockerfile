FROM python:3.11-slim AS builder

ARG DEV=false

RUN pip install --no-cache-dir poetry==1.8.5
ENV POETRY_VIRTUALENVS_IN_PROJECT=true \
    POETRY_NO_INTERACTION=1

WORKDIR /app
COPY pyproject.toml poetry.lock ./

RUN if [ "$DEV" = "true" ]; then \
      poetry install --no-root; \
    else \
      poetry install --no-root --only main; \
    fi

# --- Runtime ---
FROM python:3.11-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libass9 && \
    rm -rf /var/lib/apt/lists/*

RUN useradd -m appuser

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY pyproject.toml ./
COPY src/ /app/src/
COPY prompts/ /app/prompts/
COPY tests/ /app/tests/
COPY docker-entrypoint.sh /app/

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

RUN mkdir -p /app/.cache/huggingface /app/assets /app/output && \
    chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["python", "-m", "src"]
