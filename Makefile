.PHONY: install test lint clean ui docker-build docker-build-dev docker-test docker-up docker-down docker-cli

install:
	poetry install

test:
	poetry run pytest

lint:
	poetry run ruff check src tests

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache dist build *.egg-info

ui:
	poetry run streamlit run src/ui/app.py

# Docker — deploy
docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f ui

# Docker — CLI (one-off commands)
docker-cli:
	docker compose run --rm --profile cli cli $(CMD)

# Docker — dev/test
docker-build-dev:
	DEV=true docker compose build

docker-test: docker-build-dev
	docker compose run --rm --profile cli --entrypoint pytest cli

# Google Drive (local)
drive-auth:
	poetry run python -m src drive auth

drive-ls:
	poetry run python -m src drive ls --recursive

drive-ingest:
	poetry run python -m src drive ingest-folder --recursive

# Google Drive (docker)
docker-drive-ls:
	docker compose run --rm --profile cli cli python -m src drive ls

docker-drive-ingest:
	docker compose run --rm --profile cli cli python -m src drive ingest-folder
