.PHONY: install test lint clean ui docker-build docker-build-dev docker-test docker-up docker-down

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

# Docker
.PHONY: docker-build docker-build-dev docker-test docker-up docker-down

docker-build:
	docker compose build

docker-build-dev:
	DEV=true docker compose build

docker-test: docker-build-dev
	docker compose run --rm --entrypoint pytest app

docker-up:
	docker compose up -d

docker-down:
	docker compose down

# Google Drive
drive-auth:
	poetry run python -m src drive auth

drive-ls:
	poetry run python -m src drive ls --recursive

drive-ingest:
	poetry run python -m src drive ingest-folder --recursive
