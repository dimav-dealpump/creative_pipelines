.PHONY: install test lint clean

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
