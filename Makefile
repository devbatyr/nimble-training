.PHONY: setup test

setup:
	git submodule update --init
	uv sync --frozen
	uv run python scripts/check_env.py

test:
	uv run pytest -m "not gpu and not models"
