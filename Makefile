.PHONY: setup test install-service

setup:
	git submodule update --init
	uv sync --frozen
	uv run python scripts/check_env.py

test:
	uv run pytest -m "not gpu and not models"

install-service:
	scripts/install_service.sh
