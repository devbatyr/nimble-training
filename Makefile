.PHONY: setup test install-service data tokenizer data-test baselines metrics-test

setup:
	git submodule update --init
	uv sync --frozen
	uv run python scripts/check_env.py

test:
	uv run pytest -m "not gpu and not models"

install-service:
	scripts/install_service.sh

# Data pipeline (Phase 2). Light, torch-free environment: runs on voyager (single thread) and on the GPU server.
DATA_ENV = --no-project --with transformers==5.17.0 --with huggingface-hub --with pyyaml --with pytest --with sentencepiece==0.2.2

tokenizer:  # tokenizer files only (no weights) into models/tokenizer/, for machines without models/hf
	PYTHONPATH=. uv run $(DATA_ENV) python scripts/download_tokenizer.py

# make data DATASET=data/incoming/<file>.jsonl [DEBUG=1]
data:
	@test -n "$(DATASET)" || (echo "usage: make data DATASET=data/incoming/<file>.jsonl [DEBUG=1]"; exit 2)
	PYTHONPATH=. uv run $(DATA_ENV) python -m nimble_training.data all $(DATASET) $(if $(DEBUG),--debug,)

data-test:
	PYTHONPATH=. uv run $(DATA_ENV) pytest -q tests/test_data_validate.py tests/test_data_splits.py tests/test_data_examples.py tests/test_data_pipeline.py

# Baselines A and B + metrics report (Phase 3). Light environment (numpy only); A's predictions come from the GPU server (scripts/baseline_a.sh).
# make baselines DATASET=data/incoming/<file>.jsonl [DEBUG=1]   (runs `make data` first if the splits are missing)
BASE_ENV = --no-project --with numpy --with pyyaml --with pytest

baselines:
	@test -n "$(DATASET)" || (echo "usage: make baselines DATASET=data/incoming/<file>.jsonl [DEBUG=1]"; exit 2)
	PYTHONPATH=. OMP_NUM_THREADS=1 uv run $(BASE_ENV) python -m nimble_training.metrics baselines $(DATASET) $(if $(DEBUG),--debug,)

metrics-test:
	PYTHONPATH=. OMP_NUM_THREADS=1 uv run $(BASE_ENV) pytest -q tests/test_metrics.py tests/test_baselines.py
