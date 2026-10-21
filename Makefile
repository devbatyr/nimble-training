.PHONY: setup test install-service data tokenizer data-test baselines metrics-test smoke-train train-test release-candidate proxy-test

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

# Training (Phase 4). Runs on the GPU server (192.168.1.20); examples-{train,valid}.jsonl must be in data/processed/<id>/ there.
# make smoke-train DATASET=data/incoming/<file>.jsonl DEBUG=1   (400 train / 300 valid examples, 80 steps, 4 bit; GPU taken via gpu_exclusive.sh)
# Without make: scripts/gpu_exclusive.sh --stop-ollama --stop-server -- uv run python -m nimble_training.train --dataset-id <id>-debug --precision nf4 \
#   --train-n 400 --valid-n 300 --max-steps 80 --warmup-steps 8 --debug --run-id smoke-nf4-debug --baseline-predictions <valid.jsonl of baseline A>
smoke-train:
	@test -n "$(DATASET)" || (echo "usage: make smoke-train DATASET=data/incoming/<file>.jsonl DEBUG=1"; exit 2)
	@ID=$$(basename $(DATASET) .jsonl); DIR=$$(ls -d data/processed/$$ID-*$(if $(DEBUG),-debug,) | grep $(if $(DEBUG),-e '-debug$$',-v -e '-debug$$') | head -1); \
	 test -n "$$DIR" || (echo "no processed examples for $$ID: run make data"; exit 2); DSID=$$(basename $$DIR); \
	 PRED=$$(ls data/predictions/$$DSID/*/valid.jsonl 2>/dev/null | head -1); \
	 scripts/gpu_exclusive.sh --stop-ollama --stop-server -- uv run python -m nimble_training.train --dataset-id $$DSID --precision nf4 \
	   --train-n 400 --include-longest --valid-n 300 --max-steps 80 --warmup-steps 8 $(if $(DEBUG),--debug,) --run-id smoke-nf4-$$(date +%Y%m%d-%H%M%S) \
	   $${PRED:+--baseline-predictions $$PRED} --reason "make smoke-train"

train-test:  # CPU tests of the training package (torch + peft: run on the GPU server)
	CUDA_VISIBLE_DEVICES= uv run pytest -q tests/test_train.py

# Release candidate (Phase 6 groundwork): adapter -> merged bf16 -> GGUF Q8_0 -> decision metadata -> `ollama create trading-nimble-exp:<TAG>`. On the GPU server.
# make release-candidate ADAPTER=runs/<id>/adapter-last TAG=v3-q8        (files in models/release/<TAG>/, report release_report.json)
# without make: uv run python scripts/release_candidate.py --adapter <dir> --tag <tag>
release-candidate:
	@test -n "$(ADAPTER)" -a -n "$(TAG)" || (echo "usage: make release-candidate ADAPTER=<adapter dir> TAG=<exp tag>"; exit 2)
	PYTHONPATH=. uv run python scripts/release_candidate.py --adapter $(ADAPTER) --tag $(TAG)

proxy-test:  # proxy tests on a mock Ollama (no GPU)
	PYTHONPATH=. uv run pytest -q tests/test_proxy.py
