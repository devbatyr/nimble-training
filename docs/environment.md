# Environment (Phase 0)

Source of truth: `pyproject.toml` + `uv.lock`. Set up with `make setup` on 192.168.1.20 (checked 2026-10-19).

| Package | Version | Note |
|---|---|---|
| Python | 3.12.15 (uv) | |
| torch | 2.8.0+cu128 | PyTorch `cu128` index; driver 595 / CUDA 13.2 runs it |
| transformers | 5.17.0 | Nimble reference |
| peft | 0.21.0 | Nimble reference |
| accelerate | 1.15.0 | Nimble reference |
| sentencepiece / pillow | 0.2.2 / 12.3.0 | Nimble reference |
| huggingface-hub | 1.33.0 | resolved by uv, compatible with transformers 5.17 |
| flash-linear-attention (fla-core) | 0.5.2 | pure Triton |
| causal-conv1d | 1.7.0 | **prebuilt wheel**, no nvcc needed |
| bitsandbytes | 0.50.2 | latest on PyPI on 2026-10-19 |

## causal-conv1d wheel

Source: `https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl`
(upstream GitHub release, tag v1.7.0). Pinned via `[tool.uv.sources]`. Imports fine on the server (`scripts/check_env.py`).

## Nimble code

Submodule `third_party/nimble` pinned to `4edb0703a2e75d0170c3a45645a1961f4d1a2867`. Not a pip package: `nimble_training/__init__.py`
puts it on `sys.path`. Never edited in place.
