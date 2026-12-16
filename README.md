# nimble-training

Fine-tuning the Bespoke-Nimble-9B-v3 decision model to give a calibrated yes/no probability for trading setups, then serving it to a trading bot over HTTP.

> **TL;DR**
> - **What:** the model reads a text card for one trading setup and answers one question, `reach_1r`: will price hit +1R (one stop-size of profit) before the stop-loss? The answer is a probability, not generated text.
> - **How:** a versioned data contract with the sibling repo [trading-bot](https://github.com/devbatyr/trading-bot), time-based splits that never break a day's group, 4-bit QLoRA smoke runs on one RTX 3060 12 GB, and serving through Ollama (Q8_0) behind a thin proxy as `trading-nimble:vN`.
> - **Status:** the data pipeline, baselines, smoke training and release pipeline all run end to end. The full training run is **on hold**: the upstream data shows no signal yet. Untuned Nimble-v3 scores ROC-AUC **0.494** on 3,577 test rows, which is no better than a coin flip.

## Why

A general model can answer the question from a prompt, but its probability is not calibrated. Untuned Nimble-v3 predicts 0.657 on average when the real "yes" rate is 0.530. The trading bot acts on a probability threshold, so it needs a number it can trust. Nimble already scores answers as a softmax over answer-token logits (no text generation). That makes it a good base: fine-tune it on labelled setups, fit a temperature on validation data, check it on test data, and report the expected R per trade after fees at each threshold.

## Pipeline

```mermaid
flowchart TD
    EXP["trading-bot: JSONL export<br/>(contract v1.2)"] --> VAL["Validate rows<br/>+ dataset passport"]
    VAL --> SPL["Time splits on UTC midnight<br/>group_id never split, dedup, purge"]
    SPL --> BAS["Baselines: Nimble-v3 as-is<br/>+ confidence rule + random control"]
    BAS --> SMK["QLoRA smoke run<br/>RTX 3060, 4-bit NF4"]
    SMK --> FUL["Full bf16 LoRA run<br/>rented 48 GB GPU"]
    FUL --> CAL["Temperature calibration<br/>fit on valid, check on test"]
    CAL --> REL["Merge → GGUF Q8_0<br/>ollama create trading-nimble:vN"]
    REL --> PRX["Thin proxy<br/>POST /v1/systemone"]
    PRX --> BOT["trading-bot calls the model"]
    classDef planned stroke-dasharray: 5 5
    class FUL,CAL planned
```

Dashed steps are not done yet. The release pipeline and the proxy have been tested on the original v3 adapter.

## Key design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Versioned data contract between the two repos ([docs/dataset-contract.md](docs/dataset-contract.md)) | The repos are built separately. The only links are a JSONL file and one HTTP endpoint. | Every format change needs a new version and a notice to both sides. The master copy lives in trading-bot. |
| Splits by time on UTC midnight, never splitting a `group_id` (symbol + UTC day), plus purge at the boundaries | Signals on the same symbol on the same day are correlated, so random splits leak | Short test window (5 months). Purge drops rows near each boundary (56 here). |
| Target changed from `tp_hit` to `reach_1r`; economics measured by `net_r` (R after fees) | With partial exits, `tp_hit` was true in only ~10 % of rows. `reach_1r` is ~48 %, a balanced target. | Differs from the original brief, so the threshold grid moved to 0.50–0.70 plus the top 20 % |
| 4-bit QLoRA smoke runs at home, full bf16 run in the cloud | A bf16 LoRA on a 9B model does not fit in 12 GB, and a home epoch takes ~10 h | Train and serve use different precisions, so calibration must run on the build that ships |
| Serve with Ollama Q8_0 behind a thin proxy, not our own 4-bit FastAPI server | p95 0.40 s vs 0.68 s; 5 parallel requests in 2.0 s vs 3.4 s (the bot times out at 3 s); Q8_0 is closer to bf16 | Extra merge → GGUF → metadata-patch step. Ollama cannot set the temperature. |
| Keep Nimble's own loss (cross-entropy on answer-token logits), but start from the v3 adapter weights | Reuse the reference method, change only what we must | Nimble's trainer cannot start from an adapter, so we wrote a PEFT wrapper. Before training, its outputs match the baseline bit for bit. |

## Results so far

All quality numbers come from a **debug export** (27,657 replay rows, 2024-01 → 2026-08, no readiness passport). They test the mechanics, not model quality.

| Area | Measurement |
|---|---|
| 4-bit on Qwen3.5 hybrid (DeltaNet) layers | Works on RTX 3060 without workarounds; 9,002 MiB VRAM after load; repeated runs give bit-identical results |
| Scoring latency, 4-bit | 0.69 s for a 739-token prompt, 1.94 s for 2,274 tokens (grows linearly) |
| QLoRA smoke run (400 train / 300 valid, 80 steps × 8) | 15.5 s per step, peak VRAM 10.41 of 11.63 GiB, 20.7 min. A full epoch at home is about 10.1 h. |
| Training wrapper correctness | Before training, valid predictions match baseline A exactly (max \|Δp\| = 0.0, n = 300). The saved checkpoint gives the same results in the scorer and in the server. |
| Serving latency, real cards (n = 300) | Ollama Q8_0 p95 0.40 s vs 4-bit FastAPI 0.68 s (measured on the GPU host) |
| Proxy | Adds ~0.4 ms at p50. Our own Q8_0 build differs from the official one by max \|Δp\| 0.022, mean 0.006 (n = 100). |
| Quantisation gap | 4-bit vs Q8_0: mean \|Δp\| 0.054, max 0.19 (n = 300) |
| Baseline A (untuned Nimble-v3), test | ROC-AUC 0.494 [0.474; 0.512], log loss 0.743, n = 3,577, 2026-04-07 → 2026-08-31 |
| Baseline B (`confidence` rule) / random control | AUC 0.501. The random-probability honesty check passes on valid and test. |

Details: [docs/phase0-measurements.md](docs/phase0-measurements.md), [docs/phase4-smoke.md](docs/phase4-smoke.md), [docs/phase6-prep.md](docs/phase6-prep.md), [docs/baselines/](docs/baselines/) (all in Russian).

## Tech stack

Python 3.12, uv · PyTorch 2.8, transformers 5.17, PEFT 0.21, bitsandbytes 0.50 (NF4), flash-linear-attention, causal-conv1d · Nimble reference code as a pinned git submodule · FastAPI, httpx · llama.cpp (GGUF conversion), Ollama · systemd user services · pytest (165 tests; GPU/model tests are marked)

## Quick start

```sh
git clone -b main https://github.com/devbatyr/nimble-training.git   # work happens on `main`
cd nimble-training
make setup                                    # submodule, uv sync --frozen, GPU/bf16/kernel checks
uv run python scripts/download_models.py      # pinned Qwen3.5-9B + Nimble-v3 adapter (~19 GB)
make test                                     # tests that need no GPU and no weights

make tokenizer                                # once, on machines without the weights
make data DATASET=data/incoming/<file>.jsonl          # validate, passport, splits, training examples
make baselines DATASET=data/incoming/<file>.jsonl     # needs baseline-A scores from scripts/baseline_a.sh
make smoke-train DATASET=data/incoming/<file>.jsonl   # GPU host: 4-bit, 80 steps, pauses Ollama and the server, then restarts them
make release-candidate ADAPTER=runs/<id>/adapter-last TAG=<tag>   # merge → GGUF Q8_0 → Ollama

curl -s http://<GPU_HOST>:8765/v1/systemone -H 'Content-Type: application/json' \
  -d '{"model":"trading-nimble:v0","state":"<card_v1 text>","questions":{"reach_1r":{"type":"noul","instructions":"..."}}}'
```

Datasets and weights are not in git. Datasets come from trading-bot, weights from Hugging Face.

## Related

- [trading-bot](https://github.com/devbatyr/trading-bot) creates the dataset and will call the model. Its research ran 32 months of replay (2024-01 → 2026-08). It found **no entry edge on the 1h timeframe**. The scanner beat a random-direction control by only +0.026 R per trade (t = 1.44, but the bar is t ≥ 2). After fees and slippage, it made −0.007 R per trade. The data-readiness bar is AUC ≥ 0.56, but the 32-month runs only reached 0.50–0.52. Until a dataset passes that bar, this project does not run full training. A fine-tuned model cannot find a signal that the data does not contain.

## How it was built

I built this with a spec-driven, multi-agent AI workflow. An architect model writes the plan (`ROADMAP.md`). A lead model turns each phase into a task and reviews the commits. An implementer model writes the code and tests. I approve every phase before the next one starts. The process is in [docs/WORKFLOW.md](docs/WORKFLOW.md) (in Russian).

## Status & what I'd do differently

- **Done:** Phases 0–1 (environment, v0 server, Ollama packaging). The data pipeline and baselines run on a debug export. The 4-bit smoke training run passed twice. The Phase 6 release pipeline and proxy are ready.
- **Not done:** the cloud training run (not even a trial), temperature calibration (Phase 5) and the `trading-nimble:v1` release. All of these wait for a dataset that passes the readiness bar.
- **Differently:** I would check that the data has a signal before building serving infrastructure. The readiness gate saved cloud money, but a lot of finished work is now waiting.
- **Differently:** I would choose the serving format first. Baseline A was scored on the 4-bit server, but production uses Q8_0, and the two differ by 0.054 on average. So the baselines will have to be scored again on the build that ships.

---

Original Russian README (machine setup, service operations): [docs/README.ru.md](docs/README.ru.md). Nimble-v3 is licensed CC BY-NC 4.0; this project is for personal, non-commercial use.
