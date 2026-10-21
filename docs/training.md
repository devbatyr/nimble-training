# Обучение (Фаза 4, шаг 1)

Один скрипт для дома (RTX 3060, 4 бита) и облака (bf16): `python -m nimble_training.train` (`nimble_training/train/`).
Метод — Nimble: cross-entropy по логитам токенов-кандидатов в последней позиции промпта. Вход — `data/processed/<dataset_id>[-debug]/examples-{train,valid}.jsonl` (Фаза 2): `input_ids`, `candidate_ids`, `label_index`, `weight`. Повторной токенизации нет; `labels.*` и `decision.*` скрипт не читает.

## Запуск

Дом, дымовой прогон (на 192.168.1.20; GPU берётся только через `gpu_exclusive.sh`, сервис `trading-nimble` и Ollama поднимаются обратно при любом исходе):

```
make smoke-train DATASET=data/incoming/<file>.jsonl DEBUG=1
# то же без make:
scripts/gpu_exclusive.sh --stop-ollama --stop-server -- uv run python -m nimble_training.train --dataset-id <id>-debug \
  --precision nf4 --train-n 400 --valid-n 300 --max-steps 80 --warmup-steps 8 --debug --run-id smoke-nf4-debug \
  --baseline-predictions data/predictions/<id>-debug/<model_version>/valid.jsonl
```

Облако (шаги 2–3 Фазы 4, здесь не запускались): `--precision bf16`, без `--train-n/--valid-n`, `--max-steps` по размеру эпохи. Замер VRAM без обучения: `--probe`.
Проверка чекпоинта скорером и сервером (на порту 8766, не 8765): `scripts/check_checkpoint.py --run runs/<id>` внутри `gpu_exclusive.sh --stop-server`.
Тесты CPU (нужны torch и peft, поэтому на GPU-сервере): `make train-test`.

## Параметры (умолчания = референс Nimble)

| параметр | умолчание | комментарий |
|---|---|---|
| `--precision` | `nf4` | `nf4`: загрузка как в `QuantizedCandidateScorer` (NF4, double quant, compute bf16), общий код `load_quantized_base`; `bf16`: как `nimble.training.model_loading.load_base` |
| `--learning-rate` | 5e-5 | AdamW, weight decay 0, линейный спад, `--warmup-steps` |
| батч | 1 × `--grad-accum 8` | эффективный батч 8; `--max-grad-norm 1` |
| `--max-length` | 2048 | примеры длиннее отбрасываются (считаются в `run_config.json`) |
| `--train-n / --valid-n` | 0 (все) | детерминированная случайная выборка по `--seed` (17), порядок файла сохраняется |
| `--eval-every / --patience` | 0 / 0 | валидация каждые N шагов; ранняя остановка по valid log loss через `--patience` валидаций без улучшения (механика покрыта тестом) |
| `--no-class-weights` | выкл. | отключает веса примеров из Фазы 2 |

## Осознанные отклонения от референса (`schema_train.py`)

1. **Старт с адаптера v3**, а не новый адаптер: `PeftModel.from_pretrained(base, v3, is_trainable=True)`. Ранг 64, alpha 128 и target modules — как у v3. `r=16` из ROADMAP — параметр референса для нового адаптера, здесь неприменим. Обучаются только LoRA языковой части (список параметров проверяется при запуске и в тесте), vision-блок выгружается из памяти.
2. **Веса классов** (`weight` из Фазы 2, считаются только на train) умножаются на loss каждого примера; референс обучает без весов.
3. `lora_dropout` остаётся 0.0 (как сохранён в v3); референс — 0.05.
4. **Собственный цикл вместо `transformers.Trainer`**: те же AdamW, linear schedule с warmup, clip 1.0, bf16 autocast, gradient checkpointing (non-reentrant), логирование каждого шага в CSV, ранняя остановка и замеры VRAM. Импортом из Nimble: `CandidateCollator`, `candidate_logits`, `candidate_projection`.
5. **Валидация идёт путём скорера** (скрытое состояние бэкбона + FP32-проекция кандидатов, без autocast), поэтому «до обучения» совпадает с бейзлайном A; обучение — референсным `candidate_logits` (bf16 autocast).
6. 4 бита: `prepare_model_for_kbit_training` **не** используется (он переводит `embed_tokens`/`lm_head` в FP32 — это ≈ +3.8 GiB); non-reentrant checkpointing не требует градиента по входам.

## VRAM: что выбрано

Запас после загрузки 4-битной модели ≈ 3.3 GiB (Фаза 0, backlog). Замер одного шага forward+backward (`--probe`, `runs/probe-nf4/probe.json`): `embed_tokens` и `lm_head` остаются на GPU в bf16, выносить на CPU не потребовалось. Цифры замера и пик на реальных шагах — в `docs/phase4-smoke.md`.

## Что лежит в `runs/<run_id>/` (не в git)

`run_config.json` (аргументы, seed, `dataset_id`, sha256 файлов примеров, ревизии базы/адаптера, коммиты репозитория и submodule, версии пакетов, GPU, precision, причина запуска, отклонения от референса, число обучаемых параметров), `train_log.csv` (шаг, loss, ce, lr, grad_norm, VRAM allocated/peak, секунды на шаг; в строках валидации — valid log loss, Brier, n), `before.json` / `after.json` (valid-метрики и p по id), `summary.json`, `adapter-last/` (и `adapter-best/` при `--eval-every`) с `schema_config.json`, `probe.json`, `checkpoint_check.json`.

`schema_config.json` чекпоинта — контракт v3 без изменений (task, коды и id кандидатов, хеши исходников промпта) плюс блок `training`; он проходит `nimble_training/contract.py`. Штатная `validate_contract` Nimble @4edb070 отвергает и сам v3 (устаревший формат, см. REVIEW_BACKLOG), поэтому для чекпоинта действует та же наша проверка.
