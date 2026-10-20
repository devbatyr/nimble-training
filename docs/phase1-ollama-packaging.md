# Фаза 1 — упаковка адаптера v3 в Ollama: вердикт

Дата: 2026-10-20. Ollama 0.40.4, llama.cpp для конвертации — коммит `ead9f3205848f81ca079b4e760b76a01a6359f4b` (`configs/llamacpp.yaml`, отдельное окружение `models/tools/venv-convert`, torch 2.11.0+cpu,
transformers 4.57.6; в основной `uv.lock` не входит).

## Вердикт: **да, с оговоркой по точности**

Путь открыт: наша собственная сборка Q8_0 из того же адаптера v3 загружается в Ollama и отвечает через `/v1/systemone` так же, как штатный `nimble-v3:9b`: тот же формат ответа, то же число токенов промпта,
тот же размер и VRAM, та же латентность, ответы детерминированы. Вероятности **не совпадают бит-в-бит**: на 61 входе (карточка контракта + 60 реальных контекстов, debug) mean |Δnoul| = 0.0049, median 0.0046,
p95 0.0124, **max 0.0217**, corr 0.998, средний знак разницы −0.0006 (смещения нет). Критерий задания «max |Δnoul| ≤ 0.01» выполнен не полностью: выше 0.01 — 10 из 61 входов.
Для сравнения, расхождение нашего 4-битного сервера с тем же штатным Q8_0 — mean 0.054, max 0.19 (`docs/phase1-latency.md`): ошибка упаковки примерно в 10 раз меньше ошибки 4-бит.

| Что | `nimble-v3:9b` (штатный) | `trading-nimble-exp:v0-q8` (наш) |
|---|---|---|
| `usage.input_tokens` на 61 входе | совпадает на всех | совпадает на всех |
| `noul` на карточке контракта (`reach_1r`) | 0.87248 | 0.87382 |
| размер / в VRAM (`/api/ps`, `num_ctx 32768`) | 11.72 GB / 10.27 GB | 11.72 GB / 10.27 GB |
| латентность p50 / max, 60 запросов, локально | 0.385 / 0.405 с | 0.388 / 0.411 с |
| 5 повторов карточки контракта идентичны | да | да |

Сырые данные: `reports/phase1/ollama_packaging.json`. Метаданные штатного GGUF: `reports/phase1/gguf_official_metadata.txt`.

## Что показал осмотр штатного GGUF (только чтение)

Блоб `sha256-9386bcbb…`: GGUF v3, 427 тензоров (Q8_0 × 250, F32 × 177), архитектура `qwen35`, 32 слоя, `context_length 32768`, **без vision-тензоров и без MTP-слоя**, `general.name = 'Adapter'`.
Специфичное для `decision` — три ключа метаданных (мы их скопировали; работает ли без них — не проверялось):
`qwen35.decision.type = 'nimble'`, `tokenizer.chat_template.systemone` (jinja-шаблон промпта Nimble) и `tokenizer.chat_templates = ['systemone']`. Modelfile: `TEMPLATE {{ .Prompt }}`, `CAPABILITY decision`, `PARAMETER num_ctx 32768`, лицензия CC BY-NC 4.0.

## Что получилось и что нет

1. **Путь A (`ollama create … --quantize q8_0` из safetensors) — не работает.** `unsupported --quantize "q8_0": supported types are int4, int8, nvfp4, mxfp4, mxfp8`; без `--quantize` импорт safetensors идёт через MLX-рантайм:
   `Error: MLX runtime is not available: failed to load MLX dynamic library`. На Linux/CUDA в Ollama 0.40.4 safetensors не импортируется.
2. **Путь B работает:** слитый bf16-чекпоинт (`models/merged-v3-bf16`, слияние на CPU по README Nimble) → `convert_hf_to_gguf.py --outtype q8_0` (427 тензоров, 9.5 GB) → `scripts/gguf_add_decision_metadata.py` → `scripts/ollama_pack.sh`.
   Одной конвертации недостаточно: стандартный конвертер не пишет ключи `decision`, и текущий llama.cpp добавляет MTP-слой (`block_count 33`, `nextn_predict_layers 1`, массив `recurrent_layers` длиной 33) — Ollama отвечает
   `key qwen35.attention.recurrent_layers has wrong array length; expected 32, got 33`. Скрипт копирует из штатного GGUF три ключа `decision`, лицензию и `base_model`, возвращает `block_count 32`, `context_length 32768`,
   режет `recurrent_layers` до 32, убирает `nextn_predict_layers` и `tokenizer.ggml.normalizer.nfc`. После этого метаданные идентичны штатным (кроме `general.name`).
3. **Откуда остаточная разница.** Эмбеддинги и `output.weight` совпадают бит-в-бит; тензоры, затронутые LoRA, отличаются на 0.13 % RMS (`scripts/gguf_compare_tensors.py`) — это уровень округления bf16 при слиянии.
   Гипотеза «Bespoke сливал в fp32» проверена и **отвергнута**: слияние в fp32 (`scripts/merge_adapter_fp32.py`) + конвертация дали расхождение с официальными весами 0.49 % RMS, то есть хуже. Точный способ слияния Bespoke
   воспроизвести не удалось; остаточный 1-ulp-шум округления bf16 — наиболее вероятная причина, но не доказан.

## Что это значит

- Для дообученного адаптера v1 (Фаза 4–6) путь Ollama реален: слияние → GGUF Q8_0 → метаданные `decision` → `ollama create`. Калибровку (Фаза 5) нужно считать на той сборке, что уходит в бой, — отличие от bf16/штатной сборки порядка 0.005 это покрывает.
- В Ollama осталась одна экспериментальная модель — **`trading-nimble-exp:v0-q8`** (рабочая, 9.5 GB диска). Файлы GGUF и `models/tools/` — на сервере, не в git.
- Ограничение Ollama-пути (не упаковки): `systemone` не отдаёт `model_version` и нет `GET /v1/models/{name}/calibration` — это закрывается тонким нашим сервисом перед Ollama (решение за Opus/владельцем).

## Повтор

```sh
# на 192.168.1.20, из корня репозитория; токены/пины — configs/llamacpp.yaml
curl -sSL -o /tmp/llama.tgz https://codeload.github.com/ggml-org/llama.cpp/tar.gz/ead9f3205848f81ca079b4e760b76a01a6359f4b && mkdir -p models/tools/llama.cpp && tar xzf /tmp/llama.tgz -C models/tools/llama.cpp --strip-components=1
(cd models/tools && uv venv --python 3.12 venv-convert && cd llama.cpp && source ../venv-convert/bin/activate && uv pip install -r requirements/requirements-convert_hf_to_gguf.txt -e gguf-py)
models/tools/venv-convert/bin/python models/tools/llama.cpp/convert_hf_to_gguf.py models/merged-v3-bf16 --outtype q8_0 --outfile models/gguf/exp-v0-q8_0.gguf
models/tools/venv-convert/bin/python scripts/gguf_add_decision_metadata.py models/gguf/exp-v0-q8_0.gguf <официальный blob nimble-v3:9b> models/gguf/trading-nimble-exp-v0-q8_0.gguf
scripts/ollama_pack.sh models/gguf/trading-nimble-exp-v0-q8_0.gguf            # trading-nimble-exp:v0-q8
scripts/gpu_exclusive.sh --stop-server -- uv run python scripts/phase1_ollama_compare.py   # сравнение со штатным
```
