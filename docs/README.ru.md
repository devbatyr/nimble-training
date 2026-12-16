# nimble-training

Дообучение Bespoke-Nimble-9B-v3 на датасете торговых сетапов из проекта `trading-bot`; результат — сервер модели `trading-nimble:vN` по контракту `docs/dataset-contract.md`.

Начать: `CLAUDE.md`, затем `BRIEF.md`. Процесс — `docs/WORKFLOW.md`. План — `ROADMAP.md`. Измерения Фазы 0 — `docs/phase0-measurements.md`, версии — `docs/environment.md`.

## Машины

| Машина | Роль | Пользователь, путь |
|---|---|---|
| `192.168.1.21` (voyager, без GPU, 24/7) | репозиторий, сессии Claude, коммиты и push, подготовка данных | `arendator`, `~/workspace/repos/nimble-training` |
| `192.168.1.20` (anatolyi, RTX 3060 12 GB, 30 GiB RAM) | GPU: Ollama, скоринг, обучение (дымовое). Только `git pull --ff-only` и запуск; коммитов не делать | `arendator`, `~/workspace/repos/nimble-training` |

voyager → сервер: `ssh arendator@192.168.1.20` без пароля. На сервере без пароля работают ровно `sudo -n systemctl stop|start|restart|status ollama`.
Веса и кеши — только на сервере (`models/`, не в git).

## Окружение (на сервере)

Рабочая ветка — `main` (ветка по умолчанию на GitHub пока `master`, она старая): новый клон — `git clone -b main git@github.com:devbatyr/nimble-training.git`.

```sh
ssh arendator@192.168.1.20
cd ~/workspace/repos/nimble-training && git pull --ff-only
make setup                         # submodule + uv sync --frozen + проверка GPU/bf16/fla/causal_conv1d/bitsandbytes
uv run python scripts/download_models.py   # веса с зафиксированными ревизиями (configs/models.yaml), повтор ничего не качает
```

Если на сервере остались сгенерированные файлы, мешающие `git pull` (например `reports/phase0/*.json`) — удалить их, а не коммитить с сервера.

## Измерения и тесты

```sh
uv run python scripts/phase0_probe.py --variant default     # 4-бит: VRAM, время, детерминизм → reports/phase0/probe_default.json
uv run pytest                                               # полный набор (нужны GPU и модели)
```

На voyager (без GPU и моделей, лёгко, без `uv sync`): `PYTHONPATH=. uv run --no-project --with pytest --with fastapi --with httpx --with pyyaml --with "uvicorn[standard]" pytest -q -m "not gpu and not models"`.
Маркеры: `gpu` — нужна карта, `models` — нужны скачанные веса.

Долгие запуски — в фоне, лог в `runs/`: `ssh arendator@192.168.1.20 'cd ~/workspace/repos/nimble-training && (nohup uv run python scripts/X.py > runs/X.log 2>&1 < /dev/null &)'`.

## GPU под обучение

```sh
scripts/gpu_exclusive.sh -- <команда>                   # проверка: если GPU занят (> 500 MiB) — отказ, код 3
scripts/gpu_exclusive.sh --stop-ollama -- <команда>     # остановить Ollama, выполнить, ВСЕГДА поднять обратно
```

Флаг `--stop-server` останавливает и затем гарантированно поднимает наш сервис `trading-nimble` (user-сервис, без sudo; ждёт `/health` = 200, ≈ 25 с на загрузку и прогрев).
Можно вместе: `scripts/gpu_exclusive.sh --stop-ollama --stop-server -- <команда>` (порядок возврата: Ollama, потом наш сервер).
Ollama недоступна ≈ 3–5 с, наш сервер ≈ 25 с. Лог — `runs/gpu_exclusive.log`.

## Сервер модели `trading-nimble:v0` (Фаза 1)

`POST http://192.168.1.20:8765/v1/systemone` по разделу 2 контракта 1.2; доступен с voyager (проверено с хоста). Модель — исходный Nimble-v3, 4 бита, без калибровки.
Конфиг — `configs/server.yaml`, калибровка — `calibration/trading-nimble-v0.json`. Один процесс, запросы к GPU строго по очереди.

```sh
curl -s http://192.168.1.20:8765/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "trading-nimble:v0",
  "state": "<текст карточки card_v1>",
  "questions": {"reach_1r": {"type": "noul", "instructions": "Дойдёт ли цена до +1R (один размер стопа в сторону прибыли) раньше, чем до stop-loss, в течение горизонта сигнала?"}}
}'
# {"model":"trading-nimble:v0","model_version":"v0-nimble3-8e927b9-calc904165e","answers":{"reach_1r":{"type":"noul","noul":0.834}},"usage":{"input_tokens":754}}
curl -s http://192.168.1.20:8765/health                              # 200 только когда модель загружена и прогрета, иначе 503
curl -s http://192.168.1.20:8765/v1/models/trading-nimble:v0/calibration
```

Ошибки: 404 — чужое имя модели; 400 — пустой `state`/`questions`, тип вопроса не `noul` (в v0 только `noul`), текст > 64 KiB; 413 — промпт длиннее `max_input_tokens` (4096), ничего не обрезается; 503 — модель ещё грузится.
`model_version` = `<префикс>-nimble3-<7 hex ревизии адаптера>-cal<8 hex sha256 файла калибровки без самого поля model_version>`; при правке калибровки версия меняется, сервер не стартует с устаревшей:
`python -m nimble_training.server.calibration calibration/trading-nimble-v0.json v0` пересчитывает поле.

Сервис (на 192.168.1.20, user-сервис systemd, шаблон `deploy/trading-nimble.service`):

```sh
make install-service                       # копирует юнит, enable, restart (после make setup)
systemctl --user status|restart|stop|start trading-nimble
journalctl --user -u trading-nimble -f     # логи
```

После перезагрузки сервера сервис стартует сам только при включённом linger: `sudo loginctl enable-linger arendator` (команда владельца; сейчас `Linger=no`).
Сервис держит ≈ 9.6 GB VRAM постоянно (свободно ≈ 2.6 GB из 12) — модели Ollama размером 8–9 GB (qwen3:14b, gemma4:12b и др.) рядом с ним на GPU не поместятся.
Результаты замеров — `docs/phase1-latency.md`, упаковка в Ollama — `docs/phase1-ollama-packaging.md`.

## Данные (Фаза 2)

Пайплайн `файл → валидация → паспорт → сплиты по времени (без разрыва `group_id`) → дедуп → обучающие примеры` работает на voyager без GPU и без весов (только токенизатор):

```sh
make tokenizer                                                       # один раз: файлы токенизатора Qwen3.5 в models/tokenizer/
make data DATASET=data/incoming/<file>.jsonl                          # обучающий файл формата 1.2
make data DATASET=data/incoming/dataset_2026-01-01_2026-10-19_v1.jsonl DEBUG=1   # отладочный файл формата 1.0
make data-test                                                        # тесты пайплайна
```

Файл формата 1.0 принимается только с `DEBUG=1` (`--debug`): недостающие `group_id`/`reach_1r` выводятся, все выходы и паспорт помечены `debug` и суффиксом `-debug`, выводов о качестве по ним делать нельзя.
Выходы: `data/processed/<dataset_id>[-debug]/{train,valid,test}.jsonl` и `examples-*.jsonl` (не в git); паспорт — `docs/data/passport-*.md` и `reports/phase2/`; конфиг сплита — `configs/splits/`. Правила — `docs/data/README.md`.

## Бейзлайны и метрики (Фаза 3)

```sh
scripts/baseline_a.sh push && scripts/baseline_a.sh start   # бейзлайн A: скоринг valid/test через сервер, НА GPU-сервере (≈2 ч; status — прогресс)
scripts/baseline_a.sh fetch                                  # забрать предсказания на voyager (перепроверка 50 id, sha256)
make baselines DATASET=data/incoming/<file>.jsonl [DEBUG=1]  # B + отчёт A и B: docs/baselines/baselines-<dataset_id>[-debug].md
# без make (его нет на voyager): PYTHONPATH=. OMP_NUM_THREADS=1 uv run --no-project --with numpy --with pyyaml python -m nimble_training.metrics baselines data/incoming/<file>.jsonl [--debug]
make metrics-test                                            # тесты метрик и бейзлайнов
```

Что считается, правила порогов, «верхних 20 %», бутстрепа и `null` — `docs/baselines/README.md`. Отчёт по отладочному файлу помечен DEBUG, выводов о качестве по нему нет.
