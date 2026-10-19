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

На voyager (без GPU и моделей): `PYTHONPATH=. uv run --no-project --with pytest pytest -m "not gpu and not models"`.
Маркеры: `gpu` — нужна карта, `models` — нужны скачанные веса.

Долгие запуски — в фоне, лог в `runs/`: `ssh arendator@192.168.1.20 'cd ~/workspace/repos/nimble-training && (nohup uv run python scripts/X.py > runs/X.log 2>&1 < /dev/null &)'`.

## GPU под обучение

```sh
scripts/gpu_exclusive.sh -- <команда>                   # проверка: если GPU занят (> 500 MiB) — отказ, код 3
scripts/gpu_exclusive.sh --stop-ollama -- <команда>     # остановить Ollama, выполнить, ВСЕГДА поднять обратно
```

Ollama недоступна ≈ 3 с на остановку/подъём. Лог — `runs/gpu_exclusive.log`.
