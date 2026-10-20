# Данные: что считает пайплайн

Команда: `make data DATASET=data/incoming/<file>.jsonl [DEBUG=1]` (код — `nimble_training/data/`, однопоточный). Выходы — `data/processed/<dataset_id>[-debug]/` (не в git),
паспорт — `reports/phase2/passport-<dataset_id>[-debug].json` и `docs/data/passport-….md`, конфиг сплита — `configs/splits/<dataset_id>[-debug].yaml` (в git).
`dataset_id` = имя файла без `.jsonl` + `-` + первые 12 hex sha256. Хеш сверяется с `<file>.manifest.json`; несовпадение — ошибка.

## Валидация (`validate.py`, контракт 1.2, раздел 1)

Строка с любой ошибкой **не чинится**, а исключается; в отчёт идёт код, число и до 5 `id`. Коды: `json_invalid`, `not_object`, `missing_field`, `bad_type`, `schema_version` (≠ `card_v1`),
`source`, `duplicate_id`, `signal_ts` (только ISO-8601 с `Z`), `horizon` (≤ 0), `group_id` (≠ `symbol:дата UTC`), `question_missing` / `question_type` / `question_text` (вопрос `reach_1r`, тип `noul`, текст дословно из контракта),
`reach_true_mfe` (`true`, но `mfe_r < 1`), `reach_false_outcome` / `reach_false_mfe` (`false` ⇒ `outcome=sl_hit` и `mfe_r < 1`), `reach_null_outcome` / `reach_null_mfe` (`null` ⇒ `outcome=neutral` и `mfe_r < 1`),
`tp_hit_outcome` (`tp_hit` ⇔ `outcome=tp_hit`), `net_r` (≠ `r_multiple − fees_r` с допуском, по умолчанию 1e-6; максимум фактического отклонения — в паспорте), `context_empty`, `news_present`,
`card_unparsable` (в карточке не найдена строка `Entry …, stop-loss …, take-profit …` — нужна дедупу). Доля исключённых строк выше порога (`--max-error-rate`, по умолчанию 1 %) — команда падает.

**`--debug` и формат 1.0.** Файл 1.0 (нет `group_id`, `labels.reach_1r/fees_r/net_r`) без `--debug` отвергается. С `--debug`: `group_id` = `symbol:дата UTC`; `reach_1r` = `true` при `mfe_r ≥ 1`, иначе `false` при `outcome=sl_hit`, иначе `null`
(помечено `derived`); вместо `net_r` в отчётах `r_multiple` с пометкой `gross_no_fees`; вопрос берётся из константы контракта (`nimble_training/noul.py`). Все выходы получают `debug: true` и суффикс `-debug`.
Выведенные поля проходят те же проверки (так найдены 4 строки с `outcome=tp_hit` при `mfe_r=0`). Отладочный файл годится для проверки механики, не для выводов о качестве и не для обучения в облаке.

## Сплит (`splits.py`, `configs/splits/…yaml`)

Границы — даты-полночи UTC `train_end`, `valid_end`: train `ts < train_end`, valid `train_end ≤ ts < valid_end`, test `ts ≥ valid_end`. Предложение — доля **времени** 70/15/15, округление вниз до полуночи (`make data` пишет конфиг,
если его нет; существующий не перезаписывается, конфиг чужого файла — отказ). Так как `group_id` = символ + сутки UTC, ни одна группа не рвётся. Время и группы проверяются при каждом запуске (исключение) и тестами.
**Purge:** строка train с `signal_ts + horizon_hours > train_end` исключается (её метка видит цены окна valid); то же для valid относительно `valid_end`. На replay (04–13 UTC, горизонт 4 ч) не убирает ничего.
`live` идёт в сплит по времени как все (в паспорте — отдельной строкой). Рандома нет: два запуска дают побайтно одинаковые файлы.

## Дедуп (`dedup`)

Внутри каждого сплита отдельно, не глядя на метки. Дубль: тот же `symbol`, `direction` и одинаковые `entry`/`stop-loss`/`take-profit` (читаются из строки карточки регуляркой, карточку не меняем), `signal_ts` не позже чем через
`dedup_window_minutes` (60, включительно) после **последней оставленной** строки. Цепочки: окно считается от самой ранней оставленной строки, а не от предыдущего дубля. В паспорт — сколько ушло, и для информации — сколько ушло бы без сравнения цен.

## `null` и веса

`reach_1r = null` остаётся в сплитах (`train.jsonl`/`valid.jsonl`/`test.jsonl`, с флагом), но примеров из них в `exclude` (по умолчанию) нет; в отчётах — отдельной строкой. Опция `null_policy: as_false` + `null_weight` — для эксперимента.
`outcome = neutral` с `reach_1r = true` — обычный положительный пример. Веса классов — `N / (2·n_класса)` **только по train** после дедупа и исключения `null`; записаны в паспорт и в `weight` примеров (для valid/test — те же веса из train).

## Примеры (`prompts.py`, `examples.py`)

`examples-<split>.jsonl`: `input_ids` и `candidate_ids` (коды `A`=false, `B`=true), `label_index`, `weight`, `prompt_tokens`. Вход модели — только `context` как есть + вопрос `reach_1r` (маппинг `noul` → схема Nimble — `nimble_training/noul.py`,
тот же код, что в сервере; промпт совпадает с серверным бит-в-бит, тест). `decision.*` и `labels.*` во вход не попадают (тест с маркерами). Лимит промпта 2048 токенов (в `schema_config.json` v3 нет `max_length`; 2048 — дефолт README Nimble и длина обучения);
карточка длиннее отвергается и считается, не обрезается. Токенизатор — Qwen3.5 той же пиновой ревизии: на voyager `make tokenizer` (только файлы токенизатора, без весов).

## Как подать новый файл

Положить `dataset_*.jsonl` и `.manifest.json` в `data/incoming/` → `make data DATASET=data/incoming/<file>.jsonl` → проверить паспорт и конфиг сплита (границы при необходимости поправить руками — это даты) → повторить `make data`.
