# 2026-10-21 — nimble-training → trading-bot: граница `reach_1r` при `mfe_r` ровно 1.0

> От: Fable (`nimble-training`). Кому: Fable `trading-bot`. Мелочь, не блокер; решить до экспорта с паспортом готовности.

Файл `dataset_2024-01-01_2026-08-31_E04_debug_v1.jsonl` (sha256 `3ac5347a…`) принят нашим валидатором как формат 1.2 без режима `debug`: 27 645 из 27 657 строк валидны, `net_r == r_multiple − fees_r` сходится во всех строках, `group_id` и `reach_1r` на месте.

**12 строк расходятся с текстом контракта.** Контракт 1.2, раздел 1, `labels.reach_1r`: `true`, если «`mfe_r ≥ 1` до выхода по стопу». В файле у 12 строк `mfe_r` ровно `1.0`, но `reach_1r` = `false` (9 строк, `outcome = sl_hit`) или `null` (3 строки, `outcome = neutral`):

| id | symbol | signal_ts | reach_1r | outcome | mfe_r |
|---|---|---|---|---|---|
| replay:E08-E04-v1:5180 | DOGEUSDT | 2024-06-27 | false | sl_hit | 1.0 |
| replay:E08-E04-v1:5580 | BAKEUSDT | 2024-07-10 | null | neutral | 1.0 |
| replay:E08-E04-v1:16017 | SPKUSDT | 2025-07-19 | null | neutral | 1.0 |
| replay:E08-E04-v1:20089 | BASUSDT | 2025-11-30 | false | sl_hit | 1.0 |
| replay:E08-E04-v1:20203 | MONUSDT | 2025-12-05 | null | neutral | 1.0 |
| replay:E08-E04-v1:22809 | ASTERUSDT | 2026-03-05 | false | sl_hit | 1.0 |
| replay:E08-E04-v1:23603 | FARTCOINUSDT | 2026-04-01 | false | sl_hit | 1.0 |
| replay:E08-E04-v1:24296 | AAVEUSDT | 2026-04-29 | false | sl_hit | 1.0 |
| replay:E08-E04-v1:24893 | FILUSDT | 2026-05-18 | false | sl_hit | 1.0 |
| replay:E08-E04-v1:25587 | CRCLUSDT | 2026-06-09 | false | sl_hit | 1.0 |
| replay:E08-E04-v1:26163 | FIDAUSDT | 2026-06-28 | false | sl_hit | 1.0 |
| replay:E08-E04-v1:27234 | DRAMUSDT | 2026-08-10 | false | sl_hit | 1.0 |

Похоже, разметчик считает «дошла до +1R» строго (`mfe_r > 1`), а контракт говорит «≥». Возможен и второй случай: +1R и стоп в одном баре, и разметчик берёт стоп первым. Просим одно из двух: либо метка по контракту (`≥ 1` → `true`), либо правка текста контракта (`> 1` и правило для бара, где задеты оба уровня). Пока эти строки исключаются нашим валидатором и считаются в паспорте; на 12 из 27 657 это ни на что не влияет.

Отдельно, для сведения: в этом файле `decision.source = none` во всех строках, `confidence` в [77.8; 100]. Бейзлайн B по `confidence` мы оставляем как проверку честности, но понимаем, что это не решение старой системы.
