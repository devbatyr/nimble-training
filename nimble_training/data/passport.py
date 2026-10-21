"""Dataset passport: aggregates only. No row, no card text beyond digit-masked line templates and short fragments."""
import hashlib
import json
import re
import statistics
from collections import Counter
from datetime import timedelta
from pathlib import Path

DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
# Legit card words are removed before the outcome-like search, otherwise "take-profit"/"stop-loss" match everything.
LEGIT = re.compile(r"take-profit|stop-loss|risk/reward", re.I)
OUTCOME_PATTERNS = {
    "tp_hit|sl_hit": r"tp_hit|sl_hit", "outcome": r"outcome", "r_multiple|net_r|fees_r": r"r_multiple|net_r|fees_r|\bR\b multiple",
    "mfe|mae": r"\bmfe\b|\bmae\b|mfe_r|mae_r", "hit": r"\bhit\b|\bhits\b", "filled": r"\bfilled\b|\bfill\b",
    "closed": r"\bclosed\b|\bclose[sd]? (?:at|with)\b", "profit": r"\bprofit", "loss": r"\bloss\b|\blosses\b",
    "realized": r"\brealized\b|\brealised\b|\bpnl\b", "stopped": r"\bstopped\b|\bstop(?:ped)? out\b",
}
OUTCOME_RE = {name: re.compile(rx, re.I) for name, rx in OUTCOME_PATTERNS.items()}


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


READINESS_BANNER = "БЕЗ ПАСПОРТА ГОТОВНОСТИ — отладочный экспорт 1.2, выводов о качестве не делать"


def readiness_of(path):
    """'none' unless trading-bot's readiness passport sits next to the file (`<file>.readiness.json`). Not the same as `debug` (format 1.0)."""
    return "present" if Path(str(path) + ".readiness.json").exists() else "none"


def dataset_id(path, sha):
    return f"{Path(path).stem}-{sha[:12]}"


def manifest_check(path, sha):
    manifest = Path(str(path) + ".manifest.json")
    if not manifest.exists():
        return {"manifest": None, "sha256_matches_manifest": None}
    data = json.loads(manifest.read_text())
    return {"manifest": manifest.name, "manifest_sha256": data.get("sha256"), "sha256_matches_manifest": data.get("sha256") == sha,
            "manifest_rows": data.get("rows"), "manifest_contract": data.get("dataset_contract")}


def pct(values, ps=(0.5, 0.95)):
    v = sorted(values)
    out = {"min": v[0], "max": v[-1]}
    for p in ps:
        out[f"p{int(p * 100)}"] = v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
    return out


def share(counter, total):
    return {str(k): {"n": n, "share": round(n / total, 4)} for k, n in sorted(counter.items(), key=lambda kv: -kv[1])}


def repeats(rows, window_hours):
    """Share of rows that have an EARLIER row with the same key within the window (prices ignored). Rows sorted by ts."""
    out = {}
    for name, key in (("symbol_direction", lambda r: (r.symbol, r.direction)), ("symbol", lambda r: r.symbol)):
        last, hit = {}, 0
        for row in rows:
            k = key(row)
            if k in last and row.ts - last[k] <= timedelta(hours=window_hours):
                hit += 1
            last[k] = row.ts
        out[name] = {"rows_with_earlier_signal": hit, "share": round(hit / len(rows), 4)}
    return out


def card_template(line):
    """Digit-masked template of a card line; news lines keep only their timestamp prefix."""
    masked = re.sub(r"\d", "#", line)
    if masked.startswith("["):
        return masked.split("]", 1)[0] + "] <news text>"
    return masked[:120]


def observations(rows):
    dates, templates, session_dates = Counter(), Counter(), set()
    outcome_rows, outcome_total, outcome_examples = Counter(), Counter(), {name: [] for name in OUTCOME_RE}
    for row in rows:
        row_hits = set()
        for line in row.context.split("\n"):
            if DATE_RE.search(line) or TIME_RE.search(line):
                templates[card_template(line)] += 1
                for d in DATE_RE.findall(line):
                    dates[d] += 1
                    if line.startswith("Session:"):
                        session_dates.add(d)
            cleaned = LEGIT.sub(" ", line)
            for name, rx in OUTCOME_RE.items():
                found = list(rx.finditer(cleaned))
                if found:
                    row_hits.add(name)
                    outcome_total[name] += len(found)
                    if len(outcome_examples[name]) < 5:
                        m = found[0]
                        fragment = cleaned[max(0, m.start() - 30): m.end() + 30].strip()
                        outcome_examples[name].append(re.sub(r"\d", "#", fragment))
        for name in row_hits:
            outcome_rows[name] += 1
    return {
        "dates_and_times_in_card_text": {
            "line_templates": [{"template": t, "rows": n} for t, n in templates.most_common(12)],
            "distinct_dates_in_text": len(dates), "distinct_dates_in_session_line": len(session_dates),
            "note": "A card carries the calendar date/time of the signal (Session line, plus dated news lines in live rows); "
                    "a model can memorise replay days from them. Observation only: card_v1 is not changed.",
        },
        "outcome_like_strings_in_context": {
            "patterns": {name: {"rows": outcome_rows[name], "matches": outcome_total[name], "examples_masked": outcome_examples[name]}
                         for name in OUTCOME_RE},
            "rows_with_any": None,  # filled by caller-independent sum below
        },
    }


def build(rows, report, path, sha, lengths, limit, debug):
    total = len(rows)
    by_source = Counter(r.source for r in rows)
    reach = Counter(str(r.reach_1r).lower() if r.reach_1r is not None else "null" for r in rows)
    outcome = Counter(r.outcome for r in rows)
    groups = Counter(r.group_id for r in rows)
    symbols = Counter(r.symbol for r in rows)
    econ_kind = rows[0].econ_kind
    by_source_reach = {s: dict(Counter(str(r.reach_1r).lower() if r.reach_1r is not None else "null" for r in rows if r.source == s))
                       for s in by_source}
    tokens = [lengths[r.id] for r in rows]
    ds_id = dataset_id(path, sha)
    obs = observations(rows)
    obs["outcome_like_strings_in_context"]["rows_with_any"] = sum(
        1 for r in rows if any(rx.search(LEGIT.sub(" ", r.context)) for rx in OUTCOME_RE.values()))
    obs["repeats_prices_ignored"] = {"within_1h": repeats(rows, 1), "within_4h": repeats(rows, 4),
                                     "note": "share of rows having an earlier row of the same key within the window; trading-bot quotes 55 % within 4 h"}
    per_symbol = sorted(symbols.values())
    return {
        "debug": debug,
        "dataset_id": ds_id + ("-debug" if debug else ""),
        "dataset": {"file": Path(path).name, "sha256": sha, **manifest_check(path, sha), "format": report.format},
        "period": {"signal_ts_min": rows[0].ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "signal_ts_max": rows[-1].ts.strftime("%Y-%m-%dT%H:%M:%SZ")},
        "rows": {"in_file": report.rows_total, "valid": total, "excluded_by_validation": report.rows_with_errors,
                 "by_source": dict(by_source)},
        "labels": {"reach_1r": share(reach, total), "reach_1r_by_source": by_source_reach,
                   "reach_1r_origin": "derived (mfe_r >= 1 / sl_hit / null) - file has no reach_1r" if "reach_1r" in rows[0].derived else "from file",
                   "outcome": share(outcome, total)},
        "economics": {"field": econ_kind, "mean": round(statistics.fmean(r.econ_r for r in rows), 5),
                      "mean_fees_r": round(statistics.fmean(r.fees_r for r in rows), 5) if rows[0].fees_r is not None else None,
                      "note": "net_r = r_multiple - fees_r" if econ_kind == "net_r" else
                              "gross_no_fees: r_multiple WITHOUT fees (format 1.0 has no fees_r/net_r)"},
        "symbols": {"count": len(symbols), "top10": share(dict(symbols.most_common(10)), total),
                    "rows_per_symbol": {"min": per_symbol[0], "p50": statistics.median(per_symbol), "max": per_symbol[-1]}},
        "direction": share(Counter(r.direction for r in rows), total),
        "horizon_hours": share(Counter(r.horizon_hours for r in rows), total),
        "hours_utc": {f"{h:02d}": n for h, n in sorted(Counter(r.ts.hour for r in rows).items())},
        "groups": {"count": len(groups), "rows_per_group": {**pct(groups.values(), (0.5, 0.95))}},
        "prompt_tokens": {**pct(tokens), "limit": limit, "rows_over_limit": sum(1 for t in tokens if t > limit),
                          "what": "full prompt: card + question reach_1r + schema/system text, Qwen3.5 tokenizer, same code as training examples"},
        "news_present": {"share": round(sum(r.news_present for r in rows) / total, 4)},
        "validation": report.to_json(),
        "readiness": readiness_of(path),
        "decision_source": dict(Counter(str(r.decision.get("source")) for r in rows)),
        "observations": obs,
    }


def _table(d, head):
    lines = [f"| {head[0]} | {head[1]} | {head[2]} |", "|---|---|---|"]
    for k, v in d.items():
        lines.append(f"| {k} | {v['n']} | {v['share']:.1%} |")
    return "\n".join(lines)


def to_markdown(p):
    dbg = "> **DEBUG.** Отладочный файл формата 1.0: паспорт описывает механику и форму данных, не качество модели. Любые выводы о качестве по нему недопустимы.\n\n" if p["debug"] else ""
    v, o = p["validation"], p["observations"]
    if p.get("readiness") == "none" and not p["debug"]:
        dbg += f"> **{READINESS_BANNER}** (принцип 11): паспорта готовности от trading-bot у файла нет; цифры описывают форму данных.\n\n"
    out = [f"# Паспорт датасета `{p['dataset_id']}`" + (" (debug)" if p["debug"] else ""), "", dbg +
           f"Файл `{p['dataset']['file']}`, формат {p['dataset']['format']}, sha256 `{p['dataset']['sha256']}`; "
           f"совпадает с манифестом: {p['dataset'].get('sha256_matches_manifest')}. Период {p['period']['signal_ts_min']} … {p['period']['signal_ts_max']}.", "",
           f"**Строки:** в файле {p['rows']['in_file']}, валидных {p['rows']['valid']}, исключено валидацией {p['rows']['excluded_by_validation']}; по источнику {p['rows']['by_source']}.", "",
           f"## Метки\n\nПроисхождение `reach_1r`: {p['labels']['reach_1r_origin']}.\n", _table(p["labels"]["reach_1r"], ("reach_1r", "строк", "доля")), "",
           _table(p["labels"]["outcome"], ("outcome", "строк", "доля")), "",
           f"Экономика: поле `{p['economics']['field']}`, среднее {p['economics']['mean']}" +
           (f", средние комиссии {p['economics']['mean_fees_r']}" if p['economics']['mean_fees_r'] is not None else "") + f". {p['economics']['note']}.", "",
           f"## Состав\n\nСимволов {p['symbols']['count']}, строк на символ {p['symbols']['rows_per_symbol']}. Группы `group_id`: {p['groups']['count']}, строк на группу {p['groups']['rows_per_group']}.\n",
           _table(p["symbols"]["top10"], ("символ (топ-10)", "строк", "доля")), "",
           _table(p["direction"], ("направление", "строк", "доля")), "",
           f"Горизонты: {p['horizon_hours']}. Доля `news_present`: {p['news_present']['share']:.1%}. Часы UTC (строк): {p['hours_utc']}.", "",
           f"## Длина промпта (токены Qwen3.5)\n\nmin {p['prompt_tokens']['min']}, p50 {p['prompt_tokens']['p50']}, p95 {p['prompt_tokens']['p95']}, max {p['prompt_tokens']['max']}; "
           f"лимит {p['prompt_tokens']['limit']}, длиннее лимита: {p['prompt_tokens']['rows_over_limit']}. ({p['prompt_tokens']['what']}.)", "",
           "## Валидация\n", f"Ошибок по кодам: " + (", ".join(f"`{c}` × {e['count']} ({e['meaning']})" for c, e in v["errors"].items()) or "нет") +
           f". Выведено в debug: {v['derived_fields'] or '—'}. Макс. |net_r − (r_multiple − fees_r)|: {v['net_r_max_abs_deviation']}.", ""]
    for c, e in v["errors"].items():
        out += [f"Исключённые строки `{c}` ({e['count']}): " + ", ".join(f"`{i}`" for i in e["ids"]), ""]
    if p.get("decision_source"):
        out += [f"`decision.source` в валидных строках: {p['decision_source']} (`none`: решения старой системы нет, `confidence` в карточке-метаданных остаётся только для проверки честности — бейзлайн B).", ""]
    out += ["## Наблюдения для владельца (без выводов о качестве)", "",
            f"**Дата и время в тексте карточки.** {o['dates_and_times_in_card_text']['note']} Различных дат в тексте: {o['dates_and_times_in_card_text']['distinct_dates_in_text']}, "
            f"в строке `Session`: {o['dates_and_times_in_card_text']['distinct_dates_in_session_line']}. Шаблоны строк с датой/временем (цифры заменены на `#`):", ""]
    out += [f"- `{t['template']}` — {t['rows']} карточек" for t in o["dates_and_times_in_card_text"]["line_templates"]]
    s = o["outcome_like_strings_in_context"]
    out += ["", f"**Строки, похожие на исход сделки, в `context`** (слова take-profit/stop-loss/risk-reward исключены). Карточек хотя бы с одним совпадением: {s['rows_with_any']}.", "",
            "| шаблон | карточек | совпадений | примеры (цифры → #) |", "|---|---|---|---|"]
    out += [f"| `{n}` | {x['rows']} | {x['matches']} | {'; '.join(f'`{e}`' for e in x['examples_masked'][:3])} |" for n, x in s["patterns"].items()]
    r = o["repeats_prices_ignored"]
    out += ["", f"**Сигналы-повторы** (цены не сравниваются; доля строк, у которых есть более ранняя строка того же ключа в окне): "
            f"символ+направление — 1 ч {r['within_1h']['symbol_direction']['share']:.1%}, 4 ч {r['within_4h']['symbol_direction']['share']:.1%}; "
            f"только символ — 1 ч {r['within_1h']['symbol']['share']:.1%}, 4 ч {r['within_4h']['symbol']['share']:.1%} (trading-bot называет 55 % в пределах 4 ч).", ""]
    if "splits" in p:
        out += split_markdown(p["splits"])
    return "\n".join(out) + "\n"


def split_markdown(sp):
    out = ["## Разбиение (по времени, границы — полночь UTC, `group_id` не рвётся)", "",
           f"Конфиг `{sp['config']}`: train < {sp['train_end']} ≤ valid < {sp['valid_end']} ≤ test. Purge: {sp['purge']}; окно дедупа {sp['dedup_window_minutes']} мин; политика `null`: {sp['null_policy']}.", "",
           "| сплит | окно | строк в окне | purge | дедуп убрал | осталось | групп | reach_1r true/false/null | live | примеров | не вошло: null / слишком длинные |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in sp["splits"].items():
        out.append(f"| {name} | {s['first_ts']} … {s['last_ts']} | {s['rows_in_window']} | {s['purged']} | {s['dedup_dropped']} | {s['rows_kept']} | {s['groups']} | "
                   f"{s['reach_1r']['true']}/{s['reach_1r']['false']}/{s['reach_1r']['null']} | {s['by_source'].get('live', 0)} | {s['examples']['examples']} | "
                   f"{s['examples']['skipped_null']} / {s['examples']['rejected_too_long']} |")
    out += ["", "### Состав сплитов (после purge и дедупа)", "",
            "| сплит | доля `reach_1r = true` (без null) | средний `econ_r` | токены min / p50 / p95 / max | длиннее лимита | макс. `signal_ts + horizon` |", "|---|---|---|---|---|---|"]
    for name, s in sp["splits"].items():
        t = s.get("prompt_tokens") or {}
        out.append(f"| {name} | {s.get('share_true')} | {s.get('mean_econ_r')} | {t.get('min')} / {t.get('p50')} / {t.get('p95')} / {t.get('max')} | {t.get('over_limit')} | {s.get('max_label_end_ts')} |")
    out += ["", "По годам (строк / доля «да»): " + "; ".join(f"{name}: " + ", ".join(f"{y} — {v['rows']} / {v['share_true']}" for y, v in s.get("by_year", {}).items())
                                                          for name, s in sp["splits"].items()), ""]
    lc = sp.get("leak_checks")
    if lc:
        out += [f"Проверки утечек: пересечение `group_id` между сплитами {lc['group_id_shared_between_splits']}; конец окна меток (`signal_ts + horizon`) не позже начала следующего сплита: {lc['max_label_end_before_next_split_start']}. "
                "Purge берёт `horizon_hours` самой строки.", ""]
    out += ["", "Дедуп для информации: если бы правило было «тот же символ и направление в пределах окна, без сравнения цен», ушло бы: " +
            ", ".join(f"{n} {s['dedup_dropped_without_prices']}" for n, s in sp["splits"].items()) + ".", "",
            f"Веса классов (только train, после дедупа и исключения null): {sp['class_weights']}.", ""]
    return out
