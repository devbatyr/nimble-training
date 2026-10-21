"""Markdown for the baselines report: models side by side per split."""

BANNER_DEBUG = ("# DEBUG — отладочный файл формата 1.0, выводов о качестве не делать\n\n"
                "Цифры ниже проверяют механику (метрики, бейзлайны, формат отчёта). Экономическое поле — `r_multiple` без комиссий (`gross_no_fees`).")


BANNER_NO_READINESS = ("# БЕЗ ПАСПОРТА ГОТОВНОСТИ — отладочный экспорт 1.2, выводов о качестве не делать\n\n"
                       "У файла нет паспорта готовности от trading-bot (принцип 11). Экономика — `net_r` (с комиссиями); цифры показывают механику и форму результатов, не качество.")


def ci(x, digits=3):
    if x is None or x["value"] is None:
        return "—"
    v = f"{x['value']:.{digits}f}"
    return v if not x["ci95"] else f"{v} [{x['ci95'][0]:.{digits}f}; {x['ci95'][1]:.{digits}f}]"


def header_line(h):
    return (f"окно {h['window'][0]} … {h['window'][1]}; строк {h['n_rows']} (без null {h['n_without_null']}, null {h['n_null']}), групп {h['n_groups']}, "
            f"источники {h['by_source']}; экономика `{h['econ_field']}`" + (" (**debug**, gross_no_fees)" if h.get("debug") else "") +
            f"; модель: {h['model_label']}" + (f"; без предсказания: {h['rows_without_prediction']}" if h.get("rows_without_prediction") else ""))


def split_section(name, reports, labels):
    """reports: {model_key: report} for this split; labels: {model_key: display name}."""
    keys = list(reports)
    out = [f"### {name}", ""]
    for k in keys:
        out.append(f"- **{labels[k]}** — {header_line(reports[k]['header'])}")
    out += ["", "**Экономика** (по всем строкам окна, включая `null`; среднее с 95 % интервалом бутстрепа по `group_id`):", ""]
    head = "| правило | " + " | ".join(f"{labels[k]}: прошло (доля) | групп | средний R [95 %] | сумма R | Δ к «всем» [99 %]" for k in keys) + " |"
    out += [head, "|---|" + "---|---|---|---|---|" * len(keys)]
    for i, rule in enumerate(reports[keys[0]]["economics"]):
        cells = []
        for k in keys:
            e = reports[k]["economics"][i]
            d = e.get("diff_vs_all")
            diff = "—" if not d or d["value"] is None else (f"{d['value']:+.3f}" + (f" [{d['ci99'][0]:+.3f}; {d['ci99'][1]:+.3f}]" if d["ci99"] else ""))
            cells.append(f"{e['passed']} ({e['share_of_all']:.1%}) | {e['groups']} | {ci(e['mean_r'])} | {e['sum_r']:.2f} | {diff}")
        out.append(f"| {rule['rule']} | " + " | ".join(cells) + " |")
    det = []
    for k in keys:
        d = next(e for e in reports[k]["economics"] if "top20_detail" in e)["top20_detail"]
        part = (f"{d['partially_included']} строк в граничной ничьей включены долей {d['boundary_fraction']:.3f}" if d["partially_included"]
                else "граница не попала в ничью")
        det.append(f"{labels[k]}: полностью {d['fully_included']}, {part} (вес ровно {d['included_weight']:.1f} = 20 %)")
    out += ["", "**Верхние 20 %** — ничьи на границе включаются дробно, одной долей, порядок по времени не используется: " + "; ".join(det)]
    out += ["", "**Строки `null`** (цена не дошла ни до +1R, ни до стопа): " + "; ".join(
        f"{labels[k]}: n {reports[k]['null_rows']['n']}, средний R {ci(reports[k]['null_rows']['mean_r'])}, прошли правила {reports[k]['null_rows']['passed_by_rule']}" for k in keys), ""]
    out += ["**Классификация** (строки без `null`):", "",
            "| метрика | " + " | ".join(labels[k] for k in keys) + " |", "|---|" + "---|" * len(keys)]
    for metric, title in (("accuracy_at_0.5", "accuracy при 0.5"), ("log_loss", "log loss"), ("brier", "Brier"), ("auc", "ROC-AUC")):
        out.append(f"| {title} | " + " | ".join(ci(reports[k]["classification"][metric]) for k in keys) + " |")
    out.append("| доля «да» в данных / средняя p | " + " | ".join(f"{reports[k]['classification']['base_rate_true']:.3f} / {reports[k]['classification']['mean_p']:.3f}" for k in keys) + " |")
    out += ["", "**Reliability** (10 корзин по p; n / средняя p / фактическая доля `reach_1r = true`):", "",
            "| корзина | " + " | ".join(labels[k] for k in keys) + " |", "|---|" + "---|" * len(keys)]
    for i in range(10):
        cells = []
        for k in keys:
            b = reports[k]["reliability"][i]
            cells.append(f"{b['n']} / {b['mean_p']:.3f} / {b['share_true']:.3f}" if b["n"] else "0")
        out.append(f"| {reports[keys[0]]['reliability'][i]['bin']} | " + " | ".join(cells) + " |")
    return out + [""]
