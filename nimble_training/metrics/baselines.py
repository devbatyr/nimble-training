"""make baselines: baseline A (Nimble-v3 via server, predictions from the GPU server) and B (confidence rule) -> one report."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from nimble_training import REPO_ROOT
from nimble_training.data import passport as passport_mod
from nimble_training.data.pipeline import PipelineError, processed_dir, split_config_path, suffix
from nimble_training.metrics import baseline_b, report as report_md
from nimble_training.metrics.core import build_report, flags, honesty_check

SPLITS = ("valid", "test")
LABELS = {"A": "A: Nimble-v3 (сервер v0, 4 бита)", "B": "B: порог по confidence", "R": "контроль: случайная p"}
SEED = 20261021


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def to_metric_rows(rows, preds):
    out, missing = [], 0
    for r in rows:
        if r["id"] not in preds:
            missing += 1
            continue
        out.append({"p": preds[r["id"]], "reach": r["labels"]["reach_1r"], "econ": r["labels"]["econ_r"], "group": r["group_id"],
                    "ts": r["signal_ts"], "id": r["id"], "source": r["source"]})
    return out, missing


def find_predictions(ds_id, debug, model_version):
    root = REPO_ROOT / "data" / "predictions" / f"{ds_id}{suffix(debug)}"
    candidates = sorted(p for p in root.glob("*") if (p / "valid.jsonl").exists() and (p / "test.jsonl").exists()) if root.exists() else []
    if model_version:
        candidates = [p for p in candidates if p.name == model_version]
    if len(candidates) != 1:
        raise PipelineError(
            f"baseline A predictions not found for {ds_id}{suffix(debug)}"
            + (f" (model_version {model_version})" if model_version else "") + f" in {root}: found {[p.name for p in candidates]}.\n"
            "They are produced ON the GPU server by the running trading-nimble service (~2 h, never from voyager):\n"
            "  scripts/baseline_a.sh push && scripts/baseline_a.sh start     # then: scripts/baseline_a.sh status\n"
            "  scripts/baseline_a.sh fetch                                   # copies predictions back and verifies sha256")
    return candidates[0]


def run(dataset_path, debug=False, model_version=None, B=1000, out_reports=None, out_docs=None, processed_root=None, predictions_root=None):
    sha = passport_mod.sha256_file(dataset_path)
    ds_id = passport_mod.dataset_id(dataset_path, sha)
    pdir = processed_dir(ds_id, debug, processed_root)
    if not all((pdir / f"{s}.jsonl").exists() for s in ("train", "valid", "test")):
        print(f"splits not found in {pdir}: running `make data` first", file=sys.stderr, flush=True)
        subprocess.run(["make", "data", f"DATASET={dataset_path}"] + (["DEBUG=1"] if debug else []), cwd=REPO_ROOT, check=True)
    train, valid, test = (read_jsonl(pdir / f"{s}.jsonl") for s in ("train", "valid", "test"))
    split_rows = {"valid": valid, "test": test}
    config_name = str(split_config_path(ds_id, debug).relative_to(REPO_ROOT))
    econ_kind = train[0]["labels"]["econ_kind"]

    # baseline B: fitted on train only
    mapping = baseline_b.fit(train)
    sources = baseline_b.decision_sources(train + valid + test)
    preds = {"B": {s: baseline_b.apply(mapping, split_rows[s]) for s in SPLITS}}
    # baseline A: predictions computed by the server on the GPU machine
    pred_dir = find_predictions(ds_id, debug, model_version) if predictions_root is None else predictions_root
    a_version = pred_dir.name
    preds["A"] = {s: {r["id"]: r["p"] for r in read_jsonl(pred_dir / f"{s}.jsonl")} for s in SPLITS}
    versions = {r["model_version"] for s in SPLITS for r in read_jsonl(pred_dir / f"{s}.jsonl")}
    if versions != {a_version}:
        raise PipelineError(f"predictions contain model_versions {sorted(versions)} but the directory is {a_version}")
    run_info = json.loads((pred_dir / "run_info.json").read_text()) if (pred_dir / "run_info.json").exists() else None
    # random control (honesty check): uniform p, fixed seed
    preds["R"] = {s: {r["id"]: float(x) for r, x in zip(split_rows[s], np.random.default_rng(SEED + i).random(len(split_rows[s])))}
                  for i, s in enumerate(SPLITS)}

    reports = {k: {} for k in preds}
    for k in preds:
        for s in SPLITS:
            rows, missing = to_metric_rows(split_rows[s], preds[k][s])
            if not rows:
                raise PipelineError(f"model {k}: no split rows have a prediction in {s}")
            label = {"A": f"Nimble-v3 через trading-nimble:v0, model_version {a_version}", "B": "правило по decision.confidence, калибровка на train",
                     "R": "равномерная случайная p (seed %d)" % (SEED + SPLITS.index(s))}[k]
            reports[k][s] = build_report(rows, {"dataset_id": ds_id + suffix(debug), "split": s, "debug": debug, "econ_field": econ_kind,
                                                "model_key": k, "model_label": label, "split_config": config_name,
                                                "rows_without_prediction": missing}, B=B, seed=SEED)
    honesty = {s: honesty_check(reports["R"][s]) for s in SPLITS}
    b_flags = {s: flags(reports["B"][s]) for s in SPLITS}

    result = {"debug": debug, "readiness": "none" if debug else passport_mod.readiness_of(dataset_path), "decision_sources": sources, "dataset_id": ds_id + suffix(debug), "split_config": config_name, "econ_field": econ_kind,
              "baseline_a": {"model_version": a_version, "run_info": run_info},
              "baseline_b": {"mapping_file": f"reports/phase3/baseline_b_mapping-{ds_id}{suffix(debug)}.json", "method": mapping["method"],
                             "unexpectedly_works": b_flags},
              "honesty_check_random_p": honesty, "models": reports}
    rdir, ddir = out_reports or REPO_ROOT / "reports" / "phase3", out_docs or REPO_ROOT / "docs" / "baselines"
    rdir.mkdir(parents=True, exist_ok=True)
    ddir.mkdir(parents=True, exist_ok=True)
    name = f"{ds_id}{suffix(debug)}"
    (rdir / f"baseline_b_mapping-{name}.json").write_text(json.dumps(mapping, indent=1) + "\n")
    (rdir / f"baselines-{name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    (ddir / f"baselines-{name}.md").write_text("\n".join(markdown(result, mapping)) + "\n")
    print(f"wrote {rdir / ('baselines-' + name + '.json')} and {ddir / ('baselines-' + name + '.md')}", file=sys.stderr)
    return result


def markdown(result, mapping):
    out = []
    if result["debug"]:
        out += [report_md.BANNER_DEBUG, ""]
    elif result.get("readiness") == "none":
        out += [report_md.BANNER_NO_READINESS, ""]
    out += [f"# Бейзлайны A и B — `{result['dataset_id']}`", "",
            f"Конфиг сплита `{result['split_config']}`. Экономика: `{result['econ_field']}`. Интервалы — бутстреп по `group_id` "
            f"(B = {result['models']['A']['valid']['header']['bootstrap']['B']}, seed {result['models']['A']['valid']['header']['bootstrap']['seed']}).", ""]
    info = result["baseline_a"]["run_info"]
    out += ["## Бейзлайн A", "", f"Исходный Nimble-v3 через работающий сервер `trading-nimble:v0`, `model_version` **{result['baseline_a']['model_version']}** (4 бита, T = 1.0, без калибровки)."]
    if info:
        sp = info.get("splits", {})
        out.append("Строки: " + ", ".join(f"{s}: {v['predictions']}/{v['rows_in_split']} (ошибок {v['failed_rows_logged']})" for s, v in sp.items()) +
                   (f"; время от первой до последней записи {info['wall_seconds_first_to_last_write'] / 3600:.2f} ч" if info.get("wall_seconds_first_to_last_write") else "") + ".")
        if info.get("recheck"):
            out.append("Детерминизм (повторный скоринг случайных `id`, p побитово): " + ", ".join(f"{s}: {v['bit_identical']}/{v['checked']}" for s, v in info["recheck"].items()) + ".")
    out += ["", "## Бейзлайн B", "", (f"В этом файле `decision.source` = {result['decision_sources']}: решения старой системы нет, поэтому B — **проверка честности**, а не «старая система». " if set(result.get("decision_sources", {})) == {"none"} else "Правило старой системы: ") +
            f"`decision.confidence` → вероятность `reach_1r = true`, монотонная калибровка, подобранная **только на train** ({mapping['method']}); "
            f"train: {mapping['n_train_rows']} строк без `null` после дедупа, confidence в [{mapping['confidence_range_in_train'][0]}, {mapping['confidence_range_in_train'][1]}], "
            f"блоков {len(mapping['blocks'])}; отображение — `{result['baseline_b']['mapping_file']}`."]
    flags = result["baseline_b"]["unexpectedly_works"]
    out += ["", "**Проверка B («ровная линия» ожидается):** " + "; ".join(
        f"{s}: " + ("⚠ " + ("AUC-интервал не содержит 0.5" if f["auc_interval_excludes_0.5"] else "") + (" " if f["auc_interval_excludes_0.5"] and f["rules_with_diff_to_all_excluding_zero_99"] else "") +
                   (f"экономика правил {f['rules_with_diff_to_all_excluding_zero_99']} отличается от «всех сигналов» (99 %)" if f["rules_with_diff_to_all_excluding_zero_99"] else "")
                   if f["auc_interval_excludes_0.5"] or f["rules_with_diff_to_all_excluding_zero_99"] else "ровная линия (AUC-интервал содержит 0.5, ни одно правило не отличается от «всех сигналов»)")
        for s, f in flags.items()), "", "## Проверка честности (случайная p)", ""]
    h = result["honesty_check_random_p"]
    out += [f"Случайные `p` в тех же окнах: " + "; ".join(f"{s}: " + ("**пройдена**" if v["passed"] else f"НЕ пройдена ({v})") for s, v in h.items()) +
            ". Критерий: 95 %-интервал AUC содержит 0.5, а парная разность «правило минус все сигналы» (бутстреп по группам, тот же ресэмплинг) при каждом пороге и в «верхних 20 %» имеет 99 %-интервал, содержащий 0.", ""]
    labels = {k: LABELS[k] for k in ("A", "B")}
    out += ["## Таблицы (A и B рядом)", ""]
    for s in SPLITS:
        out += report_md.split_section(s, {k: result["models"][k][s] for k in ("A", "B")}, labels)
    out += ["## Контроль: случайная p", ""]
    for s in SPLITS:
        out += report_md.split_section(s + " (случайная p)", {"R": result["models"]["R"][s]}, {"R": LABELS["R"]})
    return out
