"""validate -> passport -> split config -> splits (purge, dedup) -> examples. Deterministic and single-threaded."""
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import yaml

from nimble_training import REPO_ROOT
from nimble_training.data import passport as passport_mod
from nimble_training.data import splits as sp
from nimble_training.data.examples import build_examples
from nimble_training.data.validate import load_and_validate

DEFAULTS = {"purge": True, "dedup_window_minutes": 60, "null_policy": "exclude", "null_weight": 0.5,
            "max_prompt_tokens": 2048, "seed": None}  # seed: nothing here is random


class PipelineError(Exception):
    pass


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def load_dataset(path, debug=False, max_error_rate=0.01, tol=1e-6):
    """Hash + validate. Raises PipelineError when the error rate exceeds the threshold."""
    path = Path(path)
    sha = passport_mod.sha256_file(path)
    check = passport_mod.manifest_check(path, sha)
    if check["sha256_matches_manifest"] is False:
        raise PipelineError(f"sha256 of {path.name} ({sha[:12]}…) does not match its manifest ({str(check['manifest_sha256'])[:12]}…)")
    rows, report = load_and_validate(path, debug=debug, tol=tol)
    if report.rows_total == 0 or not rows:
        raise PipelineError("no valid rows")
    rate = report.rows_with_errors / report.rows_total
    if rate > max_error_rate:
        raise PipelineError(f"{report.rows_with_errors} of {report.rows_total} rows ({rate:.1%}) failed validation, above the allowed "
                            f"{max_error_rate:.1%}: {', '.join(f'{c}×{e['count']}' for c, e in report.errors.items())}")
    return rows, report, sha


def suffix(debug):
    return "-debug" if debug else ""


def split_config_path(ds_id, debug):
    return REPO_ROOT / "configs" / "splits" / f"{ds_id}{suffix(debug)}.yaml"


def propose_split_config(rows, ds_id, sha, debug, overwrite=False, train_frac=0.70, valid_frac=0.15, path=None):
    """Write configs/splits/<dataset_id>[-debug].yaml with boundaries = share of the TIME span floored to UTC midnight."""
    path = Path(path) if path else split_config_path(ds_id, debug)
    if path.exists() and not overwrite:
        return path
    train_end, valid_end = sp.propose_boundaries(rows, train_frac, valid_frac)
    config = {"dataset_id": ds_id, "sha256": sha, "debug": debug, "train_end": train_end.isoformat(), "valid_end": valid_end.isoformat(),
              **DEFAULTS, "proposed_from": {"period": [rows[0].ts.strftime("%Y-%m-%dT%H:%M:%SZ"), rows[-1].ts.strftime("%Y-%m-%dT%H:%M:%SZ")],
                                            "train_frac": train_frac, "valid_frac": valid_frac, "rule": "share of time span, floored to UTC midnight"}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Split config: boundaries are UTC-midnight dates. train: ts < train_end; valid: train_end <= ts < valid_end; test: ts >= valid_end.\n"
                    + yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    return path


def load_split_config(path, ds_id, sha):
    config = yaml.safe_load(Path(path).read_text())
    if config["sha256"] != sha or config["dataset_id"] != ds_id:
        raise PipelineError(f"{path} belongs to another file (dataset_id/sha256 mismatch); propose a new split config")
    config = {**DEFAULTS, **config}
    config["train_end"] = date.fromisoformat(str(config["train_end"]))
    config["valid_end"] = date.fromisoformat(str(config["valid_end"]))
    if config["null_policy"] not in ("exclude", "as_false"):
        raise PipelineError("null_policy must be exclude or as_false")
    return config


def make_splits(rows, config):
    """purge -> dedup per split. Returns {name: {"rows", "in_window", "purged", "dropped", "dropped_no_prices"}}."""
    assigned, purged = sp.assign(rows, config["train_end"], config["valid_end"], config["purge"])
    parts = {}
    for name in sp.SPLITS:
        kept, dropped = sp.dedup(assigned[name], config["dedup_window_minutes"])
        _, dropped_np = sp.dedup_symbol_direction_only(assigned[name], config["dedup_window_minutes"])
        parts[name] = {"rows": kept, "in_window": len(assigned[name]) + len(purged[name]), "purged": len(purged[name]),
                       "dropped": len(dropped), "dropped_no_prices": len(dropped_np)}
    verify_splits(parts)
    return parts


def verify_splits(parts):
    """Hard checks at run time (tests check them independently): time order and no group in two splits."""
    ts = {n: (min(r.ts for r in p["rows"]), max(r.ts for r in p["rows"])) for n, p in parts.items() if p["rows"]}
    order = [n for n in sp.SPLITS if n in ts]
    for a, b in zip(order, order[1:]):
        if ts[b][0] < ts[a][1]:
            raise PipelineError(f"split {b} starts before split {a} ends")
    seen = {}
    for name, p in parts.items():
        for g in {r.group_id for r in p["rows"]}:
            if seen.setdefault(g, name) != name:
                raise PipelineError(f"group_id {g} appears in {seen[g]} and {name}")


def write_jsonl(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


def processed_dir(ds_id, debug, root=None):
    return (root or REPO_ROOT / "data" / "processed") / f"{ds_id}{suffix(debug)}"


def split_summary(parts, config, config_path, example_stats, weights, lengths=None, limit=None):
    out = {"config": str(Path(config_path).relative_to(REPO_ROOT)) if str(config_path).startswith(str(REPO_ROOT)) else str(config_path),
           "train_end": config["train_end"].isoformat(), "valid_end": config["valid_end"].isoformat(), "purge": config["purge"],
           "dedup_window_minutes": config["dedup_window_minutes"], "null_policy": config["null_policy"], "class_weights": weights, "splits": {}}
    for name, p in parts.items():
        rows = p["rows"]
        reach = Counter("null" if r.reach_1r is None else str(r.reach_1r).lower() for r in rows)
        out["splits"][name] = {
            "first_ts": rows[0].ts.strftime("%Y-%m-%dT%H:%M:%SZ") if rows else None, "last_ts": rows[-1].ts.strftime("%Y-%m-%dT%H:%M:%SZ") if rows else None,
            "rows_in_window": p["in_window"], "purged": p["purged"], "dedup_dropped": p["dropped"], "dedup_dropped_without_prices": p["dropped_no_prices"],
            "rows_kept": len(rows), "groups": len({r.group_id for r in rows}),
            "reach_1r": {k: reach.get(k, 0) for k in ("true", "false", "null")}, "by_source": dict(Counter(r.source for r in rows)),
            "examples": example_stats[name]}
        labelled = [r for r in rows if r.reach_1r is not None]
        out["splits"][name]["share_true"] = round(sum(r.reach_1r for r in labelled) / len(labelled), 4) if labelled else None
        out["splits"][name]["mean_econ_r"] = round(sum(r.econ_r for r in rows) / len(rows), 5) if rows else None
        out["splits"][name]["max_label_end_ts"] = max(r.end_ts for r in rows).strftime("%Y-%m-%dT%H:%M:%SZ") if rows else None
        out["splits"][name]["by_year"] = {str(y): {"rows": sum(1 for r in rows if r.ts.year == y),
                                                   "share_true": (lambda a: round(sum(r.reach_1r for r in a) / len(a), 4) if a else None)([r for r in labelled if r.ts.year == y])}
                                          for y in sorted({r.ts.year for r in rows})}
        if lengths:
            t = sorted(lengths[r.id] for r in rows)
            out["splits"][name]["prompt_tokens"] = {"min": t[0], "p50": t[len(t) // 2], "p95": t[min(len(t) - 1, int(0.95 * len(t)))], "max": t[-1],
                                                    "over_limit": sum(1 for x in t if x > limit) if limit else None}
    names = [n for n in out["splits"] if out["splits"][n]["rows_kept"]]
    out["leak_checks"] = {
        "group_id_shared_between_splits": 0,   # verify_splits raises otherwise
        "max_label_end_before_next_split_start": {f"{a}->{b}": out["splits"][a]["max_label_end_ts"] <= out["splits"][b]["first_ts"] for a, b in zip(names, names[1:])}}
    return out


def run_all(path, debug=False, max_error_rate=0.01, tol=1e-6, out_root=None, passport_dir=None, docs_dir=None, config_path=None):
    from nimble_training.data.prompts import PromptBuilder

    rows, report, sha = load_dataset(path, debug, max_error_rate, tol)
    ds_id = passport_mod.dataset_id(path, sha)
    log(f"validated: {report.rows_valid}/{report.rows_total} rows, format {report.format}, dataset_id {ds_id}")
    config_file = propose_split_config(rows, ds_id, sha, debug, path=config_path)  # existing config is never overwritten
    config = load_split_config(config_file, ds_id, sha)
    builder = PromptBuilder(config["max_prompt_tokens"])

    lengths = {}
    for i, row in enumerate(rows, 1):
        lengths[row.id] = builder.length(row.context)
        if i % 10000 == 0:
            log(f"  tokenized {i}/{len(rows)}")
    passport = passport_mod.build(rows, report, path, sha, lengths, config["max_prompt_tokens"], debug)

    parts = make_splits(rows, config)
    weights = sp.class_weights(parts["train"]["rows"], config["null_policy"], config["null_weight"])
    out_dir = processed_dir(ds_id, debug, out_root)
    stats = {}
    for name in sp.SPLITS:
        write_jsonl(out_dir / f"{name}.jsonl", (r.to_json(debug) for r in parts[name]["rows"]))
        examples, stats[name] = build_examples(parts[name]["rows"], name, builder, weights, config["null_policy"], config["null_weight"], debug)
        write_jsonl(out_dir / f"examples-{name}.jsonl", examples)
        log(f"  {name}: {len(parts[name]['rows'])} rows, {len(examples)} examples")
    passport["splits"] = split_summary(parts, config, config_file, stats, weights, lengths, config["max_prompt_tokens"])

    pdir = passport_dir or REPO_ROOT / "reports" / "phase2"
    ddir = docs_dir or REPO_ROOT / "docs" / "data"
    pdir.mkdir(parents=True, exist_ok=True)
    ddir.mkdir(parents=True, exist_ok=True)
    name = f"passport-{ds_id}{suffix(debug)}"
    (pdir / f"{name}.json").write_text(json.dumps(passport, indent=1, ensure_ascii=False) + "\n")
    (ddir / f"{name}.md").write_text(passport_mod.to_markdown(passport))
    log(f"wrote {pdir / (name + '.json')} and {ddir / (name + '.md')}; data in {out_dir}")
    return passport
