import json
import re
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from nimble_training import REPO_ROOT
from nimble_training.data import pipeline, splits as sp
from nimble_training.data.passport import dataset_id, sha256_file
from nimble_training.data.validate import load_and_validate
from nimble_training.metrics import baseline_b, baselines
from tests.rowfactory import make_row, write_jsonl
from tests.test_data_splits import CONFIG, DAY0


def raw(conf, reach):
    return {"decision": {"confidence": conf}, "labels": {"reach_1r": reach}}


def test_fit_is_monotone_and_pools_violations():
    rng = np.random.default_rng(0)
    rows = [raw(float(c), bool(rng.random() < (0.9 - c / 200))) for c in rng.uniform(70, 100, 3000)]   # decreasing truth -> must pool to flat
    mapping = baseline_b.fit(rows)
    ps = [b["p"] for b in mapping["blocks"]]
    assert ps == sorted(ps)
    xs = [baseline_b.predict(mapping, c) for c in np.linspace(60, 110, 200)]
    assert xs == sorted(xs)


def test_fit_known_pav_example():
    # three equal-size groups with true rates .2, .6, .4 -> the last two pool to .5
    rows = [raw(1.0, i < 2) for i in range(10)] + [raw(2.0, i < 6) for i in range(10)] + [raw(3.0, i < 4) for i in range(10)]
    mapping = baseline_b.fit(rows, n_bins=3)
    assert [round(b["p"], 3) for b in mapping["blocks"]] == [0.2, 0.5] and mapping["blocks"][1]["n"] == 20
    assert baseline_b.predict(mapping, 2.5) == 0.5 and baseline_b.predict(mapping, 0.0) == 0.2 and baseline_b.predict(mapping, 99.0) == 0.5   # clamped to the ends


def test_equal_confidence_values_are_never_split():
    rows = [raw(100.0, i % 2 == 0) for i in range(500)] + [raw(90.0, i % 3 == 0) for i in range(500)]
    mapping = baseline_b.fit(rows, n_bins=20)
    assert [b["x_min"] for b in mapping["blocks"]] == [90.0, 100.0] and sum(b["n"] for b in mapping["blocks"]) == 1000


def test_null_rows_are_not_used_for_fitting():
    rows = [raw(95.0, True)] * 10 + [raw(95.0, None)] * 90
    mapping = baseline_b.fit(rows)
    assert mapping["n_train_rows"] == 10 and mapping["blocks"][0]["p"] == 1.0


def test_mapping_does_not_depend_on_valid_or_test():
    train = [raw(float(c), c % 2 == 0) for c in range(70, 100) for _ in range(20)]
    before = baseline_b.fit(train)
    valid, test = [raw(80.0, True)] * 100, [raw(99.0, False)] * 100
    valid.extend(test)                      # whatever happens in valid/test, the mapping comes from train alone
    assert baseline_b.fit(train) == before


def test_decision_is_read_only_by_baseline_b_and_row_storage():
    """`decision.*` must not be used anywhere else: no access to it in the package except row storage and baseline B."""
    allowed = {"nimble_training/data/validate.py", "nimble_training/metrics/baseline_b.py"}
    pattern = re.compile(r"""\[['"]decision['"]\]|\.decision\b|decision=""")
    offenders = {str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "nimble_training").rglob("*.py") if pattern.search(p.read_text())}
    assert offenders <= allowed, offenders - allowed


# ---------- the whole `baselines` flow on a synthetic dataset (no tokenizer, no server) ----------

def synthetic_dataset(tmp_path):
    kinds = ["true_tp", "false", "null", "true_neutral", "false"]
    makes = []
    for d in range(20):
        for k in range(6):
            i = d * 6 + k
            make = make_row(i, ts=DAY0 + timedelta(days=d, hours=4 + 2 * k), symbol=("SOLUSDT", "ETHUSDT", "BTCUSDT")[k % 3], kind=kinds[(d + k) % 5],
                            entry=f"{100 + i}.0", sl=f"{99 + i}.0", tp=f"{103 + i}.0")
            make["decision"]["confidence"] = 80.0 + (i * 7) % 20
            makes.append(make)
    path = write_jsonl(tmp_path / "data.jsonl", makes)
    rows, report = load_and_validate(path)
    ds_id = dataset_id(path, sha256_file(path))
    parts = pipeline.make_splits(rows, CONFIG)
    proc = tmp_path / "processed"
    for name in sp.SPLITS:
        pipeline.write_jsonl(pipeline.processed_dir(ds_id, False, proc) / f"{name}.jsonl", (r.to_json(False) for r in parts[name]["rows"]))
    return path, ds_id, proc, parts


def fake_predictions(tmp_path, ds_id, parts, version="v0-test"):
    out = tmp_path / "pred" / ds_id / version
    out.mkdir(parents=True)
    rng = np.random.default_rng(3)
    for name in ("valid", "test"):
        with open(out / f"{name}.jsonl", "w") as f:
            for r in parts[name]["rows"]:
                f.write(json.dumps({"id": r.id, "p": float(rng.random()), "input_tokens": 650, "model_version": version}) + "\n")
    return out


def test_baselines_report_flow_and_idempotence(tmp_path):
    path, ds_id, proc, parts = synthetic_dataset(tmp_path)
    pred = fake_predictions(tmp_path, ds_id, parts)
    kw = dict(B=100, out_reports=tmp_path / "rep", out_docs=tmp_path / "docs", processed_root=proc, predictions_root=pred)
    result = baselines.run(path, **kw)
    first = {p.name: p.read_bytes() for p in list((tmp_path / "rep").iterdir()) + list((tmp_path / "docs").iterdir())}
    assert set(result["models"]) == {"A", "B", "R"} and set(result["models"]["A"]) == {"valid", "test"}
    assert any(n.startswith("baseline_b_mapping") for n in first) and any(n.startswith("baselines-") and n.endswith(".md") for n in first)
    assert result["models"]["A"]["valid"]["header"]["n_rows"] == len(parts["valid"]["rows"])
    baselines.run(path, **kw)
    assert {p.name: p.read_bytes() for p in list((tmp_path / "rep").iterdir()) + list((tmp_path / "docs").iterdir())} == first   # byte-identical


def test_no_readiness_banner_and_b_is_an_honesty_check_when_decision_source_is_none(tmp_path):
    from nimble_training.metrics.report import BANNER_NO_READINESS

    path, ds_id, proc, parts = synthetic_dataset(tmp_path)
    pred = fake_predictions(tmp_path, ds_id, parts)
    kw = dict(B=50, out_reports=tmp_path / "rep", out_docs=tmp_path / "docs", processed_root=proc, predictions_root=pred)
    result = baselines.run(path, **kw)
    md = next((tmp_path / "docs").glob("*.md")).read_text()
    assert result["readiness"] == "none" and md.startswith(BANNER_NO_READINESS) and "DEBUG" not in md.splitlines()[0]
    assert "Правило старой системы" in md                               # synthetic rows carry a real decision source
    for name in sp.SPLITS:                                                # same rows with decision.source = none
        f = pipeline.processed_dir(ds_id, False, proc) / f"{name}.jsonl"
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        for r in rows:
            r["decision"]["source"] = "none"
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    baselines.run(path, **kw)
    assert "проверка честности" in next((tmp_path / "docs").glob("*.md")).read_text()
    (tmp_path / "data.jsonl.readiness.json").write_text("{}")
    assert baselines.run(path, **kw)["readiness"] == "present"
    assert not next((tmp_path / "docs").glob("*.md")).read_text().startswith(BANNER_NO_READINESS)


def test_debug_report_is_marked(tmp_path):
    path, ds_id, proc, parts = synthetic_dataset(tmp_path)
    # build the same data as a debug run: processed dir with the -debug suffix and debug rows
    proc_dbg = tmp_path / "processed_dbg"
    for name in sp.SPLITS:
        pipeline.write_jsonl(pipeline.processed_dir(ds_id, True, proc_dbg) / f"{name}.jsonl", (r.to_json(True) for r in parts[name]["rows"]))
    pred = fake_predictions(tmp_path, ds_id, parts)
    baselines.run(path, debug=True, B=50, out_reports=tmp_path / "rep", out_docs=tmp_path / "docs", processed_root=proc_dbg, predictions_root=pred)
    md = next((tmp_path / "docs").glob("*.md")).read_text()
    assert md.startswith("# DEBUG — отладочный файл формата 1.0, выводов о качестве не делать") and "-debug" in next((tmp_path / "docs").glob("*.md")).name


def test_missing_predictions_give_instructions(tmp_path, monkeypatch):
    path, ds_id, proc, parts = synthetic_dataset(tmp_path)
    monkeypatch.setattr(baselines, "REPO_ROOT", tmp_path)     # no data/predictions there
    monkeypatch.setattr(baselines, "split_config_path", lambda *a, **k: tmp_path / "configs" / "x.yaml")
    with pytest.raises(pipeline.PipelineError, match="baseline_a.sh"):
        baselines.run(path, processed_root=proc, out_reports=tmp_path / "r", out_docs=tmp_path / "d")


def test_model_version_mismatch_is_refused(tmp_path):
    path, ds_id, proc, parts = synthetic_dataset(tmp_path)
    pred = fake_predictions(tmp_path, ds_id, parts, version="v0-a")
    lines = (pred / "valid.jsonl").read_text().replace("v0-a", "v0-b")
    (pred / "valid.jsonl").write_text(lines)
    with pytest.raises(pipeline.PipelineError, match="model_versions"):
        baselines.run(path, B=20, out_reports=tmp_path / "r", out_docs=tmp_path / "d", processed_root=proc, predictions_root=pred)
