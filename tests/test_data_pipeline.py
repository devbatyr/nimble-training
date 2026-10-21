"""End-to-end pipeline on synthetic files (tokenizer needed) + checks of the real debug outputs when present."""
import json
from datetime import timedelta
from pathlib import Path

import pytest

from nimble_training import REPO_ROOT
from nimble_training.data import __main__ as cli
from nimble_training.data import pipeline, splits as sp
from nimble_training.data.passport import dataset_id, sha256_file
from tests.rowfactory import make_row, to_v1_0, write_jsonl
from tests.test_data_splits import DAY0

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def have_tokenizer():
    from nimble_training.data.prompts import locate

    try:
        locate()
    except FileNotFoundError:
        pytest.skip("tokenizer not available")


def synthetic(n_days=14, per_day=5, v1_0=False):
    kinds = ["true_tp", "false", "null", "true_neutral", "false"]
    makes = []
    for d in range(n_days):
        for k in range(per_day):
            i = d * per_day + k
            makes.append(make_row(i, ts=DAY0 + timedelta(days=d, hours=4 + 2 * k), symbol=("SOLUSDT", "ETHUSDT")[k % 2], kind=kinds[(d + k) % 5],
                                  entry=f"{100 + i}.0", sl=f"{99 + i}.0", tp=f"{103 + i}.0"))
    return [to_v1_0(m) for m in makes] if v1_0 else makes


def run(tmp_path, name, makes, debug, **kw):
    path = write_jsonl(tmp_path / f"{name}.jsonl", makes)
    return path, pipeline.run_all(path, debug=debug, out_root=tmp_path / "out", passport_dir=tmp_path / "rep", docs_dir=tmp_path / "docs",
                                  config_path=tmp_path / f"{name}-split.yaml", **kw)


def test_full_run_is_reproducible_and_leak_free_in_outputs(tmp_path, have_tokenizer):
    path, passport = run(tmp_path, "d", synthetic(), debug=False)
    out = pipeline.processed_dir(dataset_id(path, sha256_file(path)), False, tmp_path / "out")
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    assert set(first) == {f"{s}.jsonl" for s in sp.SPLITS} | {f"examples-{s}.jsonl" for s in sp.SPLITS}
    run(tmp_path, "d", synthetic(), debug=False)                     # same config file -> same bytes
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first
    assert passport["debug"] is False and "splits" in passport
    train_ids = {json.loads(l)["id"] for l in (out / "examples-train.jsonl").open()}
    assert not any(json.loads(l)["labels"]["reach_1r"] is None and json.loads(l)["id"] in train_ids for l in (out / "train.jsonl").open())


def test_passport_has_aggregates_only(tmp_path, have_tokenizer):
    _, passport = run(tmp_path, "d", synthetic(), debug=False)
    blob = json.dumps(passport, ensure_ascii=False) + "".join(p.read_text() for p in (tmp_path / "docs").iterdir())
    assert "USDT-M perpetual" not in blob and "MOMENTUM" not in blob and "Technical score" not in blob   # no card text
    assert passport["prompt_tokens"]["rows_over_limit"] == 0 and passport["groups"]["count"] > 0


def test_readiness_banner_and_split_summaries(tmp_path, have_tokenizer):
    from nimble_training.data.passport import READINESS_BANNER

    _, passport = run(tmp_path, "d", synthetic(), debug=False)
    assert passport["readiness"] == "none" and passport["decision_source"] == {"threshold_v1": passport["rows"]["valid"]}
    text = next((tmp_path / "docs").iterdir()).read_text()
    assert READINESS_BANNER in text and "DEBUG" not in text.split("\n")[2]
    for s in passport["splits"]["splits"].values():
        assert s["prompt_tokens"]["max"] >= s["prompt_tokens"]["min"] > 0 and set(s["by_year"]) == {"2026"} and 0 <= s["share_true"] <= 1
    assert all(passport["splits"]["leak_checks"]["max_label_end_before_next_split_start"].values())
    (tmp_path / "d.jsonl.readiness.json").write_text("{}")
    _, with_passport = run(tmp_path, "d", synthetic(), debug=False)
    assert with_passport["readiness"] == "present"


def test_format_1_0_needs_debug_and_is_marked(tmp_path, have_tokenizer, capsys):
    path = write_jsonl(tmp_path / "old.jsonl", synthetic(v1_0=True))
    assert cli.main(["validate", str(path)]) == 2 and "--debug" in capsys.readouterr().err
    path2, passport = run(tmp_path, "old2", synthetic(v1_0=True), debug=True)
    assert passport["debug"] is True and passport["dataset_id"].endswith("-debug") and passport["economics"]["field"] == "gross_no_fees"
    assert passport["labels"]["reach_1r_origin"].startswith("derived")
    out = pipeline.processed_dir(dataset_id(path2, sha256_file(path2)), True, tmp_path / "out")
    assert out.name.endswith("-debug") and all(json.loads(l)["debug"] is True for l in (out / "train.jsonl").open())
    assert (tmp_path / "docs" / f"passport-{passport['dataset_id']}.md").read_text().lstrip().startswith("# Паспорт")


def test_error_rate_above_threshold_fails(tmp_path, have_tokenizer):
    makes = synthetic()
    for m in makes[: len(makes) // 5]:
        m["schema_version"] = "card_v9"
    with pytest.raises(pipeline.PipelineError, match="failed validation"):
        run(tmp_path, "bad", makes, debug=False)
    _, passport = run(tmp_path, "bad2", makes, debug=False, max_error_rate=0.5)   # explicit, larger threshold
    assert passport["validation"]["rows_with_errors"] == len(makes) // 5


def test_manifest_mismatch_fails(tmp_path, have_tokenizer):
    path = write_jsonl(tmp_path / "m.jsonl", synthetic())
    Path(str(path) + ".manifest.json").write_text(json.dumps({"sha256": "0" * 64, "rows": 1}))
    with pytest.raises(pipeline.PipelineError, match="manifest"):
        pipeline.run_all(path, out_root=tmp_path / "out", passport_dir=tmp_path / "rep", docs_dir=tmp_path / "docs", config_path=tmp_path / "c.yaml")


def test_split_config_of_another_file_is_refused(tmp_path, have_tokenizer):
    path, _ = run(tmp_path, "d", synthetic(), debug=False)
    other = write_jsonl(tmp_path / "other.jsonl", synthetic(n_days=15))
    with pytest.raises(pipeline.PipelineError, match="another file"):
        pipeline.run_all(other, out_root=tmp_path / "out", passport_dir=tmp_path / "rep", docs_dir=tmp_path / "docs", config_path=tmp_path / "d-split.yaml")


DEBUG_OUT = sorted((REPO_ROOT / "data" / "processed").glob("*-debug")) if (REPO_ROOT / "data" / "processed").exists() else []


@pytest.mark.skipif(not DEBUG_OUT, reason="the real debug output is only on voyager")
def test_real_debug_output_time_order_and_groups():
    out = DEBUG_OUT[0]
    rows = {s: [json.loads(l) for l in (out / f"{s}.jsonl").open()] for s in sp.SPLITS}
    ts = {s: ([r["signal_ts"] for r in rows[s]]) for s in rows}
    assert max(ts["train"]) < min(ts["valid"]) and max(ts["valid"]) < min(ts["test"])
    groups = {s: {r["group_id"] for r in rows[s]} for s in rows}
    assert not (groups["train"] & groups["valid"]) and not (groups["valid"] & groups["test"]) and not (groups["train"] & groups["test"])
    config = next((REPO_ROOT / "configs" / "splits").glob("*-debug.yaml")).read_text()
    train_end = next(l.split(":", 1)[1].strip().strip("'") for l in config.splitlines() if l.startswith("train_end"))
    assert max(ts["train"]) < train_end and min(ts["valid"]) >= train_end
    assert all(r["debug"] is True for s in rows for r in rows[s])


E04_OUT = sorted((REPO_ROOT / "data" / "processed").glob("dataset_2024-01-01_2026-08-31_E04_debug_v1-*")) if (REPO_ROOT / "data" / "processed").exists() else []


@pytest.mark.skipif(not E04_OUT, reason="the E04 export is only processed on voyager")
def test_real_e04_output_no_leaks_with_24h_horizon():
    from datetime import datetime, timezone

    out = E04_OUT[0]
    rows = {s: [json.loads(l) for l in (out / f"{s}.jsonl").open()] for s in sp.SPLITS}
    assert all(r["horizon_hours"] == 24.0 and r["debug"] is False for s in rows for r in rows[s])
    end = {s: max(datetime.fromisoformat(r["signal_ts"].replace("Z", "+00:00")) + timedelta(hours=r["horizon_hours"]) for r in rows[s]) for s in rows}
    start = {s: min(datetime.fromisoformat(r["signal_ts"].replace("Z", "+00:00")) for r in rows[s]) for s in rows}
    assert end["train"] <= start["valid"] and end["valid"] <= start["test"]
    groups = {s: {r["group_id"] for r in rows[s]} for s in rows}
    assert not (groups["train"] & groups["valid"]) and not (groups["valid"] & groups["test"]) and not (groups["train"] & groups["test"])
    assert all(r["decision"]["source"] == "none" for s in rows for r in rows[s])
