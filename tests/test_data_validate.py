import copy
import json

import pytest

from nimble_training.data.validate import FormatError, load_and_validate
from nimble_training.fixtures import FIXTURES
from tests.rowfactory import make_row, to_v1_0, write_jsonl


def run(tmp_path, rows, debug=False):
    return load_and_validate(write_jsonl(tmp_path / "d.jsonl", rows), debug=debug)


def test_fixture_rows_are_valid():
    rows, report = load_and_validate(FIXTURES / "rows_v1_2.jsonl")
    assert report.rows_total == 4 and report.rows_valid == 4 and not report.errors
    assert report.format == "1.2" and report.net_r_max_abs_deviation < 1e-9
    assert [r.reach_1r for r in rows] == [True, False, True, None]  # neutral with reach_1r=true stays a positive


def mutate(path, value, kind="false"):
    """A valid row with one field changed: path like 'labels.mfe_r'."""
    row = make_row(0, kind=kind)
    target = row
    *parents, leaf = path.split(".")
    for key in parents:
        target = target[key]
    if value is KeyError:
        del target[leaf]
    else:
        target[leaf] = value
    return row


CASES = [  # (row, expected code)
    (mutate("schema_version", "card_v2"), "schema_version"),
    (mutate("source", "paper"), "source"),
    (mutate("signal_ts", "2026-03-01 04:00:00"), "signal_ts"),
    (mutate("signal_ts", "2026-03-01T04:00:00+05:00"), "signal_ts"),
    (mutate("horizon_hours", 0), "horizon"),
    (mutate("group_id", "SOLUSDT:2026-03-02"), "group_id"),
    (mutate("questions", {"tp_hit": {"type": "noul", "instructions": "x"}}), "question_missing"),
    (mutate("questions.reach_1r.type", "choice"), "question_type"),
    (mutate("questions.reach_1r.instructions", "другой текст"), "question_text"),
    (mutate("labels.mfe_r", 0.5, kind="true_tp"), "reach_true_mfe"),
    (mutate("labels.outcome", "neutral"), "reach_false_outcome"),
    (mutate("labels.mfe_r", 1.5), "reach_false_mfe"),
    (mutate("labels.outcome", "sl_hit", kind="null"), "reach_null_outcome"),
    (mutate("labels.mfe_r", 1.1, kind="null"), "reach_null_mfe"),
    (mutate("labels.tp_hit", True), "tp_hit_outcome"),
    (mutate("labels.net_r", 5.0), "net_r"),
    (mutate("context", "   "), "context_empty"),
    (mutate("news_present", "yes"), "news_present"),
    (mutate("context", "SETUP\nno prices here"), "card_unparsable"),
    (mutate("symbol", KeyError), "missing_field"),
    (mutate("labels.fees_r", KeyError), "missing_field"),
]


@pytest.mark.parametrize("row,code", CASES, ids=[c for _, c in CASES])
def test_each_error_is_caught_with_its_code(tmp_path, row, code):
    rows, report = run(tmp_path, [make_row(1), row])
    assert code in report.errors, report.errors
    assert report.rows_valid == 1 and report.rows_with_errors == 1  # the bad row is excluded, the good one stays
    assert report.errors[code]["ids"] == [row.get("id", "line:2")]


@pytest.mark.parametrize("kind,code", [("false", "reach_false_mfe"), ("null", "reach_null_mfe")])
def test_mfe_exactly_one_is_a_reach_by_contract_text(tmp_path, kind, code):
    """Contract 1.2: reach_1r is true iff mfe_r >= 1 before the stop. mfe_r == 1.0 with false/null is inconsistent (12 rows in the E04 export)."""
    rows, report = run(tmp_path, [make_row(1), mutate("labels.mfe_r", 1.0, kind=kind)])
    assert code in report.errors and report.rows_valid == 1


def test_mfe_exactly_one_with_reach_true_passes(tmp_path):
    rows, report = run(tmp_path, [make_row(1), mutate("labels.mfe_r", 1.0, kind="true_neutral")])
    assert not report.errors and report.rows_valid == 2


def test_error_report_keeps_every_id(tmp_path):
    bad = [mutate("labels.mfe_r", 1.0) | {"id": f"replay:test:{i}"} for i in range(8)]
    rows, report = run(tmp_path, [make_row(100)] + bad)
    assert report.errors["reach_false_mfe"]["count"] == 8 and len(report.errors["reach_false_mfe"]["ids"]) == 8


def test_duplicate_id(tmp_path):
    rows, report = run(tmp_path, [make_row(1), make_row(1)])
    assert report.errors["duplicate_id"]["count"] == 1 and report.rows_valid == 1


def test_broken_json_line(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text(json.dumps(make_row(1)) + "\n{not json\n")
    rows, report = load_and_validate(path)
    assert report.errors["json_invalid"]["ids"] == ["line:2"] and report.rows_valid == 1


def test_net_r_tolerance_is_a_parameter(tmp_path):
    row = make_row(1)
    row["labels"]["net_r"] += 5e-5
    assert "net_r" in run(tmp_path, [row])[1].errors
    rows, report = load_and_validate(write_jsonl(tmp_path / "e.jsonl", [row]), tol=1e-3)
    assert not report.errors and 4e-5 < report.net_r_max_abs_deviation < 6e-5


def test_format_1_0_is_rejected_without_debug(tmp_path):
    path = write_jsonl(tmp_path / "old.jsonl", [to_v1_0(make_row(1))])
    with pytest.raises(FormatError, match="--debug"):
        load_and_validate(path)


def test_debug_derives_missing_fields(tmp_path):
    rows_in = [to_v1_0(make_row(1, kind="true_tp")), to_v1_0(make_row(2, kind="false")), to_v1_0(make_row(3, kind="null")),
               to_v1_0(make_row(4, kind="true_neutral"))]
    rows, report = run(tmp_path, rows_in, debug=True)
    assert report.format == "1.0" and report.rows_valid == 4, report.errors
    assert [r.reach_1r for r in rows] == [True, False, None, True]
    assert all(r.group_id == f"SOLUSDT:{r.ts.date().isoformat()}" for r in rows)
    assert all(r.net_r is None and r.fees_r is None and r.econ_kind == "gross_no_fees" for r in rows)
    assert all({"group_id", "reach_1r"} <= set(r.derived) for r in rows)
    assert report.derived["reach_1r"] == 4 and report.derived["group_id"] == 4


def test_debug_derivation_still_flags_inconsistent_outcome(tmp_path):
    row = to_v1_0(make_row(1, kind="true_tp"))
    row["labels"]["mfe_r"] = 0.6  # outcome=tp_hit but the price never reached +1R: derived reach_1r=null, outcome != neutral
    rows, report = run(tmp_path, [row], debug=True)
    assert "reach_null_outcome" in report.errors
