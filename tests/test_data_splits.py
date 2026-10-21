from datetime import date, datetime, timedelta, timezone

import pytest

from nimble_training.data import pipeline, splits as sp
from nimble_training.data.validate import load_and_validate
from tests.rowfactory import BASE_TS, make_row, write_jsonl

DAY0 = datetime(2026, 3, 1, tzinfo=timezone.utc)
TRAIN_END, VALID_END = date(2026, 3, 11), date(2026, 3, 16)
CONFIG = {"train_end": TRAIN_END, "valid_end": VALID_END, "purge": True, "dedup_window_minutes": 60, "null_policy": "exclude", "null_weight": 0.5}


def rows_from(tmp_path, makes):
    rows, report = load_and_validate(write_jsonl(tmp_path / "s.jsonl", makes))
    assert not report.errors, report.errors
    return rows


def spread(tmp_path, days=20, per_day=6, symbols=("SOLUSDT", "ETHUSDT", "BTCUSDT")):
    makes, i = [], 0
    for d in range(days):
        for k in range(per_day):
            sym = symbols[(d + k) % len(symbols)]
            kind = ["true_tp", "false", "null", "true_neutral", "false", "false"][(d + k) % 6]
            makes.append(make_row(i, ts=DAY0 + timedelta(days=d, hours=4 + 2 * k, minutes=15 * (i % 3)), symbol=sym, kind=kind,
                                  entry=f"{100 + i}.0", sl=f"{99 + i}.0", tp=f"{103 + i}.0"))
            i += 1
    return rows_from(tmp_path, makes)


def test_propose_boundaries_are_midnights_and_ordered(tmp_path):
    rows = spread(tmp_path)
    train_end, valid_end = sp.propose_boundaries(rows)
    assert isinstance(train_end, date) and DAY0.date() < train_end < valid_end <= rows[-1].ts.date()


def test_time_order_between_splits(tmp_path):
    parts = pipeline.make_splits(spread(tmp_path), CONFIG)
    last_train = max(r.ts for r in parts["train"]["rows"])
    first_valid, last_valid = min(r.ts for r in parts["valid"]["rows"]), max(r.ts for r in parts["valid"]["rows"])
    first_test = min(r.ts for r in parts["test"]["rows"])
    assert last_train < first_valid and last_valid < first_test


def test_no_group_in_two_splits(tmp_path):
    parts = pipeline.make_splits(spread(tmp_path), CONFIG)
    groups = {n: {r.group_id for r in p["rows"]} for n, p in parts.items()}
    assert not (groups["train"] & groups["valid"]) and not (groups["valid"] & groups["test"]) and not (groups["train"] & groups["test"])


def test_boundaries_are_utc_midnight_and_boundary_row_goes_right(tmp_path):
    t_end = sp.midnight(TRAIN_END)
    makes = [make_row(1, ts=t_end - timedelta(minutes=15), horizon=0.1), make_row(2, ts=t_end),
             make_row(3, ts=sp.midnight(VALID_END) - timedelta(minutes=15), horizon=0.1), make_row(4, ts=sp.midnight(VALID_END))]
    out, _ = sp.assign(rows_from(tmp_path, makes), TRAIN_END, VALID_END)
    assert [r.id for r in out["train"]] == ["replay:test:1"] and [r.id for r in out["valid"]] == ["replay:test:2", "replay:test:3"]
    assert [r.id for r in out["test"]] == ["replay:test:4"]  # ts == boundary belongs to the later split
    assert all(sp.midnight(d).hour == 0 and sp.midnight(d).tzinfo is timezone.utc for d in (TRAIN_END, VALID_END))


def test_purge_drops_rows_whose_horizon_crosses_the_boundary(tmp_path):
    t_end = sp.midnight(TRAIN_END)
    makes = [make_row(1, ts=t_end - timedelta(hours=1), horizon=4),    # label window reaches into valid -> purged
             make_row(2, ts=t_end - timedelta(hours=4), horizon=4),    # window ends exactly at the boundary -> kept
             make_row(3, ts=t_end - timedelta(hours=5), horizon=4),
             make_row(4, ts=sp.midnight(VALID_END) - timedelta(hours=2), horizon=4, symbol="ETHUSDT")]  # valid row crossing valid_end
    out, purged = sp.assign(rows_from(tmp_path, makes), TRAIN_END, VALID_END)
    assert [r.id for r in purged["train"]] == ["replay:test:1"] and [r.id for r in out["train"]] == ["replay:test:3", "replay:test:2"]  # sorted by time
    assert [r.id for r in purged["valid"]] == ["replay:test:4"]
    off, _ = sp.assign(rows_from(tmp_path, makes), TRAIN_END, VALID_END, purge=False)
    assert len(off["train"]) == 3


def test_purge_with_24h_horizon_takes_the_horizon_of_each_row(tmp_path):
    t_end = sp.midnight(TRAIN_END)
    makes = [make_row(1, ts=t_end - timedelta(hours=20), horizon=24),    # 24 h window reaches 4 h into valid -> purged
             make_row(2, ts=t_end - timedelta(hours=24), horizon=24),    # window ends exactly at the boundary -> kept
             make_row(3, ts=t_end - timedelta(hours=30), horizon=24, symbol="ETHUSDT"),   # kept
             make_row(4, ts=t_end - timedelta(hours=2), horizon=1, symbol="BTCUSDT"),    # short own horizon: ends before the boundary -> kept
             make_row(5, ts=t_end - timedelta(hours=2), horizon=4, symbol="XRPUSDT"),    # same signal time, 4 h horizon -> purged
             make_row(6, ts=t_end - timedelta(hours=1), horizon=24, symbol="ADAUSDT")]   # purged
    out, purged = sp.assign(rows_from(tmp_path, makes), TRAIN_END, VALID_END)
    assert sorted(r.id for r in purged["train"]) == ["replay:test:1", "replay:test:5", "replay:test:6"]
    assert sorted(r.id for r in out["train"]) == ["replay:test:2", "replay:test:3", "replay:test:4"]
    assert all(r.end_ts <= t_end for r in out["train"])


def test_replay_hours_and_4h_horizon_purge_nothing(tmp_path):
    rows = spread(tmp_path)  # signals 04:00-14:45 UTC, horizon 4h: never reaches midnight
    assert sum(p["purged"] for p in pipeline.make_splits(rows, CONFIG).values()) == 0


def test_split_is_deterministic_byte_for_byte(tmp_path):
    rows = spread(tmp_path)
    for run in ("a", "b"):
        parts = pipeline.make_splits(rows, CONFIG)
        for name in sp.SPLITS:
            pipeline.write_jsonl(tmp_path / run / f"{name}.jsonl", (r.to_json(False) for r in parts[name]["rows"]))
    for name in sp.SPLITS:
        assert (tmp_path / "a" / f"{name}.jsonl").read_bytes() == (tmp_path / "b" / f"{name}.jsonl").read_bytes()


def test_verify_splits_catches_violations(tmp_path):
    rows = spread(tmp_path)
    good = pipeline.make_splits(rows, CONFIG)
    bad_order = {**good, "valid": {**good["valid"], "rows": good["train"]["rows"][-1:] + good["valid"]["rows"]}}
    with pytest.raises(pipeline.PipelineError):
        pipeline.verify_splits(bad_order)
    shared_group = {**good, "test": {**good["test"], "rows": good["test"]["rows"] + [good["train"]["rows"][0]]}}
    with pytest.raises(pipeline.PipelineError):
        pipeline.verify_splits(shared_group)


def test_dedup_rule_and_chains(tmp_path):
    t = BASE_TS
    makes = [make_row(1, ts=t), make_row(2, ts=t + timedelta(minutes=30)),     # same key within 1h of kept #1 -> dropped
             make_row(3, ts=t + timedelta(minutes=60)),                         # exactly 60 min after kept #1 -> dropped (<= window)
             make_row(4, ts=t + timedelta(minutes=75)),                         # 75 min after kept #1 -> kept (chain restarts here)
             make_row(5, ts=t + timedelta(minutes=100)),                        # 25 min after kept #4 -> dropped
             make_row(6, ts=t + timedelta(minutes=30), entry="143.00"),         # other entry -> not a duplicate
             make_row(7, ts=t + timedelta(minutes=30), direction="short"),      # other direction -> not a duplicate
             make_row(8, ts=t + timedelta(minutes=30), symbol="ETHUSDT")]       # other symbol -> not a duplicate
    kept, dropped = sp.dedup(rows_from(tmp_path, makes))
    assert [r.id.split(":")[-1] for r in dropped] == ["2", "3", "5"]
    assert sorted(r.id.split(":")[-1] for r in kept) == ["1", "4", "6", "7", "8"]
    # information-only rule without prices drops more
    assert len(sp.dedup_symbol_direction_only(rows_from(tmp_path, makes))[1]) > len(dropped)


def test_dedup_is_per_split_and_label_independent(tmp_path):
    t_end = sp.midnight(TRAIN_END)
    makes = [make_row(1, ts=t_end - timedelta(hours=6), kind="false", horizon=0.5), make_row(2, ts=t_end + timedelta(minutes=10), kind="true_tp")]
    parts = pipeline.make_splits(rows_from(tmp_path, makes), CONFIG)
    assert len(parts["train"]["rows"]) == 1 and len(parts["valid"]["rows"]) == 1  # same key, different splits: both stay
    same = [make_row(1, ts=BASE_TS, kind="false"), make_row(2, ts=BASE_TS + timedelta(minutes=15), kind="true_tp")]
    kept, _ = sp.dedup(rows_from(tmp_path, same))
    assert [r.reach_1r for r in kept] == [False]  # the earliest stays whatever its label


def test_null_policy_and_neutral_positive(tmp_path):
    rows = rows_from(tmp_path, [make_row(1, kind="null"), make_row(2, kind="true_neutral"), make_row(3, kind="false")])
    assert [sp.label_of(r, "exclude") for r in rows] == [None, True, False]  # neutral with reach_1r=true is a positive example
    assert [sp.label_of(r, "as_false") for r in rows] == [False, True, False]


def test_class_weights_use_train_only(tmp_path):
    rows = spread(tmp_path)
    parts = pipeline.make_splits(rows, CONFIG)
    weights = sp.class_weights(parts["train"]["rows"])
    n = weights["n_true"] + weights["n_false"]
    assert weights["true"] == pytest.approx(n / (2 * weights["n_true"])) and weights["false"] == pytest.approx(n / (2 * weights["n_false"]))
    # change labels in valid/test: weights computed from train must not move
    for name in ("valid", "test"):
        for r in parts[name]["rows"]:
            r.reach_1r = True
    assert sp.class_weights(parts["train"]["rows"]) == weights
    # and the null policy only counts null rows when asked to
    assert sp.class_weights(parts["train"]["rows"], "as_false", 0.5)["n_false"] > weights["n_false"]
