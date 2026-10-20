"""Synthetic dataset rows in format 1.2 (and 1.0) for the data-pipeline tests. Not real data."""
import copy
import json
from datetime import datetime, timedelta, timezone

from nimble_training.fixtures import card_example
from nimble_training.noul import REACH_1R_INSTRUCTIONS

BASE_TS = datetime(2026, 3, 1, 4, 0, tzinfo=timezone.utc)


def card(symbol="SOLUSDT", direction="long", entry="142.30", sl="139.80", tp="147.30"):
    text = card_example().rstrip("\n")
    text = text.replace("Symbol: SOLUSDT", f"Symbol: {symbol}").replace("Direction: LONG", f"Direction: {direction.upper()}")
    return text.replace("Entry 142.30, stop-loss 139.80", f"Entry {entry}, stop-loss {sl}").replace("take-profit 147.30", f"take-profit {tp}")


OUTCOMES = {  # reach_1r, outcome, tp_hit, mfe_r, r_multiple
    "true_tp": (True, "tp_hit", True, 2.0, 1.5), "true_neutral": (True, "neutral", False, 1.2, 0.3),
    "false": (False, "sl_hit", False, 0.4, -1.0), "null": (None, "neutral", False, 0.5, 0.1),
}


def make_row(i=0, ts=None, symbol="SOLUSDT", direction="long", kind="false", entry="142.30", sl="139.80", tp="147.30",
             fees=0.2, horizon=4, source="replay", **over):
    ts = ts or BASE_TS + timedelta(minutes=15 * i)
    reach, outcome, tp_hit, mfe, r_mult = OUTCOMES[kind]
    row = {
        "id": f"{source}:test:{i}", "source": source, "schema_version": "card_v1", "symbol": symbol, "direction": direction,
        "signal_ts": ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "horizon_hours": horizon,
        "context": card(symbol, direction, entry, sl, tp), "group_id": f"{symbol}:{ts.date().isoformat()}",
        "questions": {"reach_1r": {"type": "noul", "instructions": REACH_1R_INSTRUCTIONS}},
        "labels": {"reach_1r": reach, "tp_hit": tp_hit, "outcome": outcome, "r_multiple": r_mult, "fees_r": fees,
                   "net_r": round(r_mult - fees, 6), "mfe_r": mfe, "mae_r": -1.0 if outcome == "sl_hit" else -0.3,
                   "bars_to_outcome": 7},
        "decision": {"source": "threshold_v1", "confidence": 83.4, "approved": False, "reason": "below_threshold"},
        "news_present": False,
    }
    for key, value in over.items():
        row[key] = value
    return row


def to_v1_0(row):
    """Strip a 1.2 row down to format 1.0 (no group_id / reach_1r / fees_r / net_r; question is tp_hit)."""
    row = copy.deepcopy(row)
    del row["group_id"]
    for key in ("reach_1r", "fees_r", "net_r"):
        del row["labels"][key]
    row["questions"] = {"tp_hit": {"type": "noul", "instructions": "Дойдёт ли цена до take-profit раньше, чем до stop-loss, в течение горизонта сигнала?"}}
    return row


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


if __name__ == "__main__":  # regenerate tests/fixtures/rows_v1_2.jsonl
    from nimble_training.fixtures import FIXTURES

    rows = [make_row(0, kind="true_tp"), make_row(1, kind="false", symbol="ETHUSDT", entry="2400.50", sl="2380.00", tp="2441.50"),
            make_row(2, kind="true_neutral", symbol="BTCUSDT", direction="short", entry="64000.0", sl="64500.0", tp="63000.0"),
            make_row(3, kind="null", symbol="SOLUSDT", ts=BASE_TS + timedelta(days=1))]
    write_jsonl(FIXTURES / "rows_v1_2.jsonl", rows)
