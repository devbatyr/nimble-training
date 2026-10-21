"""Streaming loader + validator for dataset JSONL against docs/dataset-contract.md 1.2, section 1.

Inconsistencies are never repaired: a row with any error is excluded and counted (code, count, ids).
Format 1.0 files (no group_id / reach_1r / fees_r / net_r) are accepted only with debug=True, which derives the
missing fields and marks them in `Row.derived`.
"""
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from nimble_training.noul import REACH_1R_INSTRUCTIONS, REACH_1R_NAME

SOURCES = {"live", "replay"}
OUTCOMES = {"tp_hit", "sl_hit", "neutral"}
ISO_Z = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")
NUM = r"\d+(?:\.\d+)?"
# Entry / stop-loss / take-profit as rendered in card_v1 (we only read the card, never change it).
CARD_PRICES = re.compile(rf"^Entry (?P<entry>{NUM}), stop-loss (?P<sl>{NUM}) \([+-]{NUM}%\), "
                         rf"take-profit (?P<tp>{NUM}) \([+-]{NUM}%\), risk/reward {NUM}\.$", re.M)

ERROR_CODES = {
    "json_invalid": "line is not valid JSON", "not_object": "line is not a JSON object",
    "missing_field": "required field is absent", "bad_type": "field has the wrong type or value",
    "schema_version": "schema_version != card_v1", "source": "source not in {live, replay}",
    "duplicate_id": "id is not unique", "signal_ts": "signal_ts is not ISO-8601 UTC (Z)",
    "horizon": "horizon_hours must be > 0", "group_id": "group_id != symbol:UTC date of signal_ts",
    "question_missing": "questions has no reach_1r", "question_type": "reach_1r is not of type noul",
    "question_text": "reach_1r instructions differ from the contract text",
    "reach_true_mfe": "reach_1r=true but mfe_r < 1", "reach_false_outcome": "reach_1r=false but outcome != sl_hit",
    "reach_false_mfe": "reach_1r=false but mfe_r >= 1", "reach_null_outcome": "reach_1r=null but outcome != neutral",
    "reach_null_mfe": "reach_1r=null but mfe_r >= 1", "tp_hit_outcome": "labels.tp_hit disagrees with outcome",
    "net_r": "net_r != r_multiple - fees_r", "context_empty": "context is empty",
    "news_present": "news_present is not a boolean", "card_unparsable": "Entry/stop-loss/take-profit line not found in the card",
}


class FormatError(Exception):
    pass


@dataclass(slots=True)
class Row:
    id: str
    source: str
    symbol: str
    direction: str
    ts: datetime
    horizon_hours: float
    context: str
    group_id: str
    reach_1r: bool | None
    outcome: str
    tp_hit: bool | None
    r_multiple: float
    fees_r: float | None
    net_r: float | None
    mfe_r: float
    mae_r: float
    news_present: bool
    decision: dict
    card: tuple  # (entry, stop-loss, take-profit) strings from the card text
    derived: tuple = ()

    @property
    def econ_r(self):
        """Economics field for reports: net_r (1.2) or gross r_multiple (debug, 1.0: no fees in the file)."""
        return self.net_r if self.net_r is not None else self.r_multiple

    @property
    def econ_kind(self):
        return "net_r" if self.net_r is not None else "gross_no_fees"

    @property
    def decision_source(self):
        """Origin of the stored decision ('none' in exports without an old system); for the passport only."""
        return str(self.decision.get("source"))

    @property
    def end_ts(self):
        return self.ts + timedelta(hours=self.horizon_hours)

    def to_json(self, debug: bool) -> dict:
        return {
            "id": self.id, "source": self.source, "symbol": self.symbol, "direction": self.direction,
            "signal_ts": self.ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "horizon_hours": self.horizon_hours,
            "group_id": self.group_id, "context": self.context,
            "labels": {"reach_1r": self.reach_1r, "tp_hit": self.tp_hit, "outcome": self.outcome,
                       "r_multiple": self.r_multiple, "fees_r": self.fees_r, "net_r": self.net_r,
                       "econ_r": self.econ_r, "econ_kind": self.econ_kind, "mfe_r": self.mfe_r, "mae_r": self.mae_r},
            "decision": self.decision,  # kept only for the future baseline B; never part of the model input
            "news_present": self.news_present, "derived": list(self.derived), "debug": debug,
        }


@dataclass
class ValidationReport:
    path: str = ""
    debug: bool = False
    format: str = ""
    rows_total: int = 0
    rows_valid: int = 0
    errors: dict = field(default_factory=dict)       # code -> {"count": n, "ids": [...]}
    rows_with_errors: int = 0
    derived: dict = field(default_factory=dict)      # field -> rows where we derived it (debug only)
    net_r_tolerance: float = 1e-6
    net_r_max_abs_deviation: float | None = None

    def add_error(self, code, row_id):
        entry = self.errors.setdefault(code, {"count": 0, "ids": []})
        entry["count"] += 1
        if len(entry["ids"]) < 1000:
            entry["ids"].append(row_id)

    def to_json(self):
        return {"path_name": Path(self.path).name, "debug": self.debug, "format": self.format, "rows_total": self.rows_total,
                "rows_valid": self.rows_valid, "rows_with_errors": self.rows_with_errors,
                "error_rate": (self.rows_with_errors / self.rows_total) if self.rows_total else 0.0,
                "errors": {c: {**v, "meaning": ERROR_CODES[c]} for c, v in sorted(self.errors.items())},
                "derived_fields": self.derived, "net_r_tolerance": self.net_r_tolerance,
                "net_r_max_abs_deviation": self.net_r_max_abs_deviation}


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _str(x):
    return isinstance(x, str) and x.strip() != ""


def detect_format(raw: dict) -> str:
    labels = raw.get("labels") if isinstance(raw.get("labels"), dict) else {}
    is_12 = "group_id" in raw and all(k in labels for k in ("reach_1r", "fees_r", "net_r"))
    return "1.2" if is_12 else "1.0"


def parse_card(context: str):
    matches = CARD_PRICES.findall(context)
    return matches[0] if len(matches) == 1 else None


def validate_row(raw, debug: bool, tol: float, report: ValidationReport):
    """Return (Row | None, [error codes]). Never modifies the data; derives missing 1.0 fields only in debug mode."""
    errors = []
    rid = raw.get("id") if _str(raw.get("id")) else None
    if rid is None:
        errors.append("missing_field")
    for key in ("source", "schema_version", "symbol", "direction", "signal_ts", "horizon_hours", "context", "questions",
                "labels", "decision", "news_present"):
        if key not in raw:
            errors.append("missing_field")
    if "missing_field" in errors:
        return None, errors
    labels, decision = raw["labels"], raw["decision"]
    if not isinstance(labels, dict) or not isinstance(decision, dict) or not isinstance(raw["questions"], dict):
        return None, ["bad_type"]
    if not (_str(raw["symbol"]) and raw["direction"] in ("long", "short")):
        errors.append("bad_type")
    if raw["schema_version"] != "card_v1":
        errors.append("schema_version")
    if raw["source"] not in SOURCES:
        errors.append("source")
    if not isinstance(raw["news_present"], bool):
        errors.append("news_present")
    if not _str(raw["context"]):
        errors.append("context_empty")

    ts = None
    if isinstance(raw["signal_ts"], str) and ISO_Z.match(raw["signal_ts"]):
        try:
            ts = datetime.fromisoformat(raw["signal_ts"][:-1] + "+00:00").astimezone(timezone.utc)
        except ValueError:
            pass
    if ts is None:
        errors.append("signal_ts")
    horizon = raw["horizon_hours"]
    if not _num(horizon) or horizon <= 0:
        errors.append("horizon")

    derived = []
    group_id = raw.get("group_id")
    if "group_id" not in raw and debug:
        derived.append("group_id")
        group_id = f"{raw['symbol']}:{ts.date().isoformat()}" if ts else None
    if ts is not None and group_id != f"{raw['symbol']}:{ts.date().isoformat()}":
        errors.append("group_id")

    q = raw["questions"].get(REACH_1R_NAME)
    if q is None:
        if not debug:  # 1.0 files carry tp_hit instead; in debug the question comes from the contract constant
            errors.append("question_missing")
    else:
        if not isinstance(q, dict) or q.get("type") != "noul":
            errors.append("question_type")
        elif q.get("instructions") != REACH_1R_INSTRUCTIONS:
            errors.append("question_text")

    outcome, mfe, r_mult = labels.get("outcome"), labels.get("mfe_r"), labels.get("r_multiple")
    if outcome not in OUTCOMES or not _num(mfe) or not _num(r_mult) or not _num(labels.get("mae_r")):
        errors.append("bad_type")
        return None, errors
    # reach_1r <-> mfe_r / outcome
    if "reach_1r" in labels:
        reach = labels["reach_1r"]
        if reach not in (True, False, None):
            errors.append("bad_type")
    elif debug:
        reach = True if mfe >= 1 else (False if outcome == "sl_hit" else None)
        derived.append("reach_1r")
    else:
        errors.append("missing_field")
        return None, errors
    if reach is True and not mfe >= 1:
        errors.append("reach_true_mfe")
    elif reach is False:
        if outcome != "sl_hit":
            errors.append("reach_false_outcome")
        if mfe >= 1:
            errors.append("reach_false_mfe")
    elif reach is None:
        if outcome != "neutral":
            errors.append("reach_null_outcome")
        if mfe >= 1:
            errors.append("reach_null_mfe")
    # tp_hit <-> outcome
    tp_hit = labels.get("tp_hit")
    if (outcome == "tp_hit") != (tp_hit is True):
        errors.append("tp_hit_outcome")
    # net_r = r_multiple - fees_r
    fees, net = labels.get("fees_r"), labels.get("net_r")
    if "fees_r" in labels and "net_r" in labels:
        if not (_num(fees) and _num(net)):
            errors.append("bad_type")
        else:
            deviation = abs(net - (r_mult - fees))
            if report.net_r_max_abs_deviation is None or deviation > report.net_r_max_abs_deviation:
                report.net_r_max_abs_deviation = deviation
            if deviation > tol:
                errors.append("net_r")
    elif debug:
        fees, net = None, None
        derived.append("econ_r=r_multiple (gross_no_fees)")
    else:
        errors.append("missing_field")
    card = parse_card(raw["context"]) if _str(raw["context"]) else None
    if card is None and "context_empty" not in errors:
        errors.append("card_unparsable")
    if errors:
        return None, errors
    row = Row(id=rid, source=raw["source"], symbol=raw["symbol"], direction=raw["direction"], ts=ts,
              horizon_hours=float(horizon), context=raw["context"], group_id=group_id, reach_1r=reach, outcome=outcome,
              tp_hit=tp_hit, r_multiple=float(r_mult), fees_r=fees, net_r=net, mfe_r=float(mfe), mae_r=float(labels["mae_r"]),
              news_present=raw["news_present"], decision=decision, card=card, derived=tuple(derived))
    return row, []


def load_and_validate(path, debug: bool = False, tol: float = 1e-6):
    """Stream the JSONL. Returns (rows sorted by (signal_ts, id), ValidationReport)."""
    path = Path(path)
    report = ValidationReport(path=str(path), debug=debug, net_r_tolerance=tol)
    rows, seen, sniffed = [], set(), False
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            report.rows_total += 1
            label = f"line:{report.rows_total}"
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                report.add_error("json_invalid", label); report.rows_with_errors += 1
                continue
            if not isinstance(raw, dict):
                report.add_error("not_object", label); report.rows_with_errors += 1
                continue
            if not sniffed:
                sniffed = True
                report.format = detect_format(raw)
                if report.format == "1.0" and not debug:
                    raise FormatError(
                        "This file is dataset format 1.0 (no group_id / labels.reach_1r / fees_r / net_r). It can only be used for "
                        "pipeline debugging: pass --debug (all outputs are then marked debug). Training needs a 1.2 file.")
            row, errors = validate_row(raw, debug, tol, report)
            rid = raw.get("id") if isinstance(raw.get("id"), str) else label
            if row is not None:
                if row.id in seen:
                    errors = ["duplicate_id"]
                else:
                    seen.add(row.id)
            for code in dict.fromkeys(errors):
                report.add_error(code, rid)
            if errors:
                report.rows_with_errors += 1
                continue
            for name in row.derived:
                report.derived[name] = report.derived.get(name, 0) + 1
            rows.append(row)
    report.rows_valid = len(rows)
    rows.sort(key=lambda r: (r.ts, r.id))
    return rows, report
