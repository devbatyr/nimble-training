"""Time split on UTC-midnight boundaries (never cutting a group_id), purge, dedup, null policy, class weights.

Everything here is a pure function of the rows and the split config; no randomness, no statistics from valid/test.
"""
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone

SPLITS = ("train", "valid", "test")


def midnight(d: date) -> datetime:
    return datetime.combine(d, time(0), tzinfo=timezone.utc)


def floor_midnight(ts: datetime) -> date:
    return ts.astimezone(timezone.utc).date()


def propose_boundaries(rows, train_frac=0.70, valid_frac=0.15):
    """train_end / valid_end as dates: the share of the TIME span (not of rows), floored to UTC midnight."""
    t0, t1 = rows[0].ts, rows[-1].ts
    span = t1 - t0
    train_end = floor_midnight(t0 + span * train_frac)
    valid_end = floor_midnight(t0 + span * (train_frac + valid_frac))
    first, last = floor_midnight(t0), floor_midnight(t1)
    train_end = max(train_end, first + timedelta(days=1))
    valid_end = max(valid_end, train_end + timedelta(days=1))
    if valid_end > last:
        raise ValueError("period is too short to cut three splits on midnight boundaries")
    return train_end, valid_end


def assign(rows, train_end: date, valid_end: date, purge: bool = True):
    """train: ts < train_end; valid: train_end <= ts < valid_end; test: ts >= valid_end.
    Purge: a train row whose label window (ts + horizon) crosses train_end is dropped (it sees valid prices); same for valid/valid_end."""
    t_end, v_end = midnight(train_end), midnight(valid_end)
    out = {name: [] for name in SPLITS}
    purged = {name: [] for name in SPLITS}
    for row in rows:
        if row.ts < t_end:
            name, end = "train", t_end
        elif row.ts < v_end:
            name, end = "valid", v_end
        else:
            name, end = "test", None
        if purge and end is not None and row.end_ts > end:
            purged[name].append(row)
        else:
            out[name].append(row)
    return out, purged


def dedup(rows, window_minutes: int = 60, key=None):
    """Keep the earliest of rows with the same key whose signal_ts is within `window_minutes` of the last KEPT row.
    Chains: the window is measured from the earliest kept row, not from the previous duplicate (so a long chain keeps
    one row per window). Label-independent. Rows must be sorted by (ts, id). Returns (kept, dropped)."""
    key = key or (lambda r: (r.symbol, r.direction) + tuple(r.card))
    window = timedelta(minutes=window_minutes)
    last_kept, kept, dropped = {}, [], []
    for row in rows:
        k = key(row)
        prev = last_kept.get(k)
        if prev is not None and row.ts - prev <= window:
            dropped.append(row)
        else:
            last_kept[k] = row.ts
            kept.append(row)
    return kept, dropped


def dedup_symbol_direction_only(rows, window_minutes: int = 60):
    """Information only: what the rule would drop WITHOUT comparing prices."""
    return dedup(rows, window_minutes, key=lambda r: (r.symbol, r.direction))


def label_of(row, null_policy: str):
    """True/False for an example, None when the row has no example (reach_1r=null under the 'exclude' policy)."""
    if row.reach_1r is None:
        return False if null_policy == "as_false" else None
    return row.reach_1r


def class_weights(train_rows, null_policy="exclude", null_weight=0.5):
    """Balanced weights N / (2 * n_class) from TRAIN rows only (after dedup, null policy applied)."""
    counts = Counter()
    for row in train_rows:
        label = label_of(row, null_policy)
        if label is None:
            continue
        counts[label] += null_weight if (row.reach_1r is None) else 1.0
    total = sum(counts.values())
    if not counts[True] or not counts[False]:
        return {"true": None, "false": None, "n_true": counts[True], "n_false": counts[False]}
    return {"true": total / (2 * counts[True]), "false": total / (2 * counts[False]),
            "n_true": counts[True], "n_false": counts[False]}
