"""Baseline B: the old system's `decision.confidence` turned into P(reach_1r = true) by a monotone calibration fitted on TRAIN only.

This is the ONLY place (besides row storage in data/validate.py) that reads `decision.*`.

Method: sort train rows (after dedup, reach_1r != null) by confidence; cut ~20 bins of equal row count without splitting equal confidence
values; pool adjacent bins that violate monotonicity (PAV, weights = rows); the result is a step function. For a query confidence the
block with the largest x_min <= confidence is used; values outside the train range take the nearest end block.
"""
import bisect
from datetime import datetime

N_BINS = 20


def fit(train_rows, n_bins=N_BINS):
    """train_rows: dicts with decision.confidence and labels.reach_1r (null rows are skipped). Returns the mapping dict."""
    pts = sorted((r["decision"]["confidence"], 1 if r["labels"]["reach_1r"] else 0) for r in train_rows if r["labels"]["reach_1r"] is not None)
    if not pts:
        raise ValueError("no labelled train rows")
    target = max(1, len(pts) // n_bins)
    bins, i = [], 0
    while i < len(pts):
        j = min(len(pts), i + target)
        while j < len(pts) and pts[j][0] == pts[j - 1][0]:   # never split equal confidence values
            j += 1
        chunk = pts[i:j]
        bins.append([chunk[0][0], chunk[-1][0], sum(y for _, y in chunk), len(chunk)])   # x_min, x_max, n_true, n
        i = j
    if len(bins) > 1 and bins[-1][3] < target / 2:           # fold a tiny last bin into its neighbour
        last = bins.pop()
        bins[-1] = [bins[-1][0], last[1], bins[-1][2] + last[2], bins[-1][3] + last[3]]
    blocks = []
    for b in bins:                                            # PAV: pool while the previous block's rate is higher
        blocks.append(b)
        while len(blocks) > 1 and blocks[-2][2] / blocks[-2][3] > blocks[-1][2] / blocks[-1][3]:
            top, prev = blocks.pop(), blocks.pop()
            blocks.append([prev[0], top[1], prev[2] + top[2], prev[3] + top[3]])
    return {"method": "quantile bins (~20, ties kept together) + pool-adjacent-violators", "n_train_rows": len(pts),
            "n_true": sum(y for _, y in pts), "confidence_range_in_train": [pts[0][0], pts[-1][0]],
            "blocks": [{"x_min": b[0], "x_max": b[1], "p": b[2] / b[3], "n": b[3], "n_true": b[2]} for b in blocks]}


def predict(mapping, confidence):
    blocks = mapping["blocks"]
    starts = [b["x_min"] for b in blocks]
    return blocks[max(0, bisect.bisect_right(starts, confidence) - 1)]["p"]


def apply(mapping, rows):
    """{id: p} for split rows (dicts with id and decision.confidence)."""
    return {r["id"]: predict(mapping, r["decision"]["confidence"]) for r in rows}


def decision_sources(rows):
    """{source: n} of the stored decisions (processed rows). 'none' = the export has no old-system decision: B is then an honesty check."""
    out = {}
    for r in rows:
        key = str(r["decision"].get("source"))
        out[key] = out.get(key, 0) + 1
    return out
