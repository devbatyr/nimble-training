"""Metrics for a set of rows of ONE split: classification, reliability, economics at thresholds, group bootstrap.

Rows are dicts: p (P(reach_1r = true)), reach (True/False/None), econ (net_r, or r_multiple in debug), group (group_id),
ts (ISO signal_ts), id, source. Everything is a function of the rows and (B, seed): deterministic.

Rules (documented in docs/baselines/README.md):
* classification uses rows with reach != null only; economics uses ALL rows (the bot would trade the null ones too);
* a signal passes threshold t when p >= t; "all signals" is t = 0;
* top 20 %: rows with higher p than the boundary value are fully included; all rows tied at the boundary value get the SAME fractional
  inclusion so that the included weight is exactly 20 % of the total (per bootstrap replica, with its own weights). Nothing but p orders
  rows, so the result cannot depend on signal_ts / id / row order inside a tie (no hidden time selection for quantised p);
* confidence intervals: bootstrap over group_id (resample groups with replacement, B = 1000, fixed seed), percentile 2.5 / 97.5.
  `diff_vs_all` is the paired difference (rule mean - all-signals mean) on the same resamples. A resample is a vector of integer row weights (the number of times the row's group was drawn), so every statistic is weighted.
"""
import math

import numpy as np

THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70)
TOP_FRAC = 0.20
EPS = 1e-15
BINS = 10


def _nan_if_zero(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


class Prepared:
    """Arrays and orderings that do not depend on the bootstrap weights."""

    def __init__(self, rows):
        order = sorted(range(len(rows)), key=lambda i: rows[i]["id"])  # stable base order: by id
        self.rows = [rows[i] for i in order]
        r = self.rows
        self.n = len(r)
        self.p = np.array([x["p"] for x in r], dtype=float)
        self.econ = np.array([x["econ"] for x in r], dtype=float)
        self.is_null = np.array([x["reach"] is None for x in r])
        self.y = np.array([1.0 if x["reach"] else 0.0 for x in r])
        gids = sorted({x["group"] for x in r})
        index = {g: i for i, g in enumerate(gids)}
        self.group = np.array([index[x["group"]] for x in r])
        self.n_groups = len(gids)
        self.cls = np.where(~self.is_null)[0]
        # top-20 %: rows by p descending (stable by id); tie groups share a start index. Only p decides, never time.
        self.rank = np.argsort(-self.p, kind="stable")
        sp = self.p[self.rank]
        self.top_starts = np.concatenate([[0], np.where(np.diff(sp) != 0)[0] + 1]) if self.n else np.array([], dtype=int)
        self.top_sizes = np.diff(np.concatenate([self.top_starts, [self.n]]))
        # AUC helpers over classification rows sorted by p ascending; tie groups share a start index
        c = self.cls
        self.auc_order = c[np.argsort(self.p[c], kind="stable")]
        sp = self.p[self.auc_order]
        self.auc_starts = np.concatenate([[0], np.where(np.diff(sp) != 0)[0] + 1]) if len(sp) else np.array([], dtype=int)

    def top_fraction(self, W):
        """Inclusion share in [0, 1] of every row (shape of W) for the top 20 % by weight; ties on the boundary share one fraction."""
        Wr = W[:, self.rank]
        gs = np.add.reduceat(Wr, self.top_starts, axis=1)
        before = np.cumsum(gs, 1) - gs
        target = TOP_FRAC * W.sum(1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(gs > 0, np.clip((target - before) / gs, 0.0, 1.0), 0.0)
        out = np.empty_like(W, dtype=float)
        out[:, self.rank] = np.repeat(frac, self.top_sizes, axis=1)
        return out

    # ----- weighted statistics; W has shape (K, n): K resamples (or 1 for the point estimate) -----
    def stats(self, W):
        c = self.cls
        out = {}
        Wc, p, y = W[:, c], self.p[c], self.y[c]
        tot = Wc.sum(1)
        pc = np.clip(p, EPS, 1 - EPS)
        out["accuracy_at_0.5"] = _nan_if_zero((Wc * ((p >= 0.5) == (y == 1))).sum(1), tot)
        out["log_loss"] = _nan_if_zero((Wc * -(y * np.log(pc) + (1 - y) * np.log(1 - pc))).sum(1), tot)
        out["brier"] = _nan_if_zero((Wc * (p - y) ** 2).sum(1), tot)
        out["base_rate"] = _nan_if_zero((Wc * y).sum(1), tot)
        out["mean_p"] = _nan_if_zero((Wc * p).sum(1), tot)
        out["auc"] = self._auc(W)
        # economics over ALL rows
        for t in (0.0,) + THRESHOLDS:
            m = (self.p >= t).astype(float)
            out[f"pass@{t:.2f}"] = (W * m).sum(1)
            out[f"mean_r@{t:.2f}"] = _nan_if_zero((W * m * self.econ).sum(1), (W * m).sum(1))
        inc = W * self.top_fraction(W)
        out["pass@top20"] = inc.sum(1)
        out["mean_r@top20"] = _nan_if_zero((inc * self.econ).sum(1), inc.sum(1))
        for key in [f"{t:.2f}" for t in THRESHOLDS] + ["top20"]:
            out[f"diff@{key}"] = out[f"mean_r@{key}"] - out["mean_r@0.00"]   # paired: same resample for the rule and for "all signals"
        # null rows
        nm = self.is_null.astype(float)
        out["null_n"] = (W * nm).sum(1)
        out["null_mean_r"] = _nan_if_zero((W * nm * self.econ).sum(1), (W * nm).sum(1))
        return out

    def _auc(self, W):
        if len(self.auc_order) == 0:
            return np.full(W.shape[0], np.nan)
        w = W[:, self.auc_order]
        pos = w * self.y[self.auc_order]
        neg = w - pos
        wpos = np.add.reduceat(pos, self.auc_starts, axis=1)
        wneg = np.add.reduceat(neg, self.auc_starts, axis=1)
        below = np.cumsum(wneg, 1) - wneg
        num = (wpos * (below + 0.5 * wneg)).sum(1)
        return _nan_if_zero(num, wpos.sum(1) * wneg.sum(1))

    def bootstrap_stats(self, B, seed, chunk=100):
        """Statistics of B group-resamples (drawn in chunks to bound memory). Deterministic for a seed."""
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, self.n_groups, size=(B, self.n_groups))
        parts = []
        for start in range(0, B, chunk):
            block = draws[start:start + chunk]
            counts = np.zeros((len(block), self.n_groups))
            for b in range(len(block)):
                counts[b] = np.bincount(block[b], minlength=self.n_groups)
            parts.append(self.stats(counts[:, self.group]))
        return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def _ci(samples, level=95):
    s = samples[~np.isnan(samples)]
    if len(s) < max(10, 0.5 * len(samples)):
        return None
    tail = (100 - level) / 2
    lo, hi = np.percentile(s, [tail, 100 - tail])
    return [round(float(lo), 6), round(float(hi), 6)]


def _num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 6)


def reliability(prep):
    """10 equal bins of p over classification rows; p == 1.0 goes to the last bin."""
    c = prep.cls
    idx = np.minimum((prep.p[c] * BINS).astype(int), BINS - 1)
    out = []
    for b in range(BINS):
        m = idx == b
        n = int(m.sum())
        out.append({"bin": f"[{b / BINS:.1f}, {(b + 1) / BINS:.1f}{']' if b == BINS - 1 else ')'}", "n": n,
                    "mean_p": _num(prep.p[c][m].mean()) if n else None, "share_true": _num(prep.y[c][m].mean()) if n else None})
    return out


def build_report(rows, meta, B=1000, seed=20261021):
    """Full metrics report for one model on one split. `meta` is copied into the header."""
    prep = Prepared(rows)
    point = prep.stats(np.ones((1, prep.n)))
    boot = prep.bootstrap_stats(B, seed)

    def stat(key):
        return {"value": _num(point[key][0]), "ci95": _ci(boot[key])}

    ts = sorted(r["ts"] for r in prep.rows)
    header = {**meta, "window": [ts[0], ts[-1]], "n_rows": prep.n, "n_groups": prep.n_groups,
              "n_without_null": int(len(prep.cls)), "n_null": int(prep.is_null.sum()),
              "by_source": {s: sum(1 for r in prep.rows if r["source"] == s) for s in sorted({r["source"] for r in prep.rows})},
              "bootstrap": {"unit": "group_id", "B": B, "seed": seed, "interval": "percentile 2.5-97.5"}}
    classification = {k: stat(k) for k in ("accuracy_at_0.5", "log_loss", "brier", "auc")}
    classification["base_rate_true"] = _num(point["base_rate"][0])
    classification["mean_p"] = _num(point["mean_p"][0])
    classification["n"] = int(len(prep.cls))

    def eco_row(label, key, passed_mask=None):
        passed = float(point[f"pass@{key}"][0])
        if key == "top20":
            frac = prep.top_fraction(np.ones((1, prep.n)))[0]
        else:
            frac = (prep.p >= float(key)).astype(float)
        sel = frac > 0
        row = {"rule": label, "passed": int(round(passed)), "share_of_all": _num(passed / prep.n), "groups": int(len(set(prep.group[sel]))),
               "mean_r": stat(f"mean_r@{key}"), "sum_r": _num((prep.econ * frac).sum()), "n_null_passed": int(round(float((frac * prep.is_null).sum())))}
        if key == "top20":
            part = (frac > 0) & (frac < 1)
            row["top20_detail"] = {"fully_included": int((frac == 1).sum()), "partially_included": int(part.sum()),
                                   "boundary_tie_size": int(part.sum()), "boundary_fraction": _num(float(frac[part][0])) if part.any() else None,
                                   "included_weight": _num(passed)}
        if key != "0.00":   # paired difference to "all signals" (same group resamples): does the rule add anything?
            row["diff_vs_all"] = {"value": _num(point[f"diff@{key}"][0]), "ci95": _ci(boot[f"diff@{key}"]), "ci99": _ci(boot[f"diff@{key}"], 99)}
        return row

    economics = [eco_row("все сигналы (порог 0)", "0.00")]
    economics += [eco_row(f"p ≥ {t:.2f}", f"{t:.2f}") for t in THRESHOLDS]
    economics.append(eco_row("верхние 20 % по p", "top20"))
    null_row = {"n": int(prep.is_null.sum()), "mean_r": stat("null_mean_r"),
                "passed_by_rule": {e["rule"]: e["n_null_passed"] for e in economics}}
    return {"header": header, "classification": classification, "reliability": reliability(prep), "economics": economics, "null_rows": null_row}


def flags(report):
    """AUC 95 % interval excludes 0.5? Which rules' paired difference to "all signals" has a 99 % interval excluding 0
    (99 % because several rules are looked at at once: a 95 % interval would raise false alarms by chance)."""
    auc = report["classification"]["auc"]["ci95"]
    off = [e["rule"] for e in report["economics"][1:] if e["diff_vs_all"]["ci99"] and not (e["diff_vs_all"]["ci99"][0] <= 0 <= e["diff_vs_all"]["ci99"][1])]
    return {"auc_interval_excludes_0.5": bool(auc and not (auc[0] <= 0.5 <= auc[1])), "rules_with_diff_to_all_excluding_zero_99": off}


def honesty_check(report):
    """Control for random p: nothing may stand out. Passed = AUC interval contains 0.5 and no rule differs from 'all signals' (see flags)."""
    f = flags(report)
    return {"auc_interval_contains_0.5": not f["auc_interval_excludes_0.5"], "rules_differing_from_all_signals": f["rules_with_diff_to_all_excluding_zero_99"],
            "passed": not f["auc_interval_excludes_0.5"] and not f["rules_with_diff_to_all_excluding_zero_99"]}
