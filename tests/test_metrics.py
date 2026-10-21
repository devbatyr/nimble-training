import math

import numpy as np
import pytest

from nimble_training.metrics import core
from nimble_training.metrics.core import Prepared, build_report, honesty_check


def rows_of(ps, reach, econ=None, groups=None, ts=None, source="replay"):
    n = len(ps)
    return [{"p": ps[i], "reach": reach[i], "econ": (econ[i] if econ is not None else 0.0), "group": (groups[i] if groups else f"g{i}"),
             "ts": (ts[i] if ts else f"2026-01-01T00:{i % 60:02d}:00Z"), "id": f"r{i:05d}", "source": source} for i in range(n)]


def report(rows, B=200, seed=1):
    return build_report(rows, {"model": "t"}, B=B, seed=seed)


def test_perfect_predictor():
    reach = [True, False] * 50
    r = report(rows_of([0.999999 if x else 0.000001 for x in reach], reach))
    assert r["classification"]["auc"]["value"] == 1.0 and r["classification"]["log_loss"]["value"] < 1e-4
    assert r["classification"]["accuracy_at_0.5"]["value"] == 1.0 and r["classification"]["brier"]["value"] < 1e-6


def test_constant_predictor_auc_half():
    reach = [True, False, False, True] * 25
    r = report(rows_of([0.6] * 100, reach))
    assert r["classification"]["auc"]["value"] == 0.5
    assert r["classification"]["log_loss"]["value"] == pytest.approx(-(0.5 * math.log(0.6) + 0.5 * math.log(0.4)), abs=1e-5)


def test_hand_computed_metrics():
    # p = .9 .8 .7 .6 .4 .3 .2 .1 ; y = 1 1 0 1 0 1 0 0  -> positives {.9,.8,.6,.3}, negatives {.7,.4,.2,.1}
    ps = [0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1]
    ys = [True, True, False, True, False, True, False, False]
    r = report(rows_of(ps, ys))
    pairs = sum((a > b) for a in (0.9, 0.8, 0.6, 0.3) for b in (0.7, 0.4, 0.2, 0.1))   # 4+3+... = 13 of 16
    assert pairs == 13 and r["classification"]["auc"]["value"] == pytest.approx(13 / 16)
    assert r["classification"]["brier"]["value"] == pytest.approx(np.mean([(p - (1 if y else 0)) ** 2 for p, y in zip(ps, ys)]), abs=1e-6)
    ll = np.mean([-(math.log(p) if y else math.log(1 - p)) for p, y in zip(ps, ys)])
    assert r["classification"]["log_loss"]["value"] == pytest.approx(ll, abs=1e-6)
    assert r["classification"]["accuracy_at_0.5"]["value"] == pytest.approx(6 / 8)   # wrong: .7 (y=0) and .3 (y=1)
    assert r["classification"]["base_rate_true"] == 0.5 and r["classification"]["mean_p"] == pytest.approx(np.mean(ps), abs=1e-6)


def test_auc_ties_count_half():
    r = report(rows_of([0.5, 0.5, 0.5, 0.5], [True, False, True, False]))
    assert r["classification"]["auc"]["value"] == 0.5


def test_reliability_bins():
    ps = [0.0, 0.05, 0.1, 0.55, 0.95, 1.0, 1.0]
    ys = [False, False, False, True, True, True, False]
    bins = report(rows_of(ps, ys))["reliability"]
    assert [b["n"] for b in bins] == [2, 1, 0, 0, 0, 1, 0, 0, 0, 3]
    assert bins[9]["share_true"] == pytest.approx(2 / 3, abs=1e-6) and bins[9]["bin"].endswith("1.0]")  # p = 1.0 is in the last bin
    assert bins[0]["mean_p"] == pytest.approx(0.025)


def test_thresholds_top20_and_tie_rule():
    ps = [0.9, 0.7, 0.7, 0.7, 0.5, 0.5, 0.3, 0.3, 0.1, 0.1]
    econ = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    ts = [f"2026-01-01T00:{m:02d}:00Z" for m in (9, 8, 7, 6, 5, 4, 3, 2, 1, 0)]  # later rows have EARLIER timestamps
    rows = rows_of(ps, [True] * 10, econ=econ, ts=ts)
    e = {x["rule"]: x for x in report(rows)["economics"]}
    assert e["все сигналы (порог 0)"]["passed"] == 10 and e["все сигналы (порог 0)"]["mean_r"]["value"] == 5.5
    assert e["p ≥ 0.50"]["passed"] == 6 and e["p ≥ 0.50"]["sum_r"] == 21.0
    assert e["p ≥ 0.70"]["passed"] == 4 and e["p ≥ 0.65"]["passed"] == 4 and e["p ≥ 0.60"]["passed"] == 4
    # top 20 % of 10 = weight 2: p=.9 fully (1 row), the three tied p=.7 rows share the remaining weight 1 as 1/3 each:
    # mean R = (1.0 + (2 + 3 + 4) / 3) / 2 = 2.0 (timestamps play no role)
    top = e["верхние 20 % по p"]
    assert top["passed"] == 2 and top["mean_r"]["value"] == pytest.approx(2.0) and top["sum_r"] == pytest.approx(4.0)
    assert top["top20_detail"] == {"fully_included": 1, "partially_included": 3, "boundary_tie_size": 3,
                                   "boundary_fraction": pytest.approx(0.333333, abs=1e-6), "included_weight": 2.0}


def test_top20_ties_independent_of_order_time_and_id():
    rng = np.random.default_rng(3)
    ps = [0.8] * 3 + [0.6] * 40 + [0.4] * 57
    econ = list(rng.normal(size=100))
    groups = [f"g{i // 2}" for i in range(100)]
    base = rows_of(ps, [i % 2 == 0 for i in range(100)], econ=econ, groups=groups)
    perm = rng.permutation(100)
    # the same rows, but ids, timestamps and list order are shuffled among ALL rows (so also inside the boundary tie)
    shuffled = [dict(base[i], id=f"r{j:05d}", ts=f"2026-02-01T00:{(j * 7) % 60:02d}:00Z") for j, i in enumerate(perm)]
    inverted_ts = [dict(r, ts=f"2026-03-01T00:{59 - int(r['id'][1:]) % 60:02d}:00Z") for r in base]
    ref = report(base)["economics"][-1]
    # permuting which tied row has which time/id changes nothing as long as the multiset of (p, econ, group) is the same
    assert report(inverted_ts)["economics"][-1] == ref
    assert report(list(reversed(base)))["economics"][-1] == ref
    assert ref["passed"] == 20 and ref["top20_detail"]["fully_included"] == 3 and ref["top20_detail"]["partially_included"] == 40
    assert ref["top20_detail"]["boundary_fraction"] == pytest.approx(17 / 40)
    assert report(shuffled)["economics"][-1]["passed"] == 20


def test_top20_all_tied_equals_all_signals():
    rows = rows_of([0.7] * 30, [i % 2 == 0 for i in range(30)], econ=list(np.linspace(-1, 2, 30)), groups=[f"g{i // 3}" for i in range(30)])
    e = {x["rule"]: x for x in report(rows)["economics"]}
    top, allr = e["верхние 20 % по p"], e["все сигналы (порог 0)"]
    assert top["mean_r"]["value"] == pytest.approx(allr["mean_r"]["value"])
    assert top["mean_r"]["ci95"] == pytest.approx(allr["mean_r"]["ci95"])   # every bootstrap replica too
    assert top["diff_vs_all"]["value"] == pytest.approx(0.0, abs=1e-9)
    assert top["top20_detail"]["fully_included"] == 0 and top["top20_detail"]["boundary_tie_size"] == 30


def test_null_rows_in_economics_not_in_classification():
    rows = rows_of([0.9, 0.8, 0.2, 0.7], [True, False, None, None], econ=[1.0, -1.0, 5.0, 3.0])
    r = report(rows)
    assert r["classification"]["n"] == 2 and r["header"]["n_null"] == 2 and r["header"]["n_without_null"] == 2
    assert r["economics"][0]["passed"] == 4 and r["economics"][0]["mean_r"]["value"] == pytest.approx(2.0)    # nulls included
    assert r["null_rows"]["n"] == 2 and r["null_rows"]["mean_r"]["value"] == pytest.approx(4.0)
    assert r["null_rows"]["passed_by_rule"]["p ≥ 0.70"] == 1


def test_bootstrap_deterministic_for_a_seed():
    rng = np.random.default_rng(0)
    rows = rows_of(list(rng.random(200)), [bool(x) for x in rng.random(200) < 0.5], econ=list(rng.normal(size=200)), groups=[f"g{i // 4}" for i in range(200)])
    assert report(rows, seed=5) == report(rows, seed=5) and report(rows, seed=5) != report(rows, seed=6)


def test_bootstrap_resamples_groups_not_rows():
    # two groups with very different means: resampling GROUPS gives a wide interval, resampling rows a narrow one
    rows = rows_of([0.5] * 200, [True] * 200, econ=[1.0] * 100 + [-1.0] * 100, groups=["a"] * 100 + ["b"] * 100)
    grouped = report(rows, B=400)["economics"][0]["mean_r"]["ci95"]
    assert grouped[1] - grouped[0] > 1.5                       # draws like (a,a)=+1, (b,b)=-1, (a,b)=0
    rows_as_groups = rows_of([0.5] * 200, [True] * 200, econ=[1.0] * 100 + [-1.0] * 100)   # every row its own group
    per_row = report(rows_as_groups, B=400)["economics"][0]["mean_r"]["ci95"]
    assert per_row[1] - per_row[0] < 0.4
    prep = Prepared(rows)
    counts = prep.bootstrap_stats(50, 1)["pass@0.00"]
    assert set(np.unique(counts)) == {200.0}   # total weight of a resample of 2 equal-size groups is always 200


def test_honesty_check_random_p_on_realistic_shape():
    rng = np.random.default_rng(42)
    n, groups = 3000, 1000
    reach = [True if x < 0.48 else (False if x < 0.9 else None) for x in rng.random(n)]
    econ = [float(v) for v in rng.choice([-1.0, 0.0, 0.3, 1.5], size=n, p=[0.55, 0.2, 0.1, 0.15])]
    rows = rows_of(list(rng.random(n)), reach, econ=econ, groups=[f"g{int(i)}" for i in rng.integers(0, groups, n)])
    r = report(rows, B=500)
    check = honesty_check(r)
    assert check["passed"], check
    lo, hi = r["classification"]["auc"]["ci95"]
    assert lo < 0.5 < hi and abs(r["classification"]["auc"]["value"] - 0.5) < 0.05
    assert all(e["diff_vs_all"]["ci99"][0] <= 0 <= e["diff_vs_all"]["ci99"][1] for e in r["economics"][1:])


def test_honesty_check_flags_a_leak():
    rng = np.random.default_rng(1)
    reach = [bool(x) for x in rng.random(1000) < 0.5]
    rows = rows_of([0.7 if y else 0.3 for y in reach], reach, econ=[1.0 if y else -1.0 for y in reach])   # p leaks the label
    assert not honesty_check(report(rows))["passed"]


def test_paired_difference_to_all_signals():
    ps = [0.9, 0.8, 0.2, 0.1] * 50
    econ = [1.0, 1.0, -1.0, -1.0] * 50
    rows = rows_of(ps, [True, True, False, False] * 50, econ=econ, groups=[f"g{i // 4}" for i in range(200)])
    e = {x["rule"]: x for x in report(rows, B=300)["economics"]}
    d = e["p ≥ 0.60"]["diff_vs_all"]
    assert d["value"] == pytest.approx(1.0 - 0.0) and d["ci99"][0] <= d["value"] <= d["ci99"][1]
    assert "diff_vs_all" not in e["все сигналы (порог 0)"]
    assert core.flags(report(rows, B=300))["auc_interval_excludes_0.5"] is True
