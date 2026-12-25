"""Tests for Section 6 paired statistics and failure accounting."""
import math
import pytest
from src.covalentformer_eval.stats.paired import (
    StatsError, score_or_zero, paired_vector, bootstrap_ci, permutation_test,
    compare, proportion_ci, holm_bonferroni, failure_accounting,
)

# --- NA vs failure: the distinction the whole section rests on ------------------
def test_na_is_none_not_zero():
    assert score_or_zero(None, na=True) is None
    assert score_or_zero(0.5, na=True) is None

def test_generation_failure_is_zero_not_na():
    """A method asked and returning nothing must stay in the denominator."""
    assert score_or_zero(None, na=False) == 0.0

def test_real_score_passes_through():
    assert score_or_zero(0.42, na=False) == 0.42

def test_na_dropped_symmetrically():
    a = {"q1": 0.8, "q2": 0.5}
    b = {"q1": 0.2, "q2": 0.9}
    va, vb, n_na, _ = paired_vector(a, b, na={"q2": True})
    assert n_na == 1 and va == [0.8] and vb == [0.2]

def test_failure_counted_not_dropped():
    a = {"q1": 0.8, "q2": None}
    b = {"q1": 0.4, "q2": 0.6}
    va, vb, _, n_fail = paired_vector(a, b)
    assert n_fail == 1 and va == [0.8, 0.0] and len(va) == 2

def test_union_not_intersection():
    """A query one method answered and the other never attempted is a real difference."""
    a = {"q1": 0.9, "q2": 0.9}
    b = {"q1": 0.1}
    va, vb, _, _ = paired_vector(a, b)
    assert len(va) == 2 and vb == [0.1, 0.0]

# --- equal budgets ---------------------------------------------------------------
def test_unequal_budgets_rejected():
    with pytest.raises(StatsError, match="unequal budgets"):
        compare({"q1": 0.5}, {"q1": 0.4}, budget_a=10, budget_b=100)

def test_equal_budgets_ok():
    r = compare({"q1": 0.5, "q2": 0.6}, {"q1": 0.4, "q2": 0.3},
                budget_a=10, budget_b=10, n_boot=200, n_perm=200)
    assert r.n_pairs == 2

def test_budgets_optional():
    r = compare({"q1": 0.5, "q2": 0.2}, {"q1": 0.4, "q2": 0.1}, n_boot=200, n_perm=200)
    assert r.n_pairs == 2

def test_all_na_raises():
    with pytest.raises(StatsError, match="no scoreable paired queries"):
        compare({"q1": 0.5}, {"q1": 0.4}, na={"q1": True})

# --- bootstrap -------------------------------------------------------------------
def test_bootstrap_brackets_the_mean():
    d = [0.1, 0.2, 0.15, 0.12, 0.18, 0.11, 0.19, 0.14]
    lo, hi = bootstrap_ci(d, n_boot=2000)
    assert lo <= sum(d)/len(d) <= hi

def test_bootstrap_is_deterministic():
    d = [0.1, -0.2, 0.3, 0.05]
    assert bootstrap_ci(d, n_boot=500) == bootstrap_ci(d, n_boot=500)

def test_bootstrap_empty_is_nan():
    lo, hi = bootstrap_ci([])
    assert math.isnan(lo) and math.isnan(hi)

def test_bootstrap_single_point():
    assert bootstrap_ci([0.3]) == (0.3, 0.3)

def test_clear_effect_excludes_zero():
    a = {f"q{i}": 0.9 for i in range(40)}
    b = {f"q{i}": 0.1 for i in range(40)}
    r = compare(a, b, n_boot=2000, n_perm=2000)
    assert r.ci_low > 0 and r.significant

def test_no_effect_includes_zero():
    a = {f"q{i}": 0.5 for i in range(40)}
    b = {f"q{i}": 0.5 for i in range(40)}
    r = compare(a, b, n_boot=2000, n_perm=2000)
    assert r.ci_low <= 0 <= r.ci_high and not r.significant

# --- permutation -----------------------------------------------------------------
def test_permutation_never_returns_exactly_zero():
    """(b+1)/(n+1) cannot be 0: a finite resample cannot prove p=0."""
    d = [1.0] * 50
    assert permutation_test(d, n_perm=500) > 0

def test_permutation_null_is_large():
    d = [0.1, -0.1, 0.1, -0.1, 0.05, -0.05]
    assert permutation_test(d, n_perm=2000) > 0.2

def test_permutation_deterministic():
    d = [0.2, -0.1, 0.3]
    assert permutation_test(d, n_perm=500) == permutation_test(d, n_perm=500)

def test_permutation_empty_is_nan():
    assert math.isnan(permutation_test([]))

# --- win/loss bookkeeping ----------------------------------------------------------
def test_wins_ties_counted():
    a = {"q1": 0.9, "q2": 0.1, "q3": 0.5}
    b = {"q1": 0.1, "q2": 0.9, "q3": 0.5}
    r = compare(a, b, n_boot=200, n_perm=200)
    assert (r.n_wins_a, r.n_wins_b, r.n_ties) == (1, 1, 1)

def test_counts_sum_to_pairs():
    a = {f"q{i}": i/10 for i in range(10)}
    b = {f"q{i}": (10-i)/10 for i in range(10)}
    r = compare(a, b, n_boot=200, n_perm=200)
    assert r.n_wins_a + r.n_wins_b + r.n_ties == r.n_pairs

def test_failure_lowers_the_mean():
    """The whole point of keeping failures: they must cost the method."""
    full = compare({"q1": 0.8, "q2": 0.8}, {"q1": 0.4, "q2": 0.4}, n_boot=200, n_perm=200)
    part = compare({"q1": 0.8, "q2": None}, {"q1": 0.4, "q2": 0.4}, n_boot=200, n_perm=200)
    assert part.mean_a < full.mean_a
    assert part.n_failures_scored_zero == 1

# --- proportion CI -------------------------------------------------------------------
def test_wilson_within_unit_interval():
    for s, n in [(0, 10), (10, 10), (1, 100), (50, 100)]:
        lo, hi = proportion_ci(s, n)
        assert 0.0 <= lo <= hi <= 1.0

def test_wilson_zero_successes_excludes_negative():
    lo, hi = proportion_ci(0, 30)
    assert lo == 0.0 and hi > 0

def test_wilson_empty_is_nan():
    lo, hi = proportion_ci(0, 0)
    assert math.isnan(lo) and math.isnan(hi)

def test_wilson_narrows_with_n():
    _, hi_small = proportion_ci(5, 10)
    _, hi_big = proportion_ci(500, 1000)
    assert (hi_big - 0.5) < (hi_small - 0.5)

# --- multiplicity -----------------------------------------------------------------------
def test_holm_preserves_raw_pvalues():
    out = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.2})
    assert out["a"]["p_raw"] == 0.01 and out["c"]["p_raw"] == 0.2

def test_holm_adjusted_at_least_raw():
    out = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.2})
    assert all(v["p_adjusted"] >= v["p_raw"] for v in out.values())

def test_holm_is_monotone():
    out = holm_bonferroni({"a": 0.001, "b": 0.01, "c": 0.5})
    adj = [out[k]["p_adjusted"] for k in sorted(out, key=lambda k: out[k]["rank"])]
    assert adj == sorted(adj)

def test_holm_rejects_strong_effect_only():
    out = holm_bonferroni({"a": 0.0001, "b": 0.3, "c": 0.4})
    assert out["a"]["reject"] and not out["b"]["reject"]

# --- failure accounting --------------------------------------------------------------
def test_accounting_separates_failed_absent_and_na():
    per = {"m1": {"q1": 0.5, "q2": None}, "m2": {"q1": 0.4}}
    acc = failure_accounting(per, na={"q3": True})
    assert acc["m1"]["answered"] == 1
    assert acc["m1"]["failed_scored_zero"] == 1
    assert acc["m2"]["absent_scored_zero"] == 1
    assert acc["m1"]["na_excluded"] == 1

def test_accounting_rows_sum_to_queries():
    per = {"m1": {"q1": 0.5, "q2": None}, "m2": {"q1": 0.4}}
    acc = failure_accounting(per, na={"q3": True})
    for v in acc.values():
        assert v["answered"] + v["failed_scored_zero"] + v["absent_scored_zero"] + v["na_excluded"] == v["queries"]
