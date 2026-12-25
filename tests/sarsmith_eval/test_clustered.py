"""Macro aggregation and clustered confidence intervals (spec §6, item 9)."""
import pytest
from src.covalentformer_eval.stats.paired import (
    StatsError, macro_by_cluster, clustered_bootstrap_ci, clustered_permutation_test,
    compare_clustered,
)

# One prolific paper (p1, 8 queries) and three sparse ones. The prolific paper carries the effect.
CLUSTERS = {}
for i in range(8):
    CLUSTERS[f"q{i}"] = "p1"
for j, q in enumerate(["qa", "qb", "qc"]):
    CLUSTERS[q] = f"p{j+2}"

def _scores(prolific, sparse):
    d = {f"q{i}": prolific for i in range(8)}
    d.update({q: sparse for q in ("qa", "qb", "qc")})
    return d

def test_macro_counts_each_paper_once():
    m = macro_by_cluster(_scores(1.0, 0.0), CLUSTERS)
    assert m == {"p1": 1.0, "p2": 0.0, "p3": 0.0, "p4": 0.0}

def test_macro_excludes_unavailable_rather_than_zeroing_it():
    s = _scores(1.0, 0.0)
    s["q0"] = None
    m = macro_by_cluster(s, CLUSTERS)
    assert m["p1"] == 1.0, "a None must shrink the denominator, not drag the mean toward zero"

def test_cluster_with_no_scored_query_is_none_not_zero():
    s = {q: None for q in CLUSTERS}
    assert macro_by_cluster(s, CLUSTERS)["p1"] is None

def test_unclustered_query_is_refused():
    with pytest.raises(StatsError):
        macro_by_cluster({"orphan": 1.0}, CLUSTERS)

def test_macro_and_micro_diverge_when_one_paper_carries_the_effect():
    a, b = _scores(1.0, 0.0), _scores(0.0, 0.0)
    r = compare_clustered(a, b, CLUSTERS)
    # micro: 8 of 11 queries differ by 1 -> ~0.73. macro: 1 of 4 papers differs -> 0.25.
    assert r["micro_mean_diff"] == pytest.approx(8 / 11)
    assert r["macro_mean_diff"] == pytest.approx(0.25)
    assert r["micro_mean_diff"] > r["macro_mean_diff"]

def test_clustered_interval_is_wider_than_the_effect_from_one_paper():
    a, b = _scores(1.0, 0.0), _scores(0.0, 0.0)
    lo, hi = clustered_bootstrap_ci({q: a[q] - b[q] for q in a}, CLUSTERS, n_boot=2000)
    assert lo <= 0.0 <= hi, "with 1 of 4 papers driving it, zero must stay inside the interval"

def test_clustered_p_is_not_significant_for_a_single_paper_effect():
    a, b = _scores(1.0, 0.0), _scores(0.0, 0.0)
    p = clustered_permutation_test({q: a[q] - b[q] for q in a}, CLUSTERS, n_perm=2000)
    assert p > 0.05

def test_consistent_effect_across_papers_moves_the_interval_off_zero():
    a, b = _scores(1.0, 1.0), _scores(0.0, 0.0)
    r = compare_clustered(a, b, CLUSTERS, n_boot=2000, n_perm=5000)
    assert r["macro_mean_diff"] == pytest.approx(1.0)
    assert r["clustered_ci"][0] > 0.0, "a consistent effect must exclude zero"

def test_few_clusters_cannot_reach_significance_at_all():
    """With 4 papers the sign-flip test has 2**4 assignments, so p cannot go below ~2/17.

    This is a property of the design, not a defect: four papers are not enough to establish a
    corpus-level effect however large and consistent it looks. A query-level test on the same data
    would have happily returned p < 0.001 off 11 queries, which is exactly the overstatement
    clustering exists to prevent. Significance here requires more PAPERS, not more queries.
    """
    a, b = _scores(1.0, 1.0), _scores(0.0, 0.0)
    p = clustered_permutation_test({q: a[q] - b[q] for q in a}, CLUSTERS, n_perm=20000)
    assert p == pytest.approx(2 / 17, abs=0.02)
    assert p > 0.05

def test_more_clusters_do_reach_significance():
    many = {f"r{i}": f"paper{i}" for i in range(12)}
    a = {q: 1.0 for q in many}
    b = {q: 0.0 for q in many}
    r = compare_clustered(a, b, many, n_boot=2000, n_perm=5000)
    assert r["clustered_p"] < 0.01 and r["clustered_ci"][0] > 0.0

def test_single_cluster_is_unavailable_not_a_fake_interval():
    one = {"q0": "only"}
    r = compare_clustered({"q0": 1.0}, {"q0": 0.0}, one)
    assert r["clustered_ci"] is None and r["clustered_p"] is None
    assert "at least 2 clusters" in r["clustered_unavailable_reason"]

def test_resampling_is_reproducible():
    a, b = _scores(1.0, 0.0), _scores(0.0, 0.0)
    d = {q: a[q] - b[q] for q in a}
    assert clustered_bootstrap_ci(d, CLUSTERS, n_boot=500) == \
           clustered_bootstrap_ci(d, CLUSTERS, n_boot=500)
