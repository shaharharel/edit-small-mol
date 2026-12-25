"""Tests for group construction and split assignment.

These are the leakage tests. The split is the one artifact where a quiet bug invalidates every
downstream number, so each spec §2 requirement gets an explicit case:

* a molecule may not appear in two partitions, in any role;
* a component is never split to hit a percentage target;
* reserved papers drag their whole component into test;
* parent/product crossover and reversed comparisons are detected;
* the assignment is deterministic under the fixed seed and input order.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.covalentformer_eval.splits.assign import (  # noqa: E402
    SEED,
    assign_split,
    verify_no_leakage,
)
from src.covalentformer_eval.splits.groups import (  # noqa: E402
    build_group_graph,
    component_report,
)


def row(paper, parent, product):
    return {"paper_id": paper, "parent_key": parent, "product_key": product}


def test_shared_product_links_papers():
    """Cross-partition product reuse is the leak the spec names first."""
    g = build_group_graph([row("p1", "A", "X"), row("p2", "B", "X")])
    comps = g.components()
    assert len(comps) == 1 and comps[0] == {"p1", "p2"}
    assert "shared_product" in g.reasons_within(comps[0])


def test_shared_parent_links_papers():
    g = build_group_graph([row("p1", "A", "X"), row("p2", "A", "Y")])
    assert g.components() == [{"p1", "p2"}]
    assert "shared_parent" in g.reasons_within({"p1", "p2"})


def test_parent_product_crossover_detected():
    """p2's parent was p1's product: p2's query starts from a molecule p1 already taught."""
    g = build_group_graph([row("p1", "A", "M"), row("p2", "M", "Z")])
    assert g.components() == [{"p1", "p2"}]
    assert "parent_product_crossover" in g.reasons_within({"p1", "p2"})


def test_reversed_comparison_detected():
    g = build_group_graph([row("p1", "A", "B"), row("p2", "B", "A")])
    reasons = g.reasons_within({"p1", "p2"})
    assert "reversed_comparison" in reasons


def test_unrelated_papers_stay_separate():
    g = build_group_graph([row("p1", "A", "X"), row("p2", "B", "Y")])
    comps = g.components()
    assert len(comps) == 2


def test_no_similarity_edges_are_invented():
    """Spec §2 forbids inferring series from similarity. Near-identical keys must not merge."""
    g = build_group_graph([row("p1", "CCCCO", "CCCCCO"), row("p2", "CCCCCO2", "CCCCCCO")])
    assert len(g.components()) == 2


def test_duplicate_readings_are_linked():
    g = build_group_graph([row("p1", "A", "X"), row("p2", "B", "Y")],
                          duplicate_pairs=[("p1", "p2")])
    assert g.components() == [{"p1", "p2"}]
    assert "duplicate_reading" in g.reasons_within({"p1", "p2"})


def test_confirmed_series_link_is_explicit_only():
    g = build_group_graph([row("p1", "A", "X"), row("p2", "B", "Y")],
                          series_links=[("p1", "p2")])
    assert "confirmed_series" in g.reasons_within({"p1", "p2"})


# ---- assignment ---------------------------------------------------------------


def _many_components(n):
    return [{f"paper{i}"} for i in range(n)]


def test_split_is_deterministic():
    comps = _many_components(100)
    a = assign_split(comps).assignment
    b = assign_split(list(reversed(comps))).assignment
    assert a == b, "assignment must not depend on input order"


def test_split_hits_targets_on_singletons():
    res = assign_split(_many_components(1000))
    frac = res.report["achieved_fractions"]
    assert frac["train"] == pytest.approx(0.75, abs=0.02)
    assert frac["validation"] == pytest.approx(0.10, abs=0.02)
    assert frac["test"] == pytest.approx(0.15, abs=0.02)


def test_component_is_never_split():
    comps = [{"a", "b", "c", "d"}] + _many_components(20)
    res = assign_split(comps)
    parts = {res.assignment[p] for p in ("a", "b", "c", "d")}
    assert len(parts) == 1


def test_reserved_paper_drags_its_component_to_test():
    comps = [{"mol1", "friend1", "friend2"}] + _many_components(30)
    res = assign_split(comps, reserved_test={"mol1": "mol1_program"})
    assert res.assignment["mol1"] == "test"
    assert res.assignment["friend1"] == "test"
    assert res.assignment["friend2"] == "test"
    assert res.report["forced_reasons"] == {"mol1_program": 1}


def test_reservation_conflict_resolves_to_test_and_is_reported():
    comps = [{"x", "y"}] + _many_components(20)
    res = assign_split(comps,
                       reserved_test={"x": "historical_program"},
                       reserved_val={"y": "intervention_case"})
    assert res.assignment["x"] == res.assignment["y"] == "test"
    assert len(res.report["reservation_conflicts"]) == 1
    assert res.report["reservation_conflicts"][0]["resolved_to"] == "test"


def test_giant_component_distortion_is_reported_not_hidden():
    """Integrity outranks percentages; a dominating component must be disclosed."""
    comps = [set(f"big{i}" for i in range(80))] + _many_components(20)
    res = assign_split(comps)
    assert any(res.report["deviation_over_5pp"].values())
    assert res.report["largest_component"] == 80


def test_small_partitions_are_not_starved():
    comps = [{"a", "b", "c"}, {"d", "e"}] + _many_components(40)
    res = assign_split(comps)
    for part in ("train", "validation", "test"):
        assert res.report["counts"][part] > 0


def test_seed_is_the_specified_one():
    assert SEED == 20261222
    assert assign_split(_many_components(10)).report["seed"] == 20261222


# ---- leakage verification -----------------------------------------------------


def test_verify_no_leakage_passes_on_grouped_split():
    rows = [row("p1", "A", "X"), row("p2", "B", "X"), row("p3", "C", "Y")]
    g = build_group_graph(rows)
    res = assign_split(g.components())
    chk = verify_no_leakage(res, rows)
    assert chk["clean"] is True
    assert chk["molecules_in_multiple_partitions_any_role"] == 0


def test_verify_no_leakage_catches_a_missed_edge():
    """If grouping missed a shared product, the independent check must fail."""
    rows = [row("p1", "A", "X"), row("p2", "B", "X")]
    bad = assign_split([{"p1"}, {"p2"}])          # deliberately ungrouped
    # force them apart to simulate the leak
    bad.assignment["p1"], bad.assignment["p2"] = "train", "test"
    chk = verify_no_leakage(bad, rows)
    assert chk["clean"] is False
    assert chk["products_in_multiple_partitions"] == 1


def test_verify_counts_unassigned_rows():
    rows = [row("ghost", "A", "X")]
    res = assign_split([{"p1"}])
    chk = verify_no_leakage(res, rows)
    assert chk["rows_with_unassigned_paper"] == 1


def test_component_report_shape():
    rows = [row(f"p{i}", f"A{i}", f"X{i}") for i in range(10)]
    rows.append(row("p0", "A1", "X1"))            # link p0 to p1
    g = build_group_graph(rows)
    rep = component_report(g)
    assert rep["n_papers"] == 10
    assert rep["largest_component"] >= 2
    assert "shared_parent" in rep["edge_reason_totals"] or \
           "shared_product" in rep["edge_reason_totals"]


def test_a_nan_key_is_refused_rather_than_forming_a_clique():
    """nan is truthy, so ``if par:`` admitted it and every unresolved row joined one
    group. Measured on D5K before the caller was fixed: largest component 1,181
    publications, 25.0% of the corpus, split dragged to 0.677/0.028/0.295."""
    import math
    import pytest
    from covalentformer_eval.splits.groups import build_group_graph
    rows = [row("p1", "A", "X"), row("p2", "B", "Y"), row("p3", "C", "Z")]
    for r in rows[1:]:
        r["parent_key"] = math.nan
    with pytest.raises(TypeError, match="canonical string key"):
        build_group_graph(rows)
    # None is the correct way to say "unresolved", and it must NOT group anything.
    for r in rows[1:]:
        r["parent_key"] = None
    g = build_group_graph(rows)
    assert all("shared_parent" not in reasons for reasons in g.edges.values()), \
        "None must mean unresolved, never a key that groups papers together"
    assert len(g.components()) == 3, "three papers sharing nothing must stay separate"
