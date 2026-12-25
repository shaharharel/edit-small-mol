"""Tests for D/S/P reference construction.

The cases that matter are the ones where a plausible-looking shortcut would inflate a score:
substituting the paper set for a missing series, repairing a nesting violation, or leaving the
parent in its own reference set.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.covalentformer_eval.references.build import (  # noqa: E402
    ReferenceSets,
    build_reference_sets,
    coverage_report,
    validate_nesting,
)


def row(paper, parent, product, series=None, objective=None, uid=None):
    r = {"paper_id": paper, "parent_key": parent, "product_key": product}
    if series:
        r["series_id"] = series
    if objective:
        r["objective_id"] = objective
    if uid:
        r["pair_uid"] = uid
    return r


def test_direct_set_collects_products_of_the_parent():
    sets = build_reference_sets([row("p1", "X", "A"), row("p1", "X", "B")])
    assert sets["X"].D == {"A", "B"}


def test_parent_is_removed_from_every_level():
    """A copy-the-input generator must not score."""
    sets = build_reference_sets(
        [row("p1", "X", "A"), row("p1", "X", "X")],
        series_members={"s1": {"A", "X"}},
        paper_products={"p1": {"A", "X", "C"}},
    )
    q = sets["X"]
    assert "X" not in q.D
    assert q.P is not None and "X" not in q.P


def test_missing_series_is_unavailable_not_empty():
    """Spec §2: no series label means unavailable. The paper set must NOT stand in."""
    sets = build_reference_sets([row("p1", "X", "A")], paper_products={"p1": {"A", "C"}})
    q = sets["X"]
    assert q.S is None
    assert q.P == {"A", "C"}
    assert q.expands_beyond_direct is None


def test_series_requires_reviewed_membership():
    """A series id with no supplied membership does not conjure a series set."""
    sets = build_reference_sets([row("p1", "X", "A", series="s1")], series_members={})
    q = sets["X"]
    assert q.S is None
    assert any("no reviewed membership" in n for n in q.notes)


def test_series_set_from_reviewed_membership():
    sets = build_reference_sets(
        [row("p1", "X", "A", series="s1")],
        series_members={"s1": {"A", "B", "C"}},
    )
    q = sets["X"]
    assert q.S == {"A", "B", "C"}
    assert q.sources["S"] == {"s1"}
    assert q.expands_beyond_direct is True


def test_series_equal_to_direct_reports_no_expansion():
    sets = build_reference_sets(
        [row("p1", "X", "A")],
        series_members={"s1": {"A"}},
    )
    # no series_id on the row, so S is unavailable; build one explicitly instead
    q = ReferenceSets("X", "X", D={"A"}, S={"A"})
    assert q.expands_beyond_direct is False


def test_nesting_violation_is_reported_not_repaired():
    """Spec §2: never add products solely to satisfy D ⊆ S ⊆ P."""
    q = ReferenceSets("X", "X", D={"A", "B"}, S={"A"}, P={"A", "B"})
    problems = validate_nesting(q)
    assert problems and "absent from the series set" in problems[0]
    assert q.S == {"A"}, "validate_nesting must not mutate the sets"


def test_cross_paper_series_flagged_as_non_nested():
    """A legitimate cross-paper series has members outside the paper set."""
    q = ReferenceSets("X", "X", D={"A"}, S={"A", "Z"}, P={"A"})
    problems = validate_nesting(q)
    assert any("non-nested" in p for p in problems)


def test_clean_nesting_has_no_problems():
    q = ReferenceSets("X", "X", D={"A"}, S={"A", "B"}, P={"A", "B", "C"})
    assert validate_nesting(q) == []


def test_goal_keyed_queries_are_separate():
    """Mode B groups by parent AND curated objective."""
    sets = build_reference_sets(
        [row("p1", "X", "A", objective="g1"), row("p1", "X", "B", objective="g2")],
        goal_key="objective_id",
    )
    assert set(sets) == {"X||g1", "X||g2"}
    assert sets["X||g1"].D == {"A"}
    assert sets["X||g2"].D == {"B"}


def test_different_product_same_parent_is_still_direct():
    """Spec §2: a different reported product from the same parent can be a direct hit."""
    sets = build_reference_sets([row("p1", "X", "A"), row("p2", "X", "B")])
    assert sets["X"].D == {"A", "B"}


def test_sources_are_retained():
    sets = build_reference_sets(
        [row("p1", "X", "A", series="s1", uid="pair7")],
        series_members={"s1": {"A", "B"}},
        paper_products={"p1": {"A", "B"}},
    )
    q = sets["X"]
    assert q.sources["D"] == {"pair7"}
    assert q.sources["S"] == {"s1"}
    assert q.sources["P"] == {"p1"}


def test_coverage_report_states_denominators():
    sets = [
        ReferenceSets("q1", "X", D={"A"}, S={"A", "B"}, P={"A", "B", "C"}),
        ReferenceSets("q2", "Y", D={"D"}, S=None, P={"D", "E"}),
        ReferenceSets("q3", "Z", D={"F"}, S={"F"}, P={"F"}),
    ]
    rep = coverage_report(sets)
    assert rep["n_queries"] == 3
    assert rep["n_with_series"] == 2
    assert rep["n_without_series_unavailable"] == 1
    assert rep["n_series_expands_beyond_direct"] == 1
    assert rep["pct_real_expansion_beyond_D"] == pytest.approx(50.0)
    assert rep["median_reference_size"]["D"] == 1


def test_coverage_warns_when_series_never_expands():
    sets = [ReferenceSets("q1", "X", D={"A"}, S={"A"}, P={"A"})]
    rep = coverage_report(sets)
    assert rep["warning_if_no_expansion"] is not None
    assert "no claim of broader recovery" in rep["warning_if_no_expansion"]
