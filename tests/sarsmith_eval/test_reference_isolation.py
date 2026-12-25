"""The same parent in two design problems must not share references.

One molecule is a popular starting point: the same parent appears in different papers, different
episodes and under different objectives. Each of those is a SEPARATE design problem with its own
right answers. If the reference sets are keyed by parent alone, the two collapse into one and a
model is credited for recovering a product belonging to the other paper's problem -- a hit it was
never asked to make. That inflates Hit/Recall silently, with no error and no missing data, which
is why it needs a regression test rather than review.

Companion to the CLI parent-key lookup correction: the lookup now resolves the query-specific
reference set, so a key collision upstream would quietly hand it the wrong one.
"""
from __future__ import annotations

import pytest

from src.covalentformer_eval.references.build import build_reference_sets


PARENT = "CC(=O)Nc1ccccc1"          # one parent, reused across unrelated programmes
PROD_X = "CC(=O)Nc1ccc(F)cc1"       # paper X's product
PROD_Y = "CC(=O)Nc1ccc(Cl)cc1"      # paper Y's product


def _rows_two_papers():
    return [
        {"paper_id": "paper_X", "episode_uid": "epX", "pair_uid": "pX",
         "parent_key": PARENT, "product_key": PROD_X, "objective_id": "obj_X"},
        {"paper_id": "paper_Y", "episode_uid": "epY", "pair_uid": "pY",
         "parent_key": PARENT, "product_key": PROD_Y, "objective_id": "obj_Y"},
    ]


def test_same_parent_different_papers_do_not_share_direct_references():
    """Two papers, one shared parent: neither may carry the other's product in D."""
    sets = build_reference_sets(_rows_two_papers(), paper_key="paper_id")
    assert len(sets) == 2, f"expected one query per paper, got {sorted(sets)}"

    by_paper = {rs.paper_id: rs for rs in sets.values()}
    assert by_paper["paper_X"].D == {PROD_X}
    assert by_paper["paper_Y"].D == {PROD_Y}
    # The actual contamination: Y's answer showing up as X's.
    assert PROD_Y not in by_paper["paper_X"].D
    assert PROD_X not in by_paper["paper_Y"].D


def test_same_parent_different_episodes_keep_separate_episode_references():
    """E is the episode's products. Two episodes on one parent stay two design problems."""
    sets = build_reference_sets(_rows_two_papers(), paper_key="paper_id")
    by_paper = {rs.paper_id: rs for rs in sets.values()}
    assert by_paper["paper_X"].E == {PROD_X}
    assert by_paper["paper_Y"].E == {PROD_Y}


def test_same_parent_different_objectives_are_distinct_queries():
    """Same paper, same parent, two approved objectives: still two problems."""
    rows = [
        {"paper_id": "paper_Z", "episode_uid": "ep1", "pair_uid": "p1",
         "parent_key": PARENT, "product_key": PROD_X, "objective_id": "potency"},
        {"paper_id": "paper_Z", "episode_uid": "ep2", "pair_uid": "p2",
         "parent_key": PARENT, "product_key": PROD_Y, "objective_id": "selectivity"},
    ]
    sets = build_reference_sets(rows, goal_key="objective_id", paper_key="paper_id")
    assert len(sets) == 2
    ds = {frozenset(rs.D) for rs in sets.values()}
    assert ds == {frozenset({PROD_X}), frozenset({PROD_Y})}, ds


def test_query_ids_are_unique_per_design_problem():
    """Distinct problems get distinct query ids; a collision is what caused the contamination."""
    sets = build_reference_sets(_rows_two_papers(), paper_key="paper_id")
    qids = [rs.query_id for rs in sets.values()]
    assert len(set(qids)) == len(qids) == 2, qids


def test_without_paper_key_the_collision_is_explicit_not_silent():
    """Legacy behaviour is preserved, but a cross-paper parent must not merge unnoticed.

    Callers that do not supply ``paper_key`` keep one query per (parent, goal). That is only safe
    when parents do not span papers, so the builder records the papers it merged rather than
    discarding the fact.
    """
    sets = build_reference_sets(_rows_two_papers())
    assert len(sets) == 1
    rs = next(iter(sets.values()))
    # The merge happened; it must at least be visible to the caller.
    assert rs.merged_papers == {"paper_X", "paper_Y"}, rs.merged_papers


def test_single_paper_parent_reports_no_merge():
    rows = [{"paper_id": "paper_X", "episode_uid": "epX", "pair_uid": "pX",
             "parent_key": PARENT, "product_key": PROD_X}]
    rs = next(iter(build_reference_sets(rows).values()))
    assert not rs.merged_papers
