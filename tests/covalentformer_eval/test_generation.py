"""Tests for the generation leakage boundary.

Each test is a way the benchmark could be silently handed its own answer.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.covalentformer_eval.generation.interface import (  # noqa: E402
    LeakageRefusal,
    Mode,
    audit_queries,
    build_query,
    check_field_allowlist,
    check_goal_does_not_leak,
)

PARENT = "C=CC(=O)Nc1ccc(Nc2nccc(-c3cccnc3)n2)cc1"
PRODUCT_KEY = "C=CC(=O)Nc1ccc(Nc2nccc(-c3ccc(F)nc3)n2)cc1"


# ---- field allowlist ---------------------------------------------------------


def test_plain_query_passes_allowlist():
    check_field_allowlist({"parent_smiles": PARENT, "query_id": "q1", "mode": "A"})


@pytest.mark.parametrize("bad", [
    "change_quote", "objective_quote", "value_before", "endpoint", "units",
    "observed_direction", "fold_change", "doi", "title", "table_ref", "interpretation",
])
def test_every_evidence_field_is_refused(bad):
    with pytest.raises(LeakageRefusal, match="refused fields"):
        check_field_allowlist({"parent_smiles": PARENT, bad: "anything"})


def test_the_product_itself_is_refused():
    with pytest.raises(LeakageRefusal):
        check_field_allowlist({"parent_smiles": PARENT, "product_smiles": PRODUCT_KEY})


def test_paper_text_is_refused():
    with pytest.raises(LeakageRefusal):
        check_field_allowlist({"parent_smiles": PARENT, "paper_text": "In this work..."})


def test_unknown_field_is_refused_not_ignored():
    """A new field must be added deliberately, not inherited by accident."""
    with pytest.raises(LeakageRefusal, match="not on the generation allowlist"):
        check_field_allowlist({"parent_smiles": PARENT, "some_new_feature": 1})


# ---- goal screening ----------------------------------------------------------


def test_goal_containing_the_product_is_refused():
    with pytest.raises(LeakageRefusal, match="product structure"):
        check_goal_does_not_leak(f"make {PRODUCT_KEY}", product_keys=[PRODUCT_KEY])


def test_goal_that_is_a_structure_is_refused():
    with pytest.raises(LeakageRefusal, match="molecular structure"):
        check_goal_does_not_leak(PRODUCT_KEY, product_keys=[])


def test_goal_quoting_the_paper_is_refused():
    quote = "we sought to improve metabolic stability by blocking the site of oxidation"
    with pytest.raises(LeakageRefusal, match="verbatim"):
        check_goal_does_not_leak(quote, quote_corpus=[quote])


def test_short_overlap_is_not_treated_as_a_quote():
    """A 24-char threshold stops ordinary phrases tripping the quote check."""
    assert check_goal_does_not_leak("improve potency", quote_corpus=["improve potency"]) == []


def test_goal_stating_the_edit_is_warned_not_silently_accepted():
    w = check_goal_does_not_leak("replace the pyridine with a fluoropyridine")
    assert w and "states the edit" in w[0]


def test_clean_objective_goal_passes():
    assert check_goal_does_not_leak("increase selectivity over off-target kinases") == []


def test_a_clean_goal_is_not_flagged_by_the_change_screen():
    assert check_goal_does_not_leak("reduce hERG liability while retaining cell potency") == []


# ---- modes -------------------------------------------------------------------


def test_mode_a_is_parent_only():
    q = build_query("q1", PARENT, Mode.A)
    assert q.as_model_input() == {"query_id": "q1", "mode": "A", "parent_smiles": PARENT}


def test_mode_a_refuses_a_goal():
    with pytest.raises(LeakageRefusal, match="unconditioned"):
        build_query("q1", PARENT, Mode.A, goal_text="improve potency")


def test_mode_a_refuses_context():
    with pytest.raises(LeakageRefusal):
        build_query("q1", PARENT, Mode.A, context={"pocket_id": "4K2R"})


def test_mode_b_carries_goal_but_no_context():
    q = build_query("q1", PARENT, Mode.B, goal_text="improve selectivity",
                    goal_class="selectivity")
    mi = q.as_model_input()
    assert mi["goal_text"] == "improve selectivity"
    assert "pocket_id" not in mi


def test_mode_b_refuses_context():
    with pytest.raises(LeakageRefusal, match="only available in mode C"):
        build_query("q1", PARENT, Mode.B, goal_text="g", context={"pocket_id": "4K2R"})


def test_mode_b_requires_a_goal():
    with pytest.raises(ValueError, match="requires a curated goal"):
        build_query("q1", PARENT, Mode.B)


def test_mode_c_carries_reviewed_context():
    q = build_query("q1", PARENT, Mode.C, goal_text="improve potency",
                    context={"pocket_id": "4K2R", "program_name": "ZAP70"})
    mi = q.as_model_input()
    assert mi["pocket_id"] == "4K2R"
    assert mi["program_name"] == "ZAP70"


def test_mode_c_context_cannot_smuggle_evidence():
    with pytest.raises(LeakageRefusal, match="refused fields"):
        build_query("q1", PARENT, Mode.C, goal_text="g",
                    context={"pocket_id": "4K2R", "mechanism_quote": "covalent adduct with Cys"})


def test_mode_c_requires_context():
    with pytest.raises(ValueError, match="requires reviewed context"):
        build_query("q1", PARENT, Mode.C, goal_text="g")


def test_invalid_parent_is_rejected():
    with pytest.raises(ValueError, match="not a valid structure"):
        build_query("q1", "not_a_smiles", Mode.A)


def test_warnings_survive_onto_the_query():
    q = build_query("q1", PARENT, Mode.B, goal_text="swap the aryl ring for a pyridine")
    assert q.warnings


# ---- audit -------------------------------------------------------------------


def test_audit_counts_goals_that_state_the_edit():
    qs = [
        build_query("q1", PARENT, Mode.B, goal_text="improve potency"),
        build_query("q2", PARENT, Mode.B, goal_text="replace the methyl with ethyl"),
        build_query("q3", PARENT, Mode.A),
    ]
    rep = audit_queries(qs)
    assert rep["n_queries"] == 3
    assert rep["by_mode"] == {"A": 1, "B": 2}
    assert rep["n_goals_stating_the_edit"] == 1
    assert rep["pct_goals_stating_the_edit"] == pytest.approx(50.0)
    assert "q2" in rep["examples"]


def test_audit_reports_none_when_no_conditioned_queries():
    rep = audit_queries([build_query("q1", PARENT, Mode.A)])
    assert rep["pct_goals_stating_the_edit"] is None
