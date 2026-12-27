"""Plan-level reasoning quality must be reported separately from attempt-level execution.

`classify` crosses two INDEPENDENT facts -- whether the text states an operation (text only) and
whether the molecule changed (molecules only) -- so a per-ATTEMPT class distribution weights each
plan by how many products it generated. These tests pin the separation and the two refusals.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1",
                      "plan_vs_attempt_level.py")


def _load():
    spec = importlib.util.spec_from_file_location("pva", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


try:
    pva = _load()
    HAVE = True
except Exception:                                                       # pragma: no cover
    HAVE = False

needs = pytest.mark.skipif(not HAVE, reason="classifier unavailable")

CHAIN = [{
    "query_id": "q1",
    "plans": [{"hypothesis": "Replace the ring", "strategy": ""},
              {"hypothesis": "Potency is desirable", "strategy": ""}],
    "attempts": [
        {"attempt_index": 0, "plan_index": 0, "product_canonical": "CCO"},
        {"attempt_index": 1, "plan_index": 0, "product_canonical": "CCC"},
        {"attempt_index": 2, "plan_index": 1, "product_canonical": "CCF"},
        {"attempt_index": 3, "plan_index": 1, "product_canonical": "CCN"},   # == parent
    ],
}]
PARENTS = {"q1": "CCN"}


@needs
def test_a_plan_is_counted_ONCE_however_many_products_it_generated():
    r = pva.analyse(CHAIN, "chain", PARENTS)
    p = r["plan_level_reasoning_quality"]
    assert p["n_unique_reasoning_units"] == 2, "2 plans, not 4 attempts"
    assert r["attempt_level_execution"]["n_attempts"] == 4
    assert r["amplification"]["attempts_per_unique_reasoning_unit"] == 2.0
    assert r["unit_coincides_with_attempt"] is False


@needs
def test_plan_level_consults_the_TEXT_only_and_attempt_level_the_MOLECULES_only():
    r = pva.analyse(CHAIN, "chain", PARENTS)
    p, e = r["plan_level_reasoning_quality"], r["attempt_level_execution"]
    assert p["states_an_operation"] == 1, "'Replace the ring' states one; the other does not"
    assert "the TEXT only" in p["measures"]
    assert e["changed"] == 3 and e["unchanged_parent_copy"] == 1
    assert "the MOLECULES only" in e["measures"]


@needs
def test_the_two_levels_are_NOT_combined_into_one_rate():
    r = pva.analyse(CHAIN, "chain", PARENTS)
    assert "NOT multiplied or averaged" in r["not_combined"]
    assert "pct_states_an_operation" in r["plan_level_reasoning_quality"]
    assert "pct_changed" in r["attempt_level_execution"]
    # No key CROSSES them. `not_combined` is the documentation of that fact, so it is excluded:
    # asserting both that it exists and that no key contains "combined" is self-contradictory,
    # which is how this assertion first failed against correct code.
    crossing = [k for k in r if k not in ("not_combined",)
                and ("combined" in k or "overall" in k or "product" in k.lower()
                     and "level" not in k)]
    assert crossing == [], crossing


@needs
def test_a_DIRECT_arm_says_the_unit_COINCIDES_rather_than_passing_attempts_off_as_plans():
    direct = [{"query_id": "q1", "attempts": [
        {"attempt_index": 0, "product_canonical": "CCO",
         "raw_text": "<hypothesis>Replace the ring</hypothesis>"},
        {"attempt_index": 1, "product_canonical": "CCC",
         "raw_text": "<hypothesis>Replace the ring</hypothesis>"},
    ]}]
    r = pva.analyse(direct, "direct", PARENTS)
    assert r["unit_coincides_with_attempt"] is True
    # Verbatim-identical rationales deduplicate to one unit.
    assert r["plan_level_reasoning_quality"]["n_unique_reasoning_units"] == 1
    assert "VERBATIM-DISTINCT" in r["unit_note"]


@needs
def test_an_absent_parent_or_product_is_its_own_cell_never_counted_as_unchanged():
    rows = [{"query_id": "q1", "plans": [{"hypothesis": "Replace the ring", "strategy": ""}],
             "attempts": [{"attempt_index": 0, "plan_index": 0}]}]     # no product at all
    r = pva.analyse(rows, "x", PARENTS)
    e = r["attempt_level_execution"]
    assert e["parent_or_product_absent"] == 1
    assert e["unchanged_parent_copy"] == 0 and e["changed"] == 0
    assert e["n_scored"] == 0 and e["pct_changed"] is None


@needs
def test_the_operation_count_declares_itself_a_LOWER_bound():
    r = pva.analyse(CHAIN, "chain", PARENTS)
    note = r["plan_level_reasoning_quality"]["upper_bound_note"]
    assert "LOWER bound" in note
    for v in ("vary", "fill", "constrain"):
        assert v in note


@needs
def test_a_panel_with_no_parents_is_REFUSED():
    with tempfile.TemporaryDirectory() as td:
        panel = os.path.join(td, "p.json")
        json.dump({"q1": {"direct": ["CCO"]}}, open(panel, "w"))
        arm = os.path.join(td, "a.json")
        json.dump([{"query_id": "q1", "attempts": []}], open(arm, "w"))
        p = subprocess.run([sys.executable, SCRIPT, "--arm", f"x={arm}",
                            "--scoring-panel", panel, "--all-queries",
                            "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 5
        assert "INPUTS file" in p.stderr


@needs
def test_the_scope_flag_has_NO_default():
    """A scope arriving by omission changes every denominator in the output."""
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, SCRIPT, "--arm", "x=/dev/null",
                            "--scoring-panel", "/dev/null",
                            "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 2
        assert "--restrict-to" in p.stderr or "--all-queries" in p.stderr
