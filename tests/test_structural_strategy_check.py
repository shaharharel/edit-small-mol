"""Guards for the structure-based strategy implementation check.

The central requirement is that the four verdicts stay APART. Collapsing
CONSISTENT_NOT_ESTABLISHED into "implemented" or NOT_SETTLED into "contradicted" is what produces
an implementation rate the instrument cannot support, and the first version of this script did
exactly that: it reported ~50% implemented on 133 "decidable" attempts of which 42 were net-zero.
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
                      "structural_strategy_check.py")
PANEL = os.path.join(ROOT, "data", "e2dev_panel", "E2Dev_scoring_only.json")
ARM = os.path.join(ROOT, "data", "baselines", "e2dev_m3", "PANEL_M3_E2Dev.json")
FROZEN = os.path.join(ROOT, "data", "e2dev_reasoning_panel", "E2Dev_REASONING_100_v1.json")
HAVE = all(os.path.exists(p) for p in (PANEL, ARM, FROZEN))
needs = pytest.mark.skipif(not HAVE, reason="panel/arm streams are gitignored data")

_spec = importlib.util.spec_from_file_location("ssc", SCRIPT)
ssc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ssc)

BENZENE, PYRIDINE, TOLUENE = "c1ccccc1", "c1ccncc1", "Cc1ccccc1"
BIPHENYL, CYCLOHEXANE = "c1ccc(-c2ccccc2)cc1", "C1CCCCC1"


# ----------------------------------------------- the four verdicts must stay apart

def test_opposite_direction_is_CONTRADICTED_UNAMBIGUOUS():
    """Claim a nitrogen, lose one: no local/global distinction explains that away."""
    r = ssc.check_one("Introduce a ring nitrogen into the core.", PYRIDINE, BENZENE)
    assert r["verdict"] == "CONTRADICTED_UNAMBIGUOUS"
    assert r["facts"]["d_nitrogen"] == -1


def test_claimed_direction_is_CONSISTENT_NOT_ESTABLISHED_and_NOT_implemented():
    """A global count moving the claimed way is NECESSARY, not SUFFICIENT."""
    r = ssc.check_one("Introduce a ring nitrogen into the core.", BENZENE, PYRIDINE)
    assert r["verdict"] == "CONSISTENT_NOT_ESTABLISHED"
    assert "IMPLEMENTED" not in r["verdict"], "a consistent count is not a confirmed edit"
    assert "not" in r["reason"].lower() and "sufficient" in r["reason"].lower()


def test_net_zero_is_NOT_SETTLED_and_NOT_a_contradiction():
    """Claim a nitrogen, total unchanged: a local swap and doing nothing look identical."""
    r = ssc.check_one("Introduce a ring nitrogen into the core.", BENZENE, TOLUENE)
    assert r["verdict"] == "NOT_SETTLED"
    assert r["facts"]["d_nitrogen"] == 0


def test_an_identical_product_REFUTES_any_change_claim():
    r = ssc.check_one("Add an additional ring to the scaffold.", BENZENE, BENZENE)
    assert r["verdict"] == "CONTRADICTED_UNAMBIGUOUS"
    assert r["facts"]["identical"] is True


def test_a_semantic_claim_is_NOT_DECIDABLE_and_names_its_blocker():
    r = ssc.check_one("Replace the ring with a bioisostere to improve potency.",
                      BENZENE, PYRIDINE)
    assert r["verdict"] == "NOT_DECIDABLE"
    assert "bioisosterism" in r["blockers"]
    assert r["claims"] == []


def test_the_scaffold_claim_is_a_MARKER_not_a_predicate():
    """Two defensible readings gave 0/6 and 2/6 on the real corpus, so it is not decidable."""
    r = ssc.check_one("Hold the lead scaffold fixed and modify only the side chain.",
                      BENZENE, TOLUENE)
    assert r["verdict"] == "NOT_DECIDABLE"
    assert "ambiguous_scaffold_referent" in r["blockers"]
    assert "scaffold_preserved" not in ssc.PREDICATES


def test_no_verdict_name_claims_an_implementation():
    """NON-VACUITY for the whole design: nothing in the vocabulary asserts a confirmed edit."""
    assert "scaffold_preserved" not in [c for c, _ in ssc.DECIDABLE_CLAIMS]
    assert set(ssc.PREDICATES) == set(ssc.OPPOSES), \
        "every predicate needs a refuting direction, or its claim cannot be settled at all"


# ----------------------------------------------- the claim comes from the STRATEGY

def test_a_claim_in_the_HYPOTHESIS_is_not_read_as_a_proposal():
    """The hypothesis describes the PARENT; reading it scores a description as a broken promise."""
    row = {"query_id": "q", "plans": [{"hypothesis": "Activity is driven by the ring nitrogen.",
                                       "strategy": "Lower the lipophilicity."}]}
    att = {"plan_index": 0}
    assert "ring nitrogen" not in ssc._claim_text(row, att, "strategy").lower()
    assert "ring nitrogen" in ssc._claim_text(row, att, "both").lower()


def test_a_direct_arm_with_no_plan_falls_back_to_its_completion():
    row = {"query_id": "q"}
    assert ssc._claim_text(row, {"raw_text": "add a ring"}, "strategy") == "add a ring"


# ----------------------------------------------- the parent must resolve

@needs
def test_it_REFUSES_when_no_parent_resolves():
    """A zero here would be manufactured: every structural fact needs the parent."""
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "noparent.json")
        panel = json.load(open(PANEL))
        json.dump({q: {k: v for k, v in e.items() if k != "parent_smiles"}
                   for q, e in panel.items()}, open(bad, "w"))
        p = subprocess.run([sys.executable, SCRIPT, "--scoring-panel", bad, "--all-queries",
                            "--arm", f"M3={ARM}", "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 5
        assert "no parent" in p.stderr.lower() and "keys present" in p.stderr


@needs
def test_it_RUNS_and_resolves_every_parent_on_the_real_panel():
    """NON-VACUITY: the refusal above must not be the only reachable path."""
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "o.json")
        p = subprocess.run([sys.executable, SCRIPT, "--scoring-panel", PANEL,
                            "--restrict-to", FROZEN, "--arm", f"M3={ARM}", "--out", out],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 0, p.stderr
        d = json.load(open(out))
        assert d["parents_resolved_in_panel"] == "381 of 381"
        arm = d["arms"]["M3"]
        assert arm["n_rows_with_unresolved_parent"] == 0
        assert arm["implementation_rate"] is None, "no rate may be reported"
        assert arm["verdicts"]["CONTRADICTED_UNAMBIGUOUS"] > 0, \
            "the refuting path must actually fire on real data"
        assert arm["verdicts"]["NOT_DECIDABLE"] > arm["unambiguously_settled"], \
            "most rationales are out of structural reach -- that IS the finding"


@needs
def test_the_scope_flag_is_REQUIRED():
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, SCRIPT, "--scoring-panel", PANEL,
                            "--arm", f"M3={ARM}", "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 2
        assert "--restrict-to" in p.stderr and "--all-queries" in p.stderr


# ----------------------------------------------- TWO panel shapes, because the panels differ

E1_INPUTS = os.path.join(ROOT, "data", "e1dev_panel", "as_delivered", "E1Dev_inputs.json")
E1_SCORING = os.path.join(ROOT, "data", "e1dev_panel", "as_delivered", "E1Dev_scoring_only.json")
E1_M2 = os.path.join(ROOT, "data", "baselines", "_incoming_m2", "PANEL_M2_complete.json")
HAVE_E1 = all(os.path.exists(p) for p in (E1_INPUTS, E1_SCORING, E1_M2))
needs_e1 = pytest.mark.skipif(not HAVE_E1, reason="E1Dev panel/arm streams are gitignored data")


@needs_e1
def test_the_E1Dev_SCORING_panel_is_REFUSED_because_it_has_no_parent():
    """E1Dev's scoring panel carries direct/engine/pair_uids/paper_id and NO parent at all.
    The guard fired on its author for exactly this, which is why it exists."""
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, SCRIPT, "--scoring-panel", E1_SCORING,
                            "--all-queries", "--arm", f"M2={E1_M2}",
                            "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 5
        assert "no parent" in p.stderr.lower()
        assert "INPUTS file" in p.stderr, "the refusal must say WHERE the parent lives"


@needs_e1
def test_the_E1Dev_INPUTS_list_shape_RESOLVES_every_parent():
    """NON-VACUITY: a LIST of {join_keys:{query_id}, inputs:{parent_smiles}} must work, or the
    refusal above is the only reachable path and E1Dev could never be scored."""
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "o.json")
        p = subprocess.run([sys.executable, SCRIPT, "--scoring-panel", E1_INPUTS,
                            "--all-queries", "--arm", f"M2={E1_M2}", "--out", out],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 0, p.stderr
        d = json.load(open(out))
        assert d["parents_resolved_in_panel"] == "46 of 46"
        assert d["arms"]["M2"]["n_rows_with_unresolved_parent"] == 0


@needs
def test_the_E2Dev_DICT_shape_still_resolves():
    """Regression: teaching it the list shape must not break the dict shape."""
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "o.json")
        p = subprocess.run([sys.executable, SCRIPT, "--scoring-panel", PANEL,
                            "--restrict-to", FROZEN, "--arm", f"M3={ARM}", "--out", out],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 0, p.stderr
        assert json.load(open(out))["parents_resolved_in_panel"] == "381 of 381"
