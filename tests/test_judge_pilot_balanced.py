"""The calibration design, after the single-class version was refuted.

The refuted design was 19 structurally REFUTED cases and a criterion of ">= 17 of 19 labelled no".
A judge that ALWAYS answers no scores 19/19 and passes: a non-vacuity failure in the pass criterion
itself, which no care in running it would have caught because the run would have looked clean.

These tests assert the FIX IS A MECHANISM rather than a longer paragraph: `evaluate` is executable,
and a stuck judge fails it.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1")
PILOT = os.path.join(V, "build_judge_pilot.py")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


bjp = _load("bjp", PILOT)

try:
    vle = _load("vle", os.path.join(V, "verify_local_edit.py"))
    HAVE_RD = True
except Exception:                                                       # pragma: no cover
    HAVE_RD = False

needs_rd = pytest.mark.skipif(not HAVE_RD, reason="rdkit unavailable")


def _known():
    k = {f"p{i}": "yes" for i in range(18)}
    k.update({f"n{i}": "no" for i in range(18)})
    k.update({f"a{i}": "abstain_correct" for i in range(9)})
    return k


def _run(fn, samples=3):
    k = _known()
    return bjp.evaluate({c: [fn(c)] * samples for c in k}, k)


# -------------------------------------------------- THE OBJECTION, as a mechanism

def test_a_judge_stuck_on_NO_FAILS():
    """The exact defect: this judge scored 19/19 and PASSED under the refuted design."""
    r = _run(lambda c: "no")
    assert r["balanced_accuracy"] == pytest.approx(0.50)
    assert r["sensitivity"] == pytest.approx(0.0)
    assert r["specificity"] == pytest.approx(1.0)
    assert r["PASS"] is False
    assert r["checks"]["sensitivity_at_least_0.70"] is False


def test_a_judge_stuck_on_YES_also_FAILS():
    r = _run(lambda c: "yes")
    assert r["balanced_accuracy"] == pytest.approx(0.50)
    assert r["PASS"] is False
    assert r["checks"]["specificity_at_least_0.70"] is False


def test_a_judge_that_ALWAYS_ABSTAINS_fails_on_the_abstention_cap():
    r = _run(lambda c: "abstain")
    assert r["abstention_rate_on_known_answer_cases"] == pytest.approx(1.0)
    assert r["PASS"] is False
    assert r["checks"]["abstention_on_known_at_most_0.30"] is False


def test_a_CORRECT_judge_PASSES():
    """NON-VACUITY. Without this a scorer that failed everything would pass its own test."""
    r = _run(lambda c: {"p": "yes", "n": "no"}.get(c[0], "abstain"))
    assert r["balanced_accuracy"] == pytest.approx(1.0)
    assert r["PASS"] is True
    assert all(r["checks"].values())


def test_an_inconsistent_judge_fails_even_when_its_majority_is_right():
    k = _known()
    truth = {"p": "yes", "n": "no"}
    flip = {c: ([truth.get(c[0], "abstain"), truth.get(c[0], "abstain"), "abstain"])
            for c in k}
    r = bjp.evaluate(flip, k)
    assert r["repeated_judgment_consistency"] < 0.80
    assert r["PASS"] is False


def test_abstaining_on_a_known_case_is_credited_to_NEITHER_class():
    """Counting it as correct would let a judge abstain its way to a pass."""
    k = {"p0": "yes", "n0": "no"}
    r = bjp.evaluate({"p0": ["abstain"] * 3, "n0": ["no"] * 3}, k)
    assert r["confusion"]["tp"] == 0 and r["confusion"]["fn"] == 0
    assert r["sensitivity"] is None


def test_no_single_accuracy_figure_is_returned():
    r = _run(lambda c: "no")
    assert "accuracy" not in r
    assert "majority class" in r["note"]


# -------------------------------------------------- the set cannot be rebuilt one-sided

def test_omitting_local_verification_is_REFUSED_by_the_parser():
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, PILOT, "--structural", os.path.join(td, "s.json"),
                            "--packet", os.path.join(td, "p.json"),
                            "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 2
        assert "--local-verification" in p.stderr


def test_build_without_local_verification_REFUSES_in_code_too():
    with pytest.raises(SystemExit) as e:
        bjp.build({"arms": {"M3": {"arm": "M3", "verdicts": {
            "CONTRADICTED_UNAMBIGUOUS": 19, "NOT_DECIDABLE": 800,
            "NOT_SETTLED": 40, "CONSISTENT_NOT_ESTABLISHED": 68}}}},
            {"rubric": []}, local=None)
    assert "VERIFIED POSITIVES" in str(e.value)


def test_a_shortfall_in_ANY_class_refuses_rather_than_shrinking_it():
    struct = {"arms": {"M3": {"arm": "M3", "verdicts": {
        "CONTRADICTED_UNAMBIGUOUS": 19, "NOT_DECIDABLE": 800,
        "NOT_SETTLED": 40, "CONSISTENT_NOT_ESTABLISHED": 68}}}}
    thin = {"verdicts": {"VERIFIED_POSITIVE": 4, "BLOCKED_BY_UNDECIDABLE_MARKER": 35}}
    with pytest.raises(SystemExit) as e:
        bjp.build(struct, {"rubric": []}, local=thin)
    msg = str(e.value)
    assert "verified positives 4" in msg
    assert "one-sided set gets rebuilt by accident" in msg


def test_the_built_pilot_is_balanced_and_declares_its_sources():
    struct = {"arms": {"M3": {"arm": "M3", "verdicts": {
        "CONTRADICTED_UNAMBIGUOUS": 19, "NOT_DECIDABLE": 800,
        "NOT_SETTLED": 40, "CONSISTENT_NOT_ESTABLISHED": 68}}}}
    local = {"verdicts": {"VERIFIED_POSITIVE": 18, "BLOCKED_BY_UNDECIDABLE_MARKER": 35,
                          "VERIFIED_FEATURE_POSITION_UNVERIFIED": 4}}
    out = bjp.build(struct, {"rubric": []}, local=local)
    cc = out["case_composition"]
    assert cc["positive_known_yes"] == cc["negative_known_no"] == 18
    assert cc["abstention_correct"] == 9
    assert out["n_cases"] == 45 and out["n_judgments"] == 180
    assert "MCS-LOCALISED" in cc["positive_source"]
    assert cc["excluded_from_positives"]["VERIFIED_FEATURE_POSITION_UNVERIFIED"] == 4
    assert out["refuted_design"]["why_it_fails"].startswith("a judge stuck on 'no'")
    assert out["abstention"]["permitted"] is True
    # A failed pilot leaves the other dimensions UNCALIBRATED, not permanently unavailable.
    scope = out["pass_criteria_fixed_before_collection"]["scope_of_what_a_pass_establishes"]
    assert "EXPLORATORY" in scope and "not JUDGE_REQ-forever" in scope


def test_every_required_metric_is_declared_and_produced():
    want = set(bjp.PASS_CRITERIA["metrics_to_report"])
    assert want == {"sensitivity", "specificity", "balanced_accuracy", "abstention_rate",
                    "abstention_rate_on_known_answer_cases", "repeated_judgment_consistency"}
    r = _run(lambda c: {"p": "yes", "n": "no"}.get(c[0], "abstain"))
    assert want <= set(r)


# -------------------------------------------------- the local verifier

@needs_rd
def test_a_positive_needs_the_feature_in_the_CHANGED_part_not_a_global_count():
    # Parent already carries a nitrogen; the product gains a FLUORINE, not an N. A global N count
    # is unchanged, and the nitrogen claim must NOT verify.
    r = vle.verify("<x>Introduce a nitrogen</x>Introduce a nitrogen", "c1ccncc1C", "c1ccncc1CF")
    assert r["verdict"] in ("NOT_LOCALISED", "NO_LOCALISABLE_CLAIM", "MCS_TIMEOUT",
                            "MCS_UNPARSEABLE"), r
    if r["verdict"] == "NOT_LOCALISED":
        assert r["per_claim"]["nitrogen_introduced"] is False


@needs_rd
def test_a_genuine_local_halogen_addition_VERIFIES():
    """NON-VACUITY for the verifier: it must not refuse everything."""
    # NB "substituent" fires the vague_position blocker -- correctly, since it names no position.
    # The fixture says "Introduce a fluorine", which carries a feature claim and no blocker.
    r = vle.verify("Introduce a fluorine", "c1ccccc1C", "c1ccccc1CF")
    assert r["verdict"] == "VERIFIED_POSITIVE", r
    assert "F" in r["added_symbols"]


@needs_rd
def test_text_carrying_an_undecidable_marker_is_NOT_a_clean_positive():
    r = vle.verify("Introduce a fluorine as a bioisostere", "c1ccccc1C", "c1ccccc1CF")
    assert r["verdict"] == "BLOCKED_BY_UNDECIDABLE_MARKER"
    assert r["blockers"]


@needs_rd
def test_claims_in_returns_a_TUPLE_so_iterating_it_yields_LISTS():
    """The second tuple-return trap of the day; pinned so it cannot return."""
    found, blockers = vle._ssc.claims_in("Introduce a ring nitrogen and extend the chain")
    assert isinstance(found, list) and isinstance(blockers, list)
    assert "nitrogen_introduced" in found


@needs_rd
def test_the_shared_parent_resolver_handles_BOTH_panel_shapes():
    """One definition, because a second copy could drift on the two shapes."""
    d = vle._ssc.parents_from_panel({"q1": {"parent_smiles": "CCO"}})
    assert d == {"q1": "CCO"}
    li = vle._ssc.parents_from_panel([{"join_keys": {"query_id": "q2"},
                                       "inputs": {"parent_smiles": "CCN"}}])
    assert li == {"q2": "CCN"}
