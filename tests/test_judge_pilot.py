"""Guards for the 180-judgment judge pilot proposal.

Two things must hold whatever else changes: the figure is EXACTLY 180, because it is the user's own
number and a proposal that drifts off it is no longer the thing they were asked to approve; and no
price is ever produced from inside this repository.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1", "build_judge_pilot.py")
STRUCT = os.path.join(ROOT, "data", "e2dev_reasoning_panel",
                      "E2DEV_STRUCTURAL_STRATEGY_100.json")
PACKET = os.path.join(ROOT, "data", "e2dev_reasoning_panel", "REVIEW_PACKET_v1.json")
HAVE = os.path.exists(STRUCT) and os.path.exists(PACKET)
needs = pytest.mark.skipif(not HAVE, reason="reasoning artifacts are gitignored data")

_spec = importlib.util.spec_from_file_location("jp", SCRIPT)
jp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jp)


def test_the_figure_is_exactly_the_users_180():
    assert jp.N_JUDGMENTS == 180
    assert jp.N_CASES * jp.N_ITEMS == 180


@needs
def test_the_calibration_set_is_the_structural_contradictions():
    """The pilot's pass/fail rests on cases whose answer the MOLECULES already settled."""
    st, pk = json.load(open(STRUCT)), json.load(open(PACKET))
    out = jp.build(st, pk)
    arm = next(iter(st["arms"].values()))
    n_contra = arm["verdicts"]["CONTRADICTED_UNAMBIGUOUS"]
    cc = out["case_composition"]
    assert cc["calibration_known_answer"] == min(n_contra, jp.N_CASES)
    assert cc["calibration_known_answer"] + cc["test_unknown_answer"] == jp.N_CASES
    assert "no judgement involved" in cc["calibration_source"]


@needs
def test_NO_PRICE_without_a_supplied_rate():
    st, pk = json.load(open(STRUCT)), json.load(open(PACKET))
    out = jp.build(st, pk, prices=None)
    assert out["cost"]["status"] == "NOT COMPUTED"
    assert "total_usd" not in out["cost"]
    assert "invented number" in out["cost"]["reason"]


@needs
def test_a_SUPPLIED_rate_IS_used():
    """NON-VACUITY: the refusal above must not be the only reachable path."""
    st, pk = json.load(open(STRUCT)), json.load(open(PACKET))
    out = jp.build(st, pk, prices=(15.0, 75.0))
    c = out["cost"]
    assert c["total_usd"] > 0 and c["per_judgment_usd"] > 0
    assert "SUPPLIED BY THE CALLER" in c["rate_source"]
    tb = out["token_budget"]
    # The builder rounds to 4 dp, which is right for USD; the first version of this assertion
    # demanded exactness and failed by 2.5e-05 against correct code. Compare to the same contract.
    expect = round(tb["input"] / 1e6 * 15.0 + tb["output"] / 1e6 * 75.0, 4)
    assert c["total_usd"] == expect, "the cost must be the measured tokens x the supplied rate"


@needs
def test_a_HALF_specified_rate_is_REFUSED():
    """A cost from one price looks computed and is not."""
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, SCRIPT, "--structural", STRUCT, "--packet", PACKET,
                            "--input-price", "15", "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 2
        assert "BOTH" in p.stderr


def test_pass_criteria_are_fixed_and_name_what_is_NOT_a_criterion():
    pc = jp.PASS_CRITERIA
    assert "17 of the 19" in pc["primary"]
    assert "self-consistency" in pc["secondary"]
    assert "explicitly_not_a_criterion" in pc
    assert "pre-written-verdict" in pc["explicitly_not_a_criterion"]
    assert "rather than lowering the bar" in pc["if_it_fails"]


def test_the_model_is_named_with_its_reason():
    assert jp.MODEL["name"] == "claude-opus-5"
    assert "not judgeable" in jp.MODEL["why"]
    assert "sonnet" in jp.MODEL["follow_on"].lower()


@needs
def test_it_states_what_it_CANNOT_establish():
    out = jp.build(json.load(open(STRUCT)), json.load(open(PACKET)))
    s = out["what_this_cannot_establish"]
    assert "not agreement with a chemist" in s
    assert "ONE of the four items" in s
    assert out["state"].startswith("PROPOSED")


@needs
def test_single_arm_is_justified_not_merely_asserted():
    out = jp.build(json.load(open(STRUCT)), json.load(open(PACKET)))
    why = out["arms"]["why_single_arm"]
    assert "RELIABILITY" in why and "halve the calibration set" in why
