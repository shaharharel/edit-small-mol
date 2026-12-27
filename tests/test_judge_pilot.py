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

#: The balanced design makes verified POSITIVES required. These tests predate it and asserted the
#: single-class set, which a judge stuck on "no" passes; they are UPDATED rather than the code
#: reverted, because a test that encodes a defect as a specification fails correctly when the
#: defect is fixed.
LOCAL_PATH = os.path.join(ROOT, "data", "e2dev_reasoning_panel",
                          "E2DEV_LOCAL_EDIT_VERIFIED.json")
LOCAL = {"verdicts": {"VERIFIED_POSITIVE": 18, "BLOCKED_BY_UNDECIDABLE_MARKER": 35,
                      "VERIFIED_FEATURE_POSITION_UNVERIFIED": 4, "NOT_LOCALISED": 8}}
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
    out = jp.build(st, pk, local=LOCAL)
    arm = next(iter(st["arms"].values()))
    n_contra = arm["verdicts"]["CONTRADICTED_UNAMBIGUOUS"]
    cc = out["case_composition"]
    # The negatives are still the structural contradictions; what changed is that they are now
    # HALF the known-answer set rather than all of it.
    assert cc["negative_known_no"] <= n_contra
    assert cc["negative_known_no"] == cc["positive_known_yes"], "the set must be balanced"
    assert (cc["positive_known_yes"] + cc["negative_known_no"]
            + cc["abstention_correct"]) == jp.N_CASES
    assert "OPPOSITE to the stated claim" in cc["negative_source"]


@needs
def test_NO_PRICE_without_a_supplied_rate():
    st, pk = json.load(open(STRUCT)), json.load(open(PACKET))
    out = jp.build(st, pk, prices=None, local=LOCAL)
    assert out["cost"]["status"] == "NOT COMPUTED"
    assert "total_usd" not in out["cost"]
    assert "invented number" in out["cost"]["reason"]


@needs
def test_a_SUPPLIED_rate_IS_used():
    """NON-VACUITY: the refusal above must not be the only reachable path."""
    st, pk = json.load(open(STRUCT)), json.load(open(PACKET))
    out = jp.build(st, pk, prices=(15.0, 75.0), local=LOCAL)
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
                            "--local-verification", LOCAL_PATH,
                            "--input-price", "15", "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 2
        assert "BOTH" in p.stderr


def test_pass_criteria_are_fixed_and_name_what_is_NOT_a_criterion():
    pc = jp.PASS_CRITERIA
    # The refuted criterion read ">= 17 of the 19"; a stuck judge met it. The replacement is
    # balanced accuracy, which a stuck judge scores at 0.50.
    assert "BALANCED ACCURACY" in pc["primary"]
    assert "0.50 and FAILS" in pc["primary"]
    assert "17 of the 19" not in pc["primary"]
    assert "self-consistency" in pc["secondary_consistency"]
    assert "abstains on everything is unusable" in pc["secondary_abstention"]
    assert "explicitly_not_a_criterion" in pc
    assert "pre-written-verdict" in pc["explicitly_not_a_criterion"]
    assert "rather than lowering the bar" in pc["if_it_fails"]


def test_the_model_is_named_with_its_reason():
    assert jp.MODEL["name"] == "claude-opus-5"
    assert "not judgeable" in jp.MODEL["why"]
    assert "sonnet" in jp.MODEL["follow_on"].lower()


@needs
def test_it_states_what_it_CANNOT_establish():
    out = jp.build(json.load(open(STRUCT)), json.load(open(PACKET)), local=LOCAL)
    s = out["what_this_cannot_establish"]
    assert "not agreement with a chemist" in s
    assert "ONE of the four items" in s
    assert out["state"].startswith("PROPOSED")


@needs
def test_single_arm_is_justified_not_merely_asserted():
    out = jp.build(json.load(open(STRUCT)), json.load(open(PACKET)), local=LOCAL)
    why = out["arms"]["why_single_arm"]
    assert "RELIABILITY" in why and "halve the calibration set" in why
