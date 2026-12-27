"""Guards for the Deliverable D condition manifest.

The product-revealing check reports 0 of 500 on the real panel. A zero from a check that cannot
fire is worthless, so the non-vacuity pair is the point of this file.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1", "build_deliverable_d.py")
FROZEN = os.path.join(ROOT, "data", "e2dev_reasoning_panel", "E2Dev_REASONING_100_v1.json")
PANEL = os.path.join(ROOT, "data", "e2dev_panel", "E2Dev_scoring_only.json")
ARM = os.path.join(ROOT, "data", "baselines", "e2dev_m3", "PANEL_M3_E2Dev.json")
HAVE = all(os.path.exists(p) for p in (FROZEN, PANEL, ARM))
needs = pytest.mark.skipif(not HAVE, reason="panel/arm streams are gitignored data")

sys.path.insert(0, os.path.join(ROOT, "src"))
_spec = importlib.util.spec_from_file_location("dd", SCRIPT)
dd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dd)

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


# --------------------------------------------- the product-revealing check must be able to FIRE

def test_a_planted_reference_structure_IS_detected():
    """NON-VACUITY: without this, 0 of 500 could mean the check never fires."""
    r = dd.product_revealing(f"Replace the ring, giving {ASPIRIN} as the product.",
                             None, [ASPIRIN])
    assert r["checked"] is True and r["revealed"] is True
    assert ASPIRIN in r["tokens"]


def test_a_NON_CANONICAL_spelling_of_the_reference_is_still_detected():
    """The comparison is canonical, so an equivalent SMILES must not slip through."""
    alt = "O=C(C)Oc1ccccc1C(O)=O"
    assert alt != ASPIRIN
    r = dd.product_revealing(f"The answer is {alt}.", None, [ASPIRIN])
    assert r["revealed"] is True


def test_a_protein_name_is_NOT_a_revealed_structure():
    """A SMILES-shaped regex flagged CYP3A4-mediated and BRD4-binding on the real panel."""
    for s in ("CYP3A4-mediated oxidation", "BRD4-binding affinity", "5-dihydro-1H-imidazole"):
        r = dd.product_revealing(s, None, [ASPIRIN])
        assert r["revealed"] is False, f"{s!r} must not count as a disclosed structure"


def test_a_tiny_fragment_is_not_counted_as_the_answer():
    r = dd.product_revealing("Add CCO to the scaffold.", None, ["CCO"])
    assert r["revealed"] is False, "a <6 heavy-atom token is not a disclosed product"


def test_an_unparseable_target_is_reported_not_silently_passed():
    r = dd.product_revealing("anything at all", None, ["not-a-smiles-at-all"])
    assert r["checked"] is False and "no parseable" in r["reason"]


# --------------------------------------------- the condition set

def test_empty_is_PRESENT_and_carries_its_confound():
    assert "empty" in dd.CONDITIONS
    note = dd.CONDITIONS["empty"][2]
    assert "OUT OF DISTRIBUTION" in note and "malformed" in note


def test_the_replicate_floor_is_present_and_marked_non_optional():
    note = dd.CONDITIONS["reference_replicate"][2]
    assert "FLOOR" in note and "NOT optional" in note


def test_every_user_named_condition_is_present():
    for c in ("reference", "autonomous", "shuffled", "empty", "paraphrased", "conflicting"):
        assert c in dd.CONDITIONS, f"{c} was named by the user and must not be dropped"


def test_autonomous_needs_no_generation():
    assert dd.CONDITIONS["autonomous"][1] is False


@needs
def test_it_REFUSES_a_task_that_does_not_take_the_plan():
    """A plan swap on M1/M2/M3-R is vacuous by construction."""
    frozen, panel = json.load(open(FROZEN)), json.load(open(PANEL))
    rows = json.load(open(ARM))["rows"]
    with pytest.raises(SystemExit, match="does not take the plan"):
        dd.build(frozen, panel, rows, task="M1")


@needs
def test_it_BUILDS_for_M3M():
    """NON-VACUITY for the refusal above."""
    frozen, panel = json.load(open(FROZEN)), json.load(open(PANEL))
    rows = json.load(open(ARM))["rows"]
    out = dd.build(frozen, panel, rows, task="M3-M")
    assert out["task_accepts_plan"] is True
    assert out["separate_arm_not_a_condition"]["arm"] == "M1"
    assert "empty" in out["conditions"]
    assert out["product_revealing_check"]["checked"] > 0, \
        "a zero revealed is only meaningful if texts were actually checked"
    assert out["generation_state"].startswith("PREPARED, NOT LAUNCHED")


@needs
def test_it_refuses_a_manifest_with_no_query_ids():
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "bad.json")
        json.dump({"panel_id": "x"}, open(bad, "w"))
        p = subprocess.run([sys.executable, SCRIPT, "--frozen", bad, "--scoring-panel", PANEL,
                            "--arm", ARM, "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT,
                           env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")})
        assert p.returncode == 3 and "keys present" in p.stderr
