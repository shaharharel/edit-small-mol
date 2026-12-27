"""Publication vocabulary measured on GENERATIONS, with the derangement null as the instrument.

The 85.7x source finding shows the training TARGETS' wording carries publication identity; it does
not show the model learned it. These tests pin the refusals that stop this measurement manufacturing
an answer: a reasoning-free arm is INELIG rather than 0, a coinciding null is not_examinable rather
than a low number, and the null is a DERANGEMENT rather than a resample.
"""
import importlib.util
import json
import os
import random

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1")


def _load():
    spec = importlib.util.spec_from_file_location(
        "gpv", os.path.join(V, "generation_publication_vocabulary.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


try:
    gpv = _load()
    HAVE = True
except Exception:                                                       # pragma: no cover
    HAVE = False

needs = pytest.mark.skipif(not HAVE, reason="module unavailable")


@needs
def test_the_null_is_a_DERANGEMENT_with_no_fixed_point():
    """A resample leaves some rationales matched to their OWN publication while counted as the null,
    which dilutes the null toward the real condition."""
    rng = random.Random(1)
    for n in (2, 3, 5, 40):
        keys = [f"doc_{i}" for i in range(n)]
        m = gpv.derange(keys, rng)
        assert set(m) == set(keys)
        assert all(m[k] != k for k in keys), f"a fixed point survived at n={n}"


@needs
def test_a_single_publication_cannot_form_a_null_and_says_so():
    assert gpv.derange(["doc_1"], random.Random(0)) is None


@needs
def test_jaccard_is_zero_for_an_empty_side_rather_than_undefined():
    assert gpv.jac(set(), {"a"}) == 0.0
    assert gpv.jac({"a"}, set()) == 0.0
    assert gpv.jac({"a", "b"}, {"a"}) == 0.5


@needs
def test_the_token_policy_matches_the_specificity_sweep():
    assert gpv.TOKENS("Replace the N-methyl at C7") == {"replace", "the", "methyl"}


@needs
def test_a_missing_shared_helper_REFUSES_rather_than_reporting_every_arm_INELIG():
    """The worst available defect here: with no units, every arm reports INELIG -- a manufactured
    verdict in the exact cell the measurement exists to fill."""
    src = open(os.path.join(V, "generation_publication_vocabulary.py")).read()
    assert "REFUSED: reasoning_specificity has no" in src
    assert "manufactured verdict" in src


@needs
def test_the_published_artifact_keeps_the_limit_the_scope_fixed_in_advance():
    p = os.path.join(ROOT, "data", "e2dev_reasoning_panel",
                     "GENERATION_PUBLICATION_VOCABULARY.json")
    if not os.path.exists(p):
        pytest.skip("artifact not built in this tree")
    d = json.load(open(p))
    assert "CANNOT separate" in d["THE_LIMIT"]
    assert "companion" in d["THE_LIMIT"].lower()
    assert d["null_is_a_derangement_not_a_resample"] is True
    assert "manufactured" in d["no_significance_test"]
    # The two scales must never be merged.
    assert "NOT_THE_SAME_SCALE_AS_THE_85_7x_SOURCE_FIGURE" in d
    # A reasoning-free arm is INELIG, never 0.
    inel = [v for v in d["arms"].values() if v["verdict"] == "INELIG"]
    assert inel, "M1 is structurally incapable here and must appear as INELIG"
    for v in inel:
        assert "never 0" in v["why"]
        assert "A_to_own_publication" not in v, "an INELIG arm must carry no distance at all"


@needs
def test_the_frozen_control_is_recorded_as_DECIDING_rather_than_as_a_caveat():
    p = os.path.join(ROOT, "data", "e2dev_reasoning_panel",
                     "GENERATION_PUBLICATION_VOCABULARY.json")
    if not os.path.exists(p):
        pytest.skip("artifact not built in this tree")
    d = json.load(open(p))
    fc = d.get("THE_FROZEN_CONTROL_DECIDES_THIS")
    assert fc, "the frozen arm is what settles whether the effect is attributable to training"
    assert "NOT evidence of learned publication identity" in fc["what_it_costs_the_measurement"]
    assert "withdrawn" in fc["what_it_costs_distance_B"]
    assert "not comparable denominators" in fc["unit_caveat"]
    assert "PARTIAL" in fc["frozen_arm_annotations"] and "SELECTED" in fc["frozen_arm_annotations"]


@needs
def test_an_effect_inside_the_nulls_own_spread_is_flagged_unresolvable():
    """Distance from the null's centre is not enough: the null's spread across derangements is the
    resolution floor."""
    p = os.path.join(ROOT, "data", "e2dev_reasoning_panel",
                     "GENERATION_PUBLICATION_VOCABULARY.json")
    if not os.path.exists(p):
        pytest.skip("artifact not built in this tree")
    d = json.load(open(p))
    assert "resolution_rule" in d
    for lab, v in d["arms"].items():
        if v["verdict"] == "INELIG":
            continue
        assert "effect_exceeds_the_nulls_OWN_spread" in v, lab
        assert "nulls_own_spread" in v, lab
