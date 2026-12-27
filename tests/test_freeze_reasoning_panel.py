"""Guards for the frozen E2Dev reasoning panel, each with its NON-VACUITY PAIR.

Every refusal below ships beside a case that must still be ACCEPTED. A guard tested only in the
direction that refuses cannot be told apart from a guard that refuses everything, and this project
has shipped an unreachable accept path before.
"""
import importlib.util
import json
import os
import shutil
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOD_PATH = os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1",
                        "freeze_reasoning_panel.py")

spec = importlib.util.spec_from_file_location("freeze_reasoning_panel", MOD_PATH)
frp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frp)

PANEL_REL = frp.PINNED["panel"][0]
EXP_REL = frp.PINNED["exposure"][0]
HAVE_INPUTS = all(os.path.exists(os.path.join(ROOT, frp.PINNED[k][0])) for k in frp.PINNED)
needs_inputs = pytest.mark.skipif(
    not HAVE_INPUTS,
    reason=f"pinned panel inputs absent from this checkout ({PANEL_REL}); "
           "they are gitignored data, so this skips on a fresh clone")


# ---------------------------------------------------------------- accept direction (non-vacuity)

@needs_inputs
def test_ACCEPTS_the_real_inputs_and_selects_exactly_100():
    """NON-VACUITY: the guards must let the genuine panel through."""
    man = frp.build(ROOT)
    assert man["n_selected"] == 100
    assert len(man["query_ids"]) == 100 == len(set(man["query_ids"]))
    assert man["pool_size"] == 353


@needs_inputs
def test_ACCEPTS_and_is_deterministic_across_two_builds():
    a = frp.build(ROOT)
    b = frp.build(ROOT)
    assert a["query_ids"] == b["query_ids"]
    assert a["query_ids_sha256"] == b["query_ids_sha256"]


@needs_inputs
def test_every_selected_query_carries_ground_truth_reasoning_RECOMPUTED():
    """Recomputed from the text, not read off a flag: a boolean over a possibly-empty column is
    an absence trap no denominator discipline catches."""
    man = frp.build(ROOT)
    panel = json.load(open(os.path.join(ROOT, PANEL_REL)))
    for q in man["query_ids"]:
        r = panel[q].get("reasoning") or {}
        assert (r.get("hypothesis") or "").strip(), q
        assert (r.get("strategy") or "").strip(), q


@needs_inputs
def test_allocation_never_exceeds_its_cell_and_floors_at_one():
    man = frp.build(ROOT)
    assert sum(c["selected"] for c in man["cells"].values()) == 100
    for name, c in man["cells"].items():
        assert c["selected"] >= 1, f"{name} vanished from the panel"
        assert c["selected"] <= c["pool"], name


# ---------------------------------------------------------------------- refuse direction

def test_REFUSES_an_arm_output_path_as_an_input():
    """Outcome-independence is structural, not a promise."""
    with pytest.raises(frp.FreezeError, match="outcome-dependent"):
        frp.assert_no_arm_inputs(["data/baselines/e2dev_m3/PANEL_M3_E2Dev.json"])
    with pytest.raises(frp.FreezeError, match="outcome-dependent"):
        frp.assert_no_arm_inputs(["data/baselines/_incoming_m2/PANEL_M2_complete.json"])


def test_ACCEPTS_the_panel_paths_as_inputs():
    """NON-VACUITY for the guard above: it must not refuse the legitimate inputs."""
    frp.assert_no_arm_inputs([PANEL_REL, EXP_REL, frp.PINNED["categories_source"][0]])


@needs_inputs
def test_REFUSES_a_changed_pinned_input():
    with tempfile.TemporaryDirectory() as td:
        for k in frp.PINNED:
            rel = frp.PINNED[k][0]
            dst = os.path.join(td, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(os.path.join(ROOT, rel), dst)
        # tamper with one byte of the panel
        p = os.path.join(td, PANEL_REL)
        d = json.load(open(p))
        d.pop(sorted(d)[0])
        json.dump(d, open(p, "w"))
        with pytest.raises(frp.FreezeError, match="CHANGED"):
            frp.build(td)


@needs_inputs
def test_REFUSES_an_absent_pinned_input():
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(frp.FreezeError, match="ABSENT"):
            frp.build(td)


def test_REFUSES_selecting_more_than_the_pool_holds():
    with pytest.raises(frp.FreezeError, match="cannot select"):
        frp.largest_remainder({("a", "1"): ["q1", "q2"]}, 5)


def test_ACCEPTS_an_allocation_that_fits():
    """NON-VACUITY: largest_remainder must still allocate when the pool is adequate."""
    cells = {("unexposed_only", "1"): [f"q{i}" for i in range(175)],
             ("exposed_only", "0"): [f"e{i}" for i in range(5)]}
    alloc = frp.largest_remainder(cells, 100)
    assert sum(alloc.values()) == 100
    assert all(v >= 1 for v in alloc.values())


# ------------------------------------------------------------------ the stratifiers themselves

def test_exposure_stratum_separates_three_states():
    assert frp.exposure_stratum({"references": [{"exposed": False}]}) == "unexposed_only"
    assert frp.exposure_stratum({"references": [{"exposed": True}]}) == "exposed_only"
    assert frp.exposure_stratum(
        {"references": [{"exposed": True}, {"exposed": False}]}) == "mixed"


def test_uncategorised_is_its_own_level_not_a_zero():
    assert frp.categories_of("Find analogues with much less hERG liability.") == ["safety_tox"]
    assert frp.categories_of("Make something nicer.") == []
    assert frp.categories_of("improve potency and metabolic stability") == ["adme_pk", "potency"]
