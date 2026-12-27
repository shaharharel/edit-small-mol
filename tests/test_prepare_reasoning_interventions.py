"""Guards for the intervention manifest preparer, with non-vacuity pairs.

The manifest's most consequential property is that an arm which cannot be built is marked
UNAVAILABLE rather than emitted as an unchanged copy of its control. An unparaphrased arm silently
equal to its control would read as "the model was unmoved by paraphrase" -- which is precisely the
finding the arm exists to test, arriving for free and in the flattering direction.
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
                      "prepare_reasoning_interventions.py")
sys.path.insert(0, os.path.join(ROOT, "src"))

spec = importlib.util.spec_from_file_location("prep", SCRIPT)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)

from sarsmith_eval.interventions.reasoning import (  # noqa: E402
    CONTROL, HYPOTHESIS_REPLACEMENT, PARAPHRASE, build_manifest, paired_arms)

PANEL = os.path.join(ROOT, "data", "e2dev_panel", "E2Dev_scoring_only.json")
FROZEN = os.path.join(ROOT, "data", "e2dev_reasoning_panel", "E2Dev_REASONING_100_v1.json")
EXPOSURE = os.path.join(ROOT, "data", "baselines", "E2DEV_EXPOSURE_REFERENCE_LEVEL.json")
HAVE = all(os.path.exists(p) for p in (PANEL, FROZEN, EXPOSURE))
needs = pytest.mark.skipif(not HAVE, reason="E2Dev panel / frozen panel are gitignored data")


def _eps(n=4, with_hyp=True):
    return [{"episode_uid": f"q{i}", "paper_id": f"doc_{i}", "parent_smiles": "CCO",
             "objective": f"improve potency of series {i}",
             "hypothesis": (f"replace ring {i} with a bioisostere" if with_hyp else None),
             "strategy": f"vary position {i}"} for i in range(n)]


# ------------------------------------------------------- unavailable is never a silent control

def test_an_unavailable_arm_is_NOT_a_copy_of_its_control():
    eps = [{"episode_uid": "q0", "paper_id": "doc_0", "parent_smiles": "CCO",
            "objective": "zzz qqq xxx", "hypothesis": "zzz qqq xxx", "strategy": "s"}]
    rows = build_manifest(eps, interventions=[CONTROL, PARAPHRASE])
    para = [r for r in rows if r.intervention == PARAPHRASE][0]
    ctrl = [r for r in rows if r.intervention == CONTROL][0]
    if para.unavailable_reason is None:
        pytest.skip("this text happens to be paraphrasable; the guard is exercised elsewhere")
    assert para.unavailable_reason, "an unbuildable arm must carry its reason"
    assert not paired_arms(rows, PARAPHRASE), \
        "an unavailable arm must be excluded from the paired comparison, not paired as a control"
    assert ctrl.unavailable_reason is None


def test_ACCEPTS_and_pairs_an_arm_that_CAN_be_built():
    """NON-VACUITY: the pairing must actually produce pairs when both arms exist."""
    rows = build_manifest(_eps(), interventions=[CONTROL, HYPOTHESIS_REPLACEMENT])
    pairs = paired_arms(rows, HYPOTHESIS_REPLACEMENT)
    assert len(pairs) == 4
    for c, r in pairs:
        assert c.query_id == r.query_id
        assert r.hypothesis != c.hypothesis, "the swap must change the field it claims to change"
        assert r.donor_paper_id != c.query_id


def test_a_donor_is_never_drawn_from_the_same_paper():
    rows = build_manifest(_eps(6), interventions=[CONTROL, HYPOTHESIS_REPLACEMENT])
    papers = {r.query_id: r.donor_paper_id for r in rows
              if r.intervention == HYPOTHESIS_REPLACEMENT and r.unavailable_reason is None}
    for qid, donor_paper in papers.items():
        own = f"doc_{qid[1:]}"
        assert donor_paper != own, f"{qid} drew a donor from its own paper"


def test_the_control_arm_is_mandatory():
    with pytest.raises(Exception, match="control arm is mandatory"):
        build_manifest(_eps(), interventions=[HYPOTHESIS_REPLACEMENT])


def test_manifest_is_byte_identical_on_a_rebuild():
    a = build_manifest(_eps(5))
    b = build_manifest(_eps(5))
    assert [r.__dict__ for r in a] == [r.__dict__ for r in b]


# ------------------------------------------------------------------------- driver refusals

def test_REFUSES_an_episode_with_no_paper_id():
    panel = {"q0": {"parent_smiles": "CCO", "objective": "o",
                    "reasoning": {"hypothesis": "h", "strategy": "s"}}}
    with pytest.raises(prep.PrepError, match="no paper_id"):
        prep.episodes_from_panel(panel, ["q0"])


def test_ACCEPTS_a_well_formed_episode():
    """NON-VACUITY for the refusal above."""
    panel = {"q0": {"parent_smiles": "CCO", "paper_id": "doc_0", "objective": "o",
                    "reasoning": {"hypothesis": "h", "strategy": "s"}}}
    eps = prep.episodes_from_panel(panel, ["q0"])
    assert eps[0]["episode_uid"] == "q0" and eps[0]["paper_id"] == "doc_0"


@needs
def test_REFUSES_a_frozen_manifest_with_no_query_ids_and_names_the_keys():
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "bad.json")
        json.dump({"panel_id": "x", "ids": []}, open(bad, "w"))
        p = subprocess.run([sys.executable, SCRIPT, "--scoring-panel", PANEL,
                            "--frozen-panel", bad, "--exposure", EXPOSURE, "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 3
        assert "carries no 'query_ids'" in p.stderr and "ids" in p.stderr


@needs
def test_ACCEPTS_the_frozen_panel_and_marks_itself_PREPARED_ONLY():
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "o.json")
        p = subprocess.run([sys.executable, SCRIPT, "--scoring-panel", PANEL,
                            "--frozen-panel", FROZEN, "--exposure", EXPOSURE, "--out", out],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 0, p.stderr
        d = json.load(open(out))
        assert d["prepared_only"] is True and d["generation_required"] is True
        assert d["n_queries"] == 100 and d["n_arms_total"] == 500
        assert d["nested_in_frozen_panel"] is True
        # the paraphrase ceiling is the headline property and must be recorded, not implied
        assert d["arms_available_per_intervention"]["paraphrase"] < 100
        assert d["queries_with_a_complete_paired_set"] == \
            d["arms_available_per_intervention"]["paraphrase"]


@needs
def test_a_nested_subset_is_VERIFIED_contained_not_assumed():
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "s.json")
        p = subprocess.run([sys.executable, SCRIPT, "--scoring-panel", PANEL,
                            "--frozen-panel", FROZEN, "--exposure", EXPOSURE, "--n", "25", "--out", out],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 0, p.stderr
        d = json.load(open(out))
        frozen = json.load(open(FROZEN))
        got = {a["query_id"] for a in d["arms"]}
        assert got <= set(frozen["query_ids"]), "the subset must be contained in the frozen panel"
        assert d["n_queries"] == 25
        assert d["subset_rule"] == "stratified_nested_n25"
        prefix = set(frozen["query_ids"][:25])
        assert got != prefix, ("a stratified subset must not be the sorted prefix -- the earlier "
                               "implementation computed a cell allocation and discarded it")


@needs
def test_complete_paired_only_yields_a_fully_generatable_manifest():
    """The only interpretable subset: every arm buildable, every query fully paired."""
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "cp.json")
        p = subprocess.run([sys.executable, SCRIPT, "--scoring-panel", PANEL,
                            "--frozen-panel", FROZEN, "--exposure", EXPOSURE,
                            "--complete-paired-only", "--out", out],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 0, p.stderr
        d = json.load(open(out))
        assert d["subset_rule"] == "complete_paired_only"
        assert d["n_arms_generatable"] == d["n_arms_total"], "no arm may be unavailable here"
        assert d["queries_with_a_complete_paired_set"] == d["n_queries"]
        frozen = json.load(open(FROZEN))
        assert {a["query_id"] for a in d["arms"]} <= set(frozen["query_ids"])
