"""Guards for the paper-controlled specificity driver, with non-vacuity pairs.

THE LOAD-BEARING TEST IS `test_sweep_FIRES_on_a_planted_cross_paper_duplicate`. On the real arm the
sweep returns 0 at every threshold, so a sweep that could only ever return 0 -- a wrong token
regex, an empty pair loop, a cross/same mix-up -- would be byte-indistinguishable from the genuine
result. A zero is only evidence once the instrument has been shown to be capable of a non-zero.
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
                      "reasoning_specificity.py")
sys.path.insert(0, os.path.join(ROOT, "src"))

spec = importlib.util.spec_from_file_location("reasoning_specificity", SCRIPT)
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)

PANEL = os.path.join(ROOT, "data", "e2dev_panel", "E2Dev_scoring_only.json")
ARM = os.path.join(ROOT, "data", "baselines", "e2dev_m3", "PANEL_M3_E2Dev.json")
FROZEN = os.path.join(ROOT, "data", "e2dev_reasoning_panel", "E2Dev_REASONING_100_v1.json")
HAVE = all(os.path.exists(p) for p in (PANEL, ARM, FROZEN))
needs = pytest.mark.skipif(not HAVE, reason="E2Dev panel/arm/frozen panel are gitignored data")


# --------------------------------------------------------- the sweep must be able to fire

def test_sweep_FIRES_on_a_planted_cross_paper_duplicate():
    """NON-VACUITY for every zero this driver reports."""
    shared = "replace the aniline ring with a pyridine bioisostere to reduce hERG binding"
    units = [("q1", shared), ("q2", shared), ("q3", "shorten the alkyl linker by one methylene")]
    paper_of = {"q1": "doc_A", "q2": "doc_B", "q3": "doc_C"}
    sw = rs.near_duplicate_sweep(units, paper_of)
    assert sw["at_or_above_threshold"]["1.0"]["cross_paper"] >= 1, \
        "an identical hypothesis under two papers must register at threshold 1.0"
    assert sw["cross_paper"]["max"] == 1.0


def test_sweep_separates_cross_paper_from_the_same_paper_null():
    shared = "replace the aniline ring with a pyridine bioisostere"
    units = [("q1", shared), ("q2", shared)]
    cross = rs.near_duplicate_sweep(units, {"q1": "doc_A", "q2": "doc_B"})
    same = rs.near_duplicate_sweep(units, {"q1": "doc_A", "q2": "doc_A"})
    assert cross["at_or_above_threshold"]["1.0"]["cross_paper"] == 1
    assert cross["at_or_above_threshold"]["1.0"]["same_paper"] == 0
    assert same["at_or_above_threshold"]["1.0"]["same_paper"] == 1
    assert same["at_or_above_threshold"]["1.0"]["cross_paper"] == 0


def test_sweep_reports_no_pairs_as_not_examinable_rather_than_zero():
    sw = rs.near_duplicate_sweep([("q1", "a single hypothesis")], {"q1": "doc_A"})
    assert sw["same_paper_null"]["n_pairs"] == 0
    assert "not_examinable" in sw["same_paper_null"]["note"]


# --------------------------------------------------------- the generation unit is task-dependent

def test_generation_unit_is_the_PLAN_for_a_chain_and_the_ATTEMPT_otherwise():
    """One plan serves several products; counting attempts would multiply each hypothesis."""
    chain = [{"query_id": "q1",
              "plans": [{"hypothesis": "h one"}, {"hypothesis": "h two"}],
              "attempts": [{"plan_index": 0}, {"plan_index": 0}, {"plan_index": 1}]}]
    assert rs.generation_units(chain) == [("q1", "h one"), ("q1", "h two")]

    direct = [{"query_id": "q2", "attempts": [
        {"raw_text": "<hypothesis>only this</hypothesis><product>C</product>"}]}]
    assert rs.generation_units(direct) == [("q2", "only this")]


def test_an_arm_with_no_reasoning_yields_no_units_not_a_zero_score():
    silent = [{"query_id": "q3", "attempts": [{"raw_text": "<product>CCO</product>"}]}]
    assert rs.generation_units(silent) == []
    split = rs.reuse_split(rs.adapt_rows(silent), {"q3": "doc_A"})
    assert split["eligible"] is False
    assert "not_examinable" in split["reason"]


# --------------------------------------------------------- refusals

def test_REFUSES_a_query_with_no_paper_id():
    rows = [{"query_id": "q1", "attempts": [
        {"raw_text": "<hypothesis>h</hypothesis>"}]}]
    with pytest.raises(rs.SpecificityError, match="no paper_id"):
        rs.reuse_split(rs.adapt_rows(rows), {})


def test_ACCEPTS_when_every_query_has_a_paper_id():
    """NON-VACUITY for the refusal above."""
    rows = [{"query_id": "q1", "attempts": [{"raw_text": "<hypothesis>h</hypothesis>"}]}]
    split = rs.reuse_split(rs.adapt_rows(rows), {"q1": "doc_A"})
    assert split["eligible"] is True


@needs
def test_REFUSES_a_manifest_with_no_query_ids_and_names_the_keys():
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "bad.json")
        json.dump({"panel_id": "x", "ids": []}, open(bad, "w"))
        p = subprocess.run([sys.executable, SCRIPT, "--scoring-panel", PANEL,
                            "--restrict-to", bad, "--arm", f"M3={ARM}",
                            "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 3
        assert "carries no 'query_ids'" in p.stderr and "ids" in p.stderr


@needs
def test_ACCEPTS_the_real_frozen_panel_end_to_end():
    """NON-VACUITY: the driver must still run on the genuine inputs."""
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "o.json")
        p = subprocess.run([sys.executable, SCRIPT, "--scoring-panel", PANEL,
                            "--restrict-to", FROZEN, "--arm", f"M3={ARM}", "--out", out],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 0, p.stderr
        d = json.load(open(out))
        m3 = d["arms"]["M3"]
        assert m3["n_queries_scored"] == 100
        assert m3["near_duplicate_sweep"]["n_units"] == 500, "100 queries x 5 plans"
        assert m3["paper_controlled_reuse"]["eligible"] is True
