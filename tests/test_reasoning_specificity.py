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


# ------------------------------------------- length matching, and its control can FAIL

def _words(n, salt=""):
    """n DISTINCT alphabetic words. Digits are invisible to the >=3-letter token regex, so a
    fixture built from tok001/tok002 collapses to the single token 'tok' -- which is how the first
    version of these tests failed, in the fixture rather than in the code."""
    alpha = "abcdefghijklmnopqrstuvwxyz"
    return [f"{salt}{alpha[i // 26]}{alpha[i % 26]}x" for i in range(n)]


def _unit(q, n_tokens, salt=""):
    """A unit whose token set has exactly n_tokens words, inside the declared band."""
    return (q, " ".join(_words(n_tokens, salt)))


def test_length_matched_overlap_is_NOT_EXAMINABLE_when_its_control_collapses():
    """Both rates zero means no resolution -- never 'the best arm'."""
    units = [_unit("q1", 20, "a"), _unit("q2", 20, "b"), _unit("q3", 20, "c")]
    paper = {"q1": "doc_A", "q2": "doc_B", "q3": "doc_C"}   # no same-paper pair at all
    r = rs.length_matched_overlap(units, paper)
    assert r["same_paper_control"]["hits"] == 0
    assert r["control_passes"] is False and r["examinable"] is False
    assert "not_examinable" in r["verdict"]
    assert "best arm" in r["verdict"], "the verdict must say how it may NOT be read"


def test_length_matched_overlap_IS_examinable_when_the_control_registers():
    """NON-VACUITY: the not_examinable branch must not be unconditional."""
    shared = " ".join(_words(20))
    units = [("q1", shared), ("q2", shared), ("q3", _unit("q3", 20, "z")[1])]
    paper = {"q1": "doc_A", "q2": "doc_A", "q3": "doc_B"}    # q1,q2 same paper and identical
    r = rs.length_matched_overlap(units, paper)
    assert r["same_paper_control"]["hits"] >= 1
    assert r["control_passes"] is True and r["examinable"] is True
    assert "examinable:" in r["verdict"]


def test_units_outside_the_declared_band_are_excluded():
    units = [_unit("q1", 5, "a"), _unit("q2", 100, "b"), _unit("q3", 20, "c")]
    paper = {"q1": "doc_A", "q2": "doc_B", "q3": "doc_C"}
    r = rs.length_matched_overlap(units, paper)
    assert r["n_units_in_band"] == 1, "only the 20-token unit sits inside [14, 34]"
    assert r["band"] == [14, 34] and "p10-p90" in r["band_provenance"]


@needs
def test_the_scope_flag_is_REQUIRED_and_never_defaulted():
    """A scope arriving by omission is how a default silently selects a regime."""
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, SCRIPT, "--scoring-panel", PANEL,
                            "--arm", f"M3={ARM}", "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 2
        assert "--restrict-to" in p.stderr and "--all-queries" in p.stderr


# ------------------------------------------- within-query diversity shares ONE unit definition

def test_within_query_diversity_reads_a_DIRECT_arm_via_attempts():
    """A direct arm's reasoning is in attempts, not plans. Reading `plans` returns
    not_examinable over the wrong unit -- which is what the first version did for M2 and M0-HSY."""
    # The tags are load-bearing: a direct arm's reasoning is extracted from <hypothesis>...,
    # which the real M2 and M0-HSY streams carry on every attempt. The first version of this
    # fixture used bare text, generation_units returned [], and the test failed against correct
    # code -- a fixture is an instrument too, and this is the second such failure in this file.
    tag = lambda w: f"<hypothesis>{' '.join(w)}</hypothesis>"
    rows = [{"query_id": "q1", "attempts": [
        {"raw_text": tag(_words(20, "a"))}, {"raw_text": tag(_words(20, "b"))}]}]
    r = rs.within_query_diversity(rows)
    assert r["examinable"] is True
    assert r["n_queries"] == 1 and r["per_query"][0]["n_plans"] == 2


def test_within_query_diversity_reads_a_CHAIN_arm_via_plans():
    rows = [{"query_id": "q1", "attempts": [{"plan_index": 0}, {"plan_index": 1}],
             "plans": [{"hypothesis": " ".join(_words(20, "a"))},
                       {"hypothesis": " ".join(_words(20, "b"))}]}]
    r = rs.within_query_diversity(rows)
    assert r["examinable"] is True, "a chain arm must be read through its plans"


def test_within_query_diversity_is_NOT_EXAMINABLE_with_one_text_per_query():
    rows = [{"query_id": "q1",
              "attempts": [{"raw_text": f"<hypothesis>{' '.join(_words(20))}</hypothesis>"}]}]
    r = rs.within_query_diversity(rows)
    assert r["examinable"] is False and "not_examinable" in r["verdict"]


def test_within_query_diversity_CLAIMS_NO_DIRECTION():
    """A marginal median ranked five arms backwards on MaxTan in this project."""
    tag = lambda w: f"<hypothesis>{' '.join(w)}</hypothesis>"
    rows = [{"query_id": f"q{i}", "attempts": [
        {"raw_text": tag(_words(20, "a"))}, {"raw_text": tag(_words(20, "b"))}]}
        for i in range(3)]
    r = rs.within_query_diversity(rows)
    assert r["direction_claimed"] is False
    assert "paired" in r["note"].lower() and "owed" in r["note"].lower()
    assert "count, not a similarity ranking" in r["strongest_judge_free_statement"]
