"""Guards on the E2Dev metric scripts. Each test proves the guard FIRES and that the normal
path still works -- a refusal that refuses everything is not a guard, it is a broken script.

The three guards under test each exist because the defect they catch produced a well-formed,
plausible number rather than an error:

  multi-arm file   e1dev_rules/predictions.jsonl holds frequent_edit AND random_edit
                   concatenated (100 attempts/query). Merging them yields a stream that is
                   neither arm; the blended P@50 coincided with frequent_edit and was reported
                   under one arm's name for two commits.
  K above budget   slicing [:50] of a 10-attempt stream returns the same 10 molecules, so the
                   K=25/50 cells repeated K=10 while implying a budget never generated.
  prompt contract  the committed generator hardcodes Mode.A while the reference stream is Mode B,
                   so a run could silently answer a different question.
"""
from __future__ import annotations
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "experiments/covalentformer/v9_3_1/paper_level_recovery.py")
SCAF = os.path.join(ROOT, "experiments/covalentformer/v9_3_1/scaffold_strata.py")
PANEL = os.path.join(ROOT, "data/e2dev_panel/E2Dev_scoring_only.json")
INPUTS_DIR = "/private/tmp/claude-501/s/155289571832/scratchpad/e2_inputs"


def _need(path, what):
    if not os.path.exists(path):
        pytest.skip("%s is absent (%s)" % (what, path))


def _run(script, *args):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), CUDA_VISIBLE_DEVICES="")
    return subprocess.run([sys.executable, script, *args], capture_output=True, text=True,
                          cwd=ROOT, env=env, timeout=1800)


def _stream(tmp_path, queries, k, method_id="m", name="s.jsonl"):
    """A minimal stream: k attempts for each query id, one arm."""
    p = tmp_path / name
    with open(p, "w") as fh:
        for q in queries:
            for i in range(k):
                fh.write(json.dumps({"query_id": q, "attempt_index": i, "method_id": method_id,
                                     "status": "ok", "product_smiles_raw": "CCO"}) + "\n")
    return str(p)


def _panel_queries(n):
    _need(PANEL, "the E2Dev panel")
    return list(json.load(open(PANEL)))[:n]


# ---------------------------------------------------------------- multi-arm refusal

def test_a_multi_arm_file_is_refused_rather_than_merged(tmp_path):
    qs = _panel_queries(3)
    p = tmp_path / "two_arms.jsonl"
    with open(p, "w") as fh:
        for arm in ("frequent_edit", "random_edit"):
            for q in qs:
                for i in range(4):
                    fh.write(json.dumps({"query_id": q, "attempt_index": i, "method_id": arm,
                                         "status": "ok", "product_smiles_raw": "CCO"}) + "\n")
    r = _run(SCAF, "--panel", PANEL, "--panel-name", "T", "--arm", "x=%s" % p,
             "--out", str(tmp_path / "o.json"))
    assert "REFUSED" in r.stdout + r.stderr, r.stdout[-800:]
    assert "frequent_edit" in r.stdout + r.stderr


def test_the_multi_arm_refusal_is_not_vacuous_a_single_arm_file_scores(tmp_path):
    """The same file with ONE method_id must score. Without this, the guard could be refusing
    every JSONL and the test above would still pass."""
    s = _stream(tmp_path, _panel_queries(3), 4, method_id="only_one")
    r = _run(SCAF, "--panel", PANEL, "--panel-name", "T", "--arm", "x=%s" % s,
             "--out", str(tmp_path / "o.json"))
    assert "REFUSED" not in r.stdout, r.stdout[-800:]
    assert "x " in r.stdout or "x\t" in r.stdout or " x " in r.stdout


def test_an_explicit_arm_selector_picks_one_arm_from_a_multi_arm_file(tmp_path):
    qs = _panel_queries(3)
    p = tmp_path / "two_arms.jsonl"
    with open(p, "w") as fh:
        for arm, smi in (("a_arm", "CCO"), ("b_arm", "CCC")):
            for q in qs:
                for i in range(4):
                    fh.write(json.dumps({"query_id": q, "attempt_index": i, "method_id": arm,
                                         "status": "ok", "product_smiles_raw": smi}) + "\n")
    r = _run(SCAF, "--panel", PANEL, "--panel-name", "T", "--arm", "sel=%s#a_arm" % p,
             "--out", str(tmp_path / "o.json"))
    assert "REFUSED" not in r.stdout, r.stdout[-800:]


def test_an_absent_method_id_is_refused_not_silently_empty(tmp_path):
    s = _stream(tmp_path, _panel_queries(2), 3, method_id="present_arm")
    r = _run(SCAF, "--panel", PANEL, "--panel-name", "T",
             "--arm", "x=%s#no_such_arm" % s, "--out", str(tmp_path / "o.json"))
    out = r.stdout + r.stderr
    assert "no rows with method_id" in out, out[-800:]
    assert "present_arm" in out, "the refusal must name what IS present"


# ---------------------------------------------------------------- K above the generated budget

def test_a_K_above_the_generated_budget_is_unavailable_not_the_budget_repeated(tmp_path):
    s = _stream(tmp_path, _panel_queries(4), 10)
    out = tmp_path / "o.json"
    r = _run(SCAF, "--panel", PANEL, "--panel-name", "T", "--arm", "x=%s" % s, "--out", str(out))
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
    d = json.load(open(out))["arms"]["x"]
    assert d["generated_budget"] == 10
    for K in ("25", "50"):
        assert d["k"][K]["cell_status"] == "UNAVAILABLE", d["k"][K]
        assert "budget is K=10" in d["k"][K]["reason"]
    assert d["k"]["10"].get("cell_status") != "UNAVAILABLE", "K at the budget must still score"


def test_the_budget_guard_does_not_fire_at_or_below_the_budget(tmp_path):
    """Non-vacuity in the other direction: a 50-attempt stream must report every K."""
    s = _stream(tmp_path, _panel_queries(3), 50)
    out = tmp_path / "o.json"
    r = _run(SCAF, "--panel", PANEL, "--panel-name", "T", "--arm", "x=%s" % s, "--out", str(out))
    assert r.returncode == 0, r.stdout[-800:]
    d = json.load(open(out))["arms"]["x"]
    assert d["generated_budget"] == 50
    for K in ("1", "5", "10", "25", "50"):
        assert d["k"][K].get("cell_status") != "UNAVAILABLE", (K, d["k"][K])


def test_paper_recovery_applies_the_same_budget_rule(tmp_path):
    _need(os.path.join(INPUTS_DIR, "d5k"), "the D5K corpus tables")
    s = _stream(tmp_path, _panel_queries(4), 10)
    out = tmp_path / "o.json"
    r = _run(PAPER, "--inputs-dir", INPUTS_DIR, "--panel", PANEL, "--panel-name", "T",
             "--arm", "x=%s" % s, "--out", str(out))
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
    d = json.load(open(out))["arms"]["x"]
    assert d["generated_budget"] == 10
    assert d["k"]["50"]["cell_status"] == "UNAVAILABLE"


# ---------------------------------------------------------------- series stays unobtainable

def test_series_is_never_rendered_as_a_zero(tmp_path):
    _need(os.path.join(INPUTS_DIR, "d5k"), "the D5K corpus tables")
    s = _stream(tmp_path, _panel_queries(3), 50)
    out = tmp_path / "o.json"
    r = _run(PAPER, "--inputs-dir", INPUTS_DIR, "--panel", PANEL, "--panel-name", "T",
             "--arm", "x=%s" % s, "--out", str(out))
    assert r.returncode == 0, r.stdout[-800:]
    doc = json.load(open(out))
    assert "UNOBTAINABLE" in doc["series_level"]
    k = doc["arms"]["x"]["k"]["50"]
    assert isinstance(k["S"], str) and "UNOBTAINABLE" in k["S"], k["S"]
    assert k["S"] != 0 and k["S"] != "0"


def test_the_parent_is_required_and_refused_rather_than_guessed(tmp_path):
    """E1Dev keeps parents in its inputs file; a stratum defined against a guessed parent is a
    different stratum under the same name."""
    e1 = os.path.join(ROOT, "data/e1dev_panel/as_delivered/E1Dev_scoring_only.json")
    _need(e1, "the E1Dev panel")
    s = _stream(tmp_path, list(json.load(open(e1)))[:3], 10)
    r = _run(SCAF, "--panel", e1, "--panel-name", "T", "--arm", "x=%s" % s,
             "--out", str(tmp_path / "o.json"))
    out = r.stdout + r.stderr
    assert "pass --inputs" in out or "parent_smiles" in out, out[-600:]
