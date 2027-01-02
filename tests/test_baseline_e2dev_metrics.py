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


@pytest.fixture
def paper_inputs(tmp_path):
    """Budget/series guards need a readable table, never a private scratchpad."""
    import pandas as pd
    explicit = os.environ.get("SARSMITH_E2DEV_INPUTS")
    if explicit:
        return explicit
    _need(PANEL, "the E2Dev panel")
    with open(PANEL) as f:
        panel = json.load(f)
    rows = [dict(pair_uid=f"fixture-{q}-{i}", paper_id=r["paper_id"],
                 structures_resolved="1", null_edit="0", product_smiles=y)
            for q, r in panel.items() for i, y in enumerate(r["direct"])]
    # Use only the tracked panel's examples. No scientific rates use these fixtures.
    for i, name in enumerate(("CF-v93-Claude-2K", "CF-v93-GPT-3K")):
        folder = tmp_path / "d5k" / "tables" / name
        folder.mkdir(parents=True)
        pd.DataFrame(rows[i::2]).to_parquet(folder / "pairs.parquet", index=False)
    return str(tmp_path)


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


def test_paper_recovery_applies_the_same_budget_rule(tmp_path, paper_inputs):
    s = _stream(tmp_path, _panel_queries(4), 10)
    out = tmp_path / "o.json"
    r = _run(PAPER, "--inputs-dir", paper_inputs, "--panel", PANEL, "--panel-name", "T",
             "--arm", "x=%s" % s, "--out", str(out))
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
    d = json.load(open(out))["arms"]["x"]
    assert d["generated_budget"] == 10
    assert d["k"]["50"]["cell_status"] == "UNAVAILABLE"


# ---------------------------------------------------------------- series stays unobtainable

def test_series_is_never_rendered_as_a_zero(tmp_path, paper_inputs):
    s = _stream(tmp_path, _panel_queries(3), 50)
    out = tmp_path / "o.json"
    r = _run(PAPER, "--inputs-dir", paper_inputs, "--panel", PANEL, "--panel-name", "T",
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


# ---------------------------------------------------------------- ragged-grid detector
# These exist because the detector shipped INVERTED: arms whose JSON predated the
# generated_budget field carried None, the known set was {10}, min == max, and it announced
# "ALL ARMS RAN THE SAME BUDGET (K=10)" for a panel holding a K=10 arm beside seven K=50 arms.
# An absent value collapsed into agreement and hid the ragged grid the rule exists to surface.

def _levels_doc(budgets):
    """A minimal levels document: {arm: generated_budget or None}."""
    arms = {}
    for label, b in budgets.items():
        k = {}
        for K in (1, 5, 10, 25, 50):
            if b is not None and K > b:
                k[str(K)] = {"cell_status": "UNAVAILABLE",
                             "reason": "budget is K=%d; K=%d was never generated" % (b, K)}
            else:
                k[str(K)] = {"D": 1, "E": 1, "P": 2, "n": 10, "P_only_beyond_D_E": 1,
                             "S": "UNOBTAINABLE"}
        a = {"cell_status": "MEASURED", "n_scored": 10, "k": k}
        if b is not None:
            a["generated_budget"] = b
        arms[label] = a
    return {"panel": "T", "n_queries": 10, "arms": arms}


def _render(doc):
    import io
    import contextlib
    sys.path.insert(0, os.path.join(ROOT, "experiments/covalentformer/v9_3_1"))
    import report_tables as rt
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rt.section_levels(doc, "t")
    return buf.getvalue()


def test_a_uniform_budget_panel_is_not_labelled_restricted():
    out = _render(_levels_doc({"a": 50, "b": 50, "c": 50}))
    assert "ALL ARMS RAN THE SAME BUDGET (K=50)" in out, out[:600]
    assert "restricted-budget row" not in out
    assert "PRIMARY" not in out, "a uniform panel has no ragged grid to lead on"


def test_a_mixed_budget_panel_is_labelled_and_lists_the_budgets():
    out = _render(_levels_doc({"full": 50, "short": 10}))
    assert "PRIMARY COMPARISON IS K=10" in out, out[:600]
    assert "measured budgets" in out and "short K=10" in out and "full K=50" in out
    assert "restricted-budget row" in out


def test_an_unrecorded_budget_is_unknown_and_never_read_as_uniform():
    """The exact inversion that shipped: one arm with no recorded budget beside full arms."""
    out = _render(_levels_doc({"full_a": 50, "full_b": 50, "no_record": None}))
    assert "BUDGET NOT RECORDED" in out, out[:600]
    assert "UNKNOWN" in out
    assert "no_record" in out
    assert "ALL ARMS RAN THE SAME BUDGET" not in out, \
        "an absent budget must not collapse into agreement"


def test_the_one_directional_prefix_asymmetry_is_stated_not_implied():
    """K=10 must read as THE comparison, not as pending K=50."""
    out = _render(_levels_doc({"full": 50, "short": 10}))
    assert "cannot be extended to K=50" in out
    assert "THE COMPARISON, not a placeholder" in out


def test_series_is_unobtainable_in_the_rendered_table_not_zero():
    """The S COLUMN specifically must never hold a number. D/E/P may legitimately be 0, so the
    assertion has to read the S field of each row rather than scan the whole table -- a
    whole-table scan cannot tell a legitimate 0 in D from an illegitimate 0 in S."""
    doc = _levels_doc({"a": 50})
    out = _render(doc)
    assert "UNOBTAINABLE" in out, "the header must declare the level unobtainable"
    header = [ln for ln in out.splitlines() if "S series" in ln]
    assert header, "the table must have an S column at all"
    col = header[0].index("S series")
    rows = [ln for ln in out.splitlines() if ln.strip().startswith("a ")]
    assert rows, "the arm's rows must render"
    for ln in rows:
        field = ln[col:col + 11].strip()
        assert field.startswith("UNOBTAIN"), "S column held %r, not an unobtainable marker" % field
        assert field not in ("0", "0/10", "0.0"), "S rendered as a zero: %r" % field


def test_the_series_assertion_is_not_vacuous():
    """If the S column could hold a number, the test above must fail. Proven by rendering a
    document whose S field is a 0 and checking the same inspection rejects it."""
    doc = _levels_doc({"a": 50})
    for K in doc["arms"]["a"]["k"]:
        doc["arms"]["a"]["k"][K]["S"] = 0
    import report_tables as rt
    saved = rt.cell

    def numeric_S(k, field):          # a deliberately broken renderer that prints S as a number
        return "0" if field == "S" else saved(k, field)
    rt.cell = numeric_S
    try:
        out = _render(doc)
    finally:
        rt.cell = saved
    header = [ln for ln in out.splitlines() if "S series" in ln][0]
    col = header.index("S series")
    rows = [ln for ln in out.splitlines() if ln.strip().startswith("a ")]
    bad = [ln[col:col + 11].strip() for ln in rows]
    assert any(f == "0" for f in bad), (
        "the probe failed to produce a numeric S column, so the test above proves nothing: %s"
        % bad)
