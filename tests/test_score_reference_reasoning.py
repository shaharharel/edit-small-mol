"""The reference-supervision control: does the 58.3% come from the model or from the corpus?

The defect these tests exist to prevent is the one that nearly shipped: `classify` returns a TUPLE
``(class, reason)``, a Counter keyed by that tuple answers 0 to every class looked up BY STRING,
and the result was an exact 0.0% generic-or-goal-only on 9,271 and 1,379 records -- a clean,
plausible, entirely manufactured zero in the one cell the comparison exists to measure.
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
                      "score_reference_reasoning.py")


def _load():
    spec = importlib.util.spec_from_file_location("srr", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


try:
    srr = _load()
    HAVE = True
except Exception:                                                       # pragma: no cover
    HAVE = False

needs = pytest.mark.skipif(not HAVE, reason="rdkit/classifier unavailable")


@needs
def test_classify_returns_a_TUPLE_so_a_string_keyed_counter_would_read_zero():
    """The regression that produced an exact 0.0% on 10,650 records."""
    v = srr._rc.classify("<hypothesis>Replace the ring</hypothesis>", "CCO", "CCN")
    assert isinstance(v, tuple) and len(v) == 2
    import collections
    wrong = collections.Counter()
    wrong[v] += 1
    assert wrong["2or3_changed_edit_described"] == 0, (
        "keying by the tuple and looking up by string is the defect; if this ever becomes "
        "non-zero the shape has changed and score() must be revisited")
    assert v[0] in srr.CLASSES


@needs
def test_plain_text_parses_as_NOTHING_which_is_why_the_wrap_is_a_matched_treatment():
    """Unwrapped chemist text put 100% of records into no_reasoning_emitted."""
    bare, _ = srr._rc.classify("Replace the ring with a pyridine", "CCO", "CCN")
    assert bare == "no_reasoning_emitted"
    wrapped, _ = srr._rc.classify("<hypothesis>Replace the ring with a pyridine</hypothesis>",
                                  "CCO", "CCN")
    assert wrapped != "no_reasoning_emitted"


@needs
def test_score_wraps_and_classifies_rather_than_reporting_zeros():
    rows = [{"text": "Replace the ring with a pyridine", "product": "CCO", "parent": "CCN",
             "paper_id": "doc_1"},
            {"text": "Improving potency is desirable", "product": "CCO", "parent": "CCN",
             "paper_id": "doc_2"}]
    out = srr.score(rows, "t")
    assert out["n_parseable"] == 2, "wrapped text must parse"
    assert out["classes"]["no_reasoning_emitted"] == 0
    assert sum(out["classes"].values()) == out["n_records"] == 2
    assert out["class_counts_sum_check"] == 2
    assert out["generic_or_goal_only_pct"] is not None


@needs
def test_an_unknown_class_REFUSES_rather_than_counting_as_zero_everywhere():
    real = srr._rc.classify
    try:
        srr._rc.classify = lambda *a, **k: ("a_class_nobody_declared", "")
        with pytest.raises(SystemExit) as e:
            srr.score([{"text": "x", "product": "CCO", "parent": "CCN"}], "t")
        assert "unknown class" in str(e.value)
    finally:
        srr._rc.classify = real


@needs
def test_the_lexicon_audit_reports_the_operation_verbs_it_CANNOT_see():
    """VERSION-AWARE. This test used to assert that vary/fill/constrain are all absent, which
    encoded the v1 GAP as a specification -- so it failed when the gap was closed, which is a test
    behaving correctly rather than a regression. It now pins BOTH sides: v2 sees the verbs the hand
    inspection evidenced, and STILL cannot see `fill`, which was rejected on measurement because it
    mostly matches "solvent-filled". The upper-bound consequence therefore survives the fix."""
    import importlib.util as _iu

    def _aud(ver):
        os.environ["REASONING_LEXICON"] = ver
        sp = _iu.spec_from_file_location("srr_" + ver, SCRIPT)
        m = _iu.module_from_spec(sp)
        sp.loader.exec_module(m)
        return m.audit_lexicon()

    try:
        a1, a2 = _aud("v1"), _aud("v2")
    finally:
        os.environ["REASONING_LEXICON"] = "v2"

    # v1: the gap the hand inspection measured.
    assert {"vary", "fill", "constrain"} <= set(a1["operation_verbs_ABSENT"])
    # v2: the evidenced verbs are now visible.
    assert {"vary", "constrain"} <= set(a2["operation_verbs_present"])
    # v2: `fill` is STILL absent, by decision rather than by oversight.
    assert "fill" in set(a2["operation_verbs_ABSENT"]), (
        "fill was rejected on measurement -- it mostly matches 'solvent-filled' -- so the one "
        "genuine 'Fill the hydrophobic cavity' case stays rejected and the rate stays an upper bound")
    for a in (a1, a2):
        assert {"replace", "introduce"} <= set(a["operation_verbs_present"])
        assert "UPPER BOUND" in a["consequence"]
    # The inconsistency is a measurement, not a remark: one noun form matches and one does not.
    ni = a1["noun_form_inconsistency"]
    assert ni["substitutions"] is True and ni["substituents"] is False


@needs
def test_a_source_that_parses_NOTHING_is_refused_not_reported_as_zeros():
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "t.jsonl")
        with open(bad, "w") as fh:
            # Present rows, but no reasoning text at all -> 0 usable records.
            for i in range(3):
                fh.write(json.dumps({"parent_smiles": "CCN", "product": "CCO",
                                     "paper_id": f"d{i}"}) + "\n")
        p = subprocess.run([sys.executable, SCRIPT, "--training", f"x={bad}",
                            "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 3, p.stderr
        assert "indistinguishable" in p.stderr or "0 usable" in p.stderr


@needs
def test_product_is_read_from_the_key_that_HOLDS_it():
    """`product_smiles` is None on these rows while `product` carries the value."""
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, "t.jsonl")
        with open(f, "w") as fh:
            fh.write(json.dumps({"parent_smiles": "CCN", "product": "CCO",
                                 "product_smiles": None, "strategy": "Replace the ring",
                                 "paper_id": "d1"}) + "\n")
        rows = srr._rows_from_training(f)
        assert len(rows) == 1 and rows[0]["product"] == "CCO"


@needs
def test_no_source_at_all_is_refused():
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, SCRIPT, "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 2 and "at least one" in p.stderr
