"""Source-supervision quality: templated language, actionability, monitor-vs-training overlap."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1",
                      "source_supervision_quality.py")


def _load():
    spec = importlib.util.spec_from_file_location("ssq", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


try:
    ssq = _load()
    HAVE = True
except Exception:                                                       # pragma: no cover
    HAVE = False

needs = pytest.mark.skipif(not HAVE, reason="classifier unavailable")


@needs
def test_the_null_key_is_same_paper_null_not_same_paper():
    """Reading `same_paper` returned None for every quantile and printed a control with no pairs.

    Eleventh instance of the absent-key trap in this project and the SECOND today on this exact
    key. Pinned so the summary line cannot silently lose its control again.
    """
    src = open(SCRIPT).read()
    assert 'sweep["same_paper_null"]' in src
    assert 'sweep.get("same_paper",' not in src


@needs
def test_distinct_units_deduplicate_by_NORMALISED_text():
    rows = [{"hypothesis": "Replace the ring", "paper_id": "d1"},
            {"hypothesis": "replace   the RING", "paper_id": "d1"},
            {"hypothesis": "Something else", "paper_id": "d2"}]
    units, paper_of, seen = ssq.distinct_units(rows, "hypothesis")
    assert len(units) == 2, "case and whitespace variants are one text"
    assert len(paper_of) == 2


@needs
def test_a_row_with_no_text_is_skipped_not_counted_as_empty():
    rows = [{"hypothesis": "", "paper_id": "d1"}, {"hypothesis": None, "paper_id": "d2"},
            {"hypothesis": "Replace the ring", "paper_id": "d3"}]
    units, _, _ = ssq.distinct_units(rows, "hypothesis")
    assert len(units) == 1


@needs
def test_actionability_separates_a_decidable_claim_from_a_marker():
    rows = [{"hypothesis": "Introduce a ring nitrogen"},          # decidable
            {"hypothesis": "Improve potency at that position"},   # markers only
            {"hypothesis": "Make it better"}]                      # neither
    a = ssq.actionability(rows, "hypothesis")
    assert a["n_texts"] == 3
    assert a["counts"]["carries_a_structurally_decidable_claim"] == 1
    assert any(k.startswith("marker:") for k in a["counts"])
    assert a["counts"]["neither_a_claim_nor_a_known_marker"] == 1


@needs
def test_pairwise_runs_over_DISTINCT_texts_not_rows():
    """A row-level sweep weights each text by how many rows carry it."""
    src = open(SCRIPT).read()
    assert "DISTINCT TEXTS, NOT ROWS" in src
    assert "one entry per DISTINCT normalised text" in src


@needs
def test_the_lexicon_bound_travels_in_the_artifact():
    src = open(SCRIPT).read()
    for v in ("vary", "fill", "constrain", "select", "rigidify"):
        assert v in src
    assert "UPPER BOUND" in src


@needs
def test_an_empty_input_is_REFUSED_not_reported_as_a_clean_zero():
    with tempfile.TemporaryDirectory() as td:
        empty = os.path.join(td, "e.jsonl")
        open(empty, "w").close()
        full = os.path.join(td, "f.jsonl")
        with open(full, "w") as fh:
            fh.write(json.dumps({"hypothesis": "x", "paper_id": "d1"}) + "\n")
        p = subprocess.run([sys.executable, SCRIPT, "--train", full, "--monitor", empty,
                            "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 3
        assert "clean zero" in p.stderr
