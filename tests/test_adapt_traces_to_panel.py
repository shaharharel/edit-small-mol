"""Guards for the traces->panel adapter.

The disjointness assertion is the point: if two shards shared a query, their attempts would
silently concatenate and that query would carry twice the budget while reading as one row.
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
                      "adapt_traces_to_panel.py")
_spec = importlib.util.spec_from_file_location("ad", SCRIPT)
ad = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ad)


def _shard(path, qids, k=3):
    with open(path, "w") as fh:
        for q in qids:
            for i in range(k):
                fh.write(json.dumps({"query_id": q, "attempt_index": i,
                                     "raw_text": f"<hypothesis>h {q} {i}</hypothesis>",
                                     "product_canonical": "CCO"}) + "\n")


def test_shards_are_grouped_by_query_id():
    with tempfile.TemporaryDirectory() as td:
        a = os.path.join(td, "a_traces.jsonl")
        b = os.path.join(td, "b_traces.jsonl")
        _shard(a, ["q1", "q2"]); _shard(b, ["q3"])
        rows, rep = ad.adapt([a, b])
        assert rep["n_queries"] == 3 and rep["n_attempts"] == 9
        assert rep["attempts_per_query"] == {3: 3} and rep["attempts_per_query_uniform"] is True
        assert all(len(r["attempts"]) == 3 for r in rows)


def test_OVERLAPPING_shards_are_REFUSED_and_the_ids_are_named():
    """Concatenating them would double a query's budget while it read as one row."""
    with tempfile.TemporaryDirectory() as td:
        a = os.path.join(td, "a_traces.jsonl")
        b = os.path.join(td, "b_traces.jsonl")
        _shard(a, ["q1", "q2"]); _shard(b, ["q2", "q3"])
        with pytest.raises(ad.AdaptError, match="SHARE"):
            ad.adapt([a, b])


def test_a_row_without_a_query_id_is_REFUSED_with_its_keys():
    with tempfile.TemporaryDirectory() as td:
        a = os.path.join(td, "a_traces.jsonl")
        with open(a, "w") as fh:
            fh.write(json.dumps({"attempt_index": 0, "raw_text": "x"}) + "\n")
        with pytest.raises(ad.AdaptError, match="keys present"):
            ad.adapt([a])


def test_an_EMPTY_GLOB_is_REFUSED_not_treated_as_zero_rows():
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.run([sys.executable, SCRIPT, "--glob", os.path.join(td, "nope*.jsonl"),
                            "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 3 and "clean zero" in p.stderr


def test_a_WRONG_attempts_per_query_expectation_is_REFUSED():
    """The 31-query tail shards are why an expectation must come from the data, not a constant."""
    with tempfile.TemporaryDirectory() as td:
        a = os.path.join(td, "a_traces.jsonl")
        _shard(a, ["q1"], k=3)
        p = subprocess.run([sys.executable, SCRIPT, "--glob", a,
                            "--expect-attempts-per-query", "50",
                            "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 6 and "expected 50" in p.stderr


def test_a_CORRECT_expectation_passes():
    """NON-VACUITY for the refusal above."""
    with tempfile.TemporaryDirectory() as td:
        a = os.path.join(td, "a_traces.jsonl")
        _shard(a, ["q1"], k=3)
        out = os.path.join(td, "o.json")
        p = subprocess.run([sys.executable, SCRIPT, "--glob", a,
                            "--expect-attempts-per-query", "3", "--out", out],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode == 0, p.stderr
        d = json.load(open(out))
        assert d["adapter_report"]["n_queries"] == 1
        assert "no positional join" in d["adapter_report"]["join"]


def test_the_report_names_the_stream_it_read():
    with tempfile.TemporaryDirectory() as td:
        a = os.path.join(td, "a_traces.jsonl")
        _shard(a, ["q1"])
        _, rep = ad.adapt([a])
        assert "traces.jsonl" in rep["source_stream"]
        assert "NOT predictions.jsonl" in rep["source_stream"]
