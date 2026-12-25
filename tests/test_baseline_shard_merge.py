"""The shard merge must REFUSE a short merge rather than emit a smaller panel.

A merge that silently drops a shard produces a well-formed file with fewer queries, which reads
as a completed run on a small panel rather than as an error. That is the same shape as the null
`parent_key` (0/46 read as a real score) and the zero-recovery join (a null median read as "no
signal"): a broken operation presenting as a legitimate result. The guard is tested by driving it
to refuse.
"""
import json
import os
import subprocess
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SCRIPT = os.path.join(REPO, "experiments", "covalentformer", "v9_3_1", "run_frozen_sharded.py")


def _merge_only(tmp_path, shard_rows, n_expected_queries, k):
    """Drive the merge by pre-seeding shard outputs so no model is ever loaded."""
    work = tmp_path / "work"
    for i, rows in enumerate(shard_rows):
        d = work / ("shard_%02d" % i)
        d.mkdir(parents=True)
        (d / "infer_M2.json").write_text(json.dumps(
            {"method_id": "M0-HSY", "budget_k": k, "rows": rows}))
    queries = [{"inputs": {}, "join_keys": {"query_id": "q%d" % i}}
               for i in range(n_expected_queries)]
    qf = tmp_path / "queries.json"
    qf.write_text(json.dumps(queries))
    sc = tmp_path / "scoring.json"
    sc.write_text(json.dumps({}))
    return subprocess.run(
        [sys.executable, SCRIPT, "--queries", str(qf), "--scoring-only", str(sc),
         "--model", "/unused", "--method", "M0-HSY", "--task", "M2", "--k", str(k),
         "--n-shards", str(len(shard_rows)), "--work", str(work),
         "--out", str(tmp_path / "merged.json")],
        capture_output=True, text=True, cwd=REPO, timeout=600)


def _rows(ids, k):
    return [{"query_id": q, "attempts": [{"raw_text": "x"}] * k} for q in ids]


@pytest.mark.skipif(not os.path.isfile(SCRIPT), reason="sharded runner absent")
def test_merge_refuses_when_a_shard_is_missing(tmp_path):
    r = _merge_only(tmp_path, [_rows(["q0", "q1"], 2)], n_expected_queries=4, k=2)
    assert r.returncode != 0
    assert "MERGE REFUSED" in (r.stdout + r.stderr)
    assert "reads as a completed run" in (r.stdout + r.stderr), (
        "the refusal must say WHY a short merge is dangerous, not just that counts differ")


@pytest.mark.skipif(not os.path.isfile(SCRIPT), reason="sharded runner absent")
def test_merge_refuses_on_a_short_attempt_budget(tmp_path):
    r = _merge_only(tmp_path, [_rows(["q0", "q1"], 2), _rows(["q2", "q3"], 1)],
                    n_expected_queries=4, k=2)
    assert r.returncode != 0
    assert "MERGE REFUSED" in (r.stdout + r.stderr)


@pytest.mark.skipif(not os.path.isfile(SCRIPT), reason="sharded runner absent")
def test_merge_refuses_on_duplicate_query_ids_across_shards(tmp_path):
    r = _merge_only(tmp_path, [_rows(["q0", "q1"], 2), _rows(["q1", "q2"], 2)],
                    n_expected_queries=4, k=2)
    assert r.returncode != 0
    out = r.stdout + r.stderr
    assert "MERGE REFUSED" in out and "duplicate" in out.lower()


@pytest.mark.skipif(not os.path.isfile(SCRIPT), reason="sharded runner absent")
def test_a_complete_merge_is_accepted_and_records_the_partition(tmp_path):
    r = _merge_only(tmp_path, [_rows(["q0", "q1"], 2), _rows(["q2", "q3"], 2)],
                    n_expected_queries=4, k=2)
    assert r.returncode == 0, r.stdout + r.stderr
    merged = json.loads((tmp_path / "merged.json").read_text())
    assert len(merged["rows"]) == 4
    assert merged["sharded"]["n_shards"] == 2, (
        "the partition must be recorded in the merged manifest so sharding is auditable rather "
        "than invisible")
    assert "what was generated" in merged["sharded"]["note"]

