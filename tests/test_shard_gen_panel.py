"""Tests for the generation panel splitter.

EVERY ARTIFACT HERE IS SYNTHETIC. These exercise the split/check/concat plumbing with
hand-written infer-shaped documents and a fake generator's output shape. No number produced here
is a model result and none may be reported as one; the point is solely that a short, truncated or
mismatched shard set is REFUSED rather than concatenated into something that parses.

The accept path is tested explicitly, because a refusal path that works while the accept path is
unreachable is the same defect one direction over -- the coordinator shipped advance_arm.sh with
exactly that shape tonight and found it only because the host happened to be busy every time.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments",
                                "covalentformer", "v9_3_1"))
import shard_gen_panel as S  # noqa: E402

REAL_JSONL = "data/covf_v93_panels/dev_query_inputs_v1.jsonl"
REAL_NESTED = "data/e1dev_panel/supplied/E1Dev_inputs.json"


def _panel(tmp_path, n=6):
    p = tmp_path / "panel.jsonl"
    p.write_text("".join(json.dumps({"query_id": f"q{i}", "parent_smiles": "CCO",
                                     "objective": "improve potency"}) + "\n"
                         for i in range(n)))
    return str(p)


def _out(path, ids, k=3, **over):
    doc = {"mode": "M1", "method_id": "M1", "resolved_max_new_tokens": 192,
           "adapter_checkpoint_ids": {"M1": "step27"},
           "rows": [{"query_id": i, "attempts": [{"attempt_index": j} for j in range(k)]}
                    for i in ids]}
    doc.update(over)
    open(path, "w").write(json.dumps(doc))
    return path


# ---- split -----------------------------------------------------------------------------

def test_split_covers_every_query_exactly_once(tmp_path):
    paths = S.split(_panel(tmp_path, 7), str(tmp_path / "sh"), 3)
    assert len(paths) == 3
    seen = []
    for p in paths:
        recs, _ = S.load_panel(p)
        seen += S.panel_ids(recs)
    assert sorted(seen) == sorted(f"q{i}" for i in range(7)), seen


def test_more_shards_than_queries_is_refused(tmp_path):
    """An empty shard's output is indistinguishable from one whose queries all failed."""
    with pytest.raises(S.PanelError, match="exceeds the panel"):
        S.split(_panel(tmp_path, 3), str(tmp_path / "sh"), 5)


def test_a_duplicated_query_id_is_refused_before_sharding(tmp_path):
    p = tmp_path / "dup.jsonl"
    p.write_text(json.dumps({"query_id": "q1"}) + "\n" + json.dumps({"query_id": "q1"}) + "\n")
    with pytest.raises(S.PanelError, match="repeats"):
        S.split(str(p), str(tmp_path / "sh"), 1)


@pytest.mark.skipif(not os.path.exists(REAL_JSONL), reason="panel absent (data/ loss)")
def test_the_real_flat_panel_shards_and_round_trips(tmp_path):
    recs, nested = S.load_panel(REAL_JSONL)
    assert not nested
    paths = S.split(REAL_JSONL, str(tmp_path / "sh"), 4)
    total = sum(len(S.load_panel(p)[0]) for p in paths)
    assert total == len(recs)


@pytest.mark.skipif(not os.path.exists(REAL_NESTED), reason="panel absent (data/ loss)")
def test_the_real_nested_panel_keeps_its_shape(tmp_path):
    """The E1Dev panel is a JSON array of {inputs, join_keys}; a shard must stay readable."""
    recs, nested = S.load_panel(REAL_NESTED)
    assert nested
    paths = S.split(REAL_NESTED, str(tmp_path / "sh"), 3)
    assert all(p.endswith(".json") for p in paths)
    total = sum(len(S.load_panel(p)[0]) for p in paths)
    assert total == len(recs)


# ---- check: the resume gate --------------------------------------------------------------

def test_an_absent_output_is_pending_not_complete(tmp_path):
    ok, why = S.check(_panel(tmp_path, 3), str(tmp_path / "nope.json"), k=3)
    assert ok is False and why.startswith("absent:"), why


def test_a_truncated_output_is_not_complete(tmp_path):
    """THE CASE THIS MODULE EXISTS FOR. infer writes once at the end, so a killed process leaves
    truncated JSON -- and a resume keying on the file EXISTING skips it and drops its queries."""
    p = tmp_path / "cut.json"
    full = json.dumps({"rows": [{"query_id": "q0", "attempts": [{}, {}, {}]}]})
    p.write_text(full[: len(full) // 2])
    ok, why = S.check(_panel(tmp_path, 1), str(p), k=3)
    assert ok is False and "killed mid-write" in why, why


def test_a_short_output_is_not_complete(tmp_path):
    panel = _panel(tmp_path, 4)
    out = _out(str(tmp_path / "short.json"), ["q0", "q1"], k=3)
    ok, why = S.check(panel, out, k=3)
    assert ok is False and "2 of 4 queries absent" in why, why


def test_rows_with_the_wrong_attempt_count_are_not_complete(tmp_path):
    panel = _panel(tmp_path, 2)
    out = _out(str(tmp_path / "few.json"), ["q0", "q1"], k=2)
    ok, why = S.check(panel, out, k=3)
    assert ok is False and "exactly k=3" in why, why


def test_a_complete_output_IS_accepted(tmp_path):
    """THE ACCEPT PATH, reachable and asserted. A gate that can only refuse is not a gate."""
    panel = _panel(tmp_path, 4)
    out = _out(str(tmp_path / "ok.json"), [f"q{i}" for i in range(4)], k=3)
    ok, why = S.check(panel, out, k=3)
    assert ok is True, why
    assert "complete: 4 queries" in why, why


# ---- concat ------------------------------------------------------------------------------

def test_concat_merges_and_states_the_counts(tmp_path, capsys):
    panel = _panel(tmp_path, 4)
    a = _out(str(tmp_path / "a.json"), ["q0", "q2"])
    b = _out(str(tmp_path / "b.json"), ["q1", "q3"])
    doc = S.concat(panel, [a, b], str(tmp_path / "all.json"), k=3)
    assert doc["n_queries"] == 4 and len(doc["rows"]) == 4
    printed = capsys.readouterr().out
    assert "panel=4 queries   merged=4 rows" in printed, printed
    assert doc["sharded_from"]["k"] == 3


def test_concat_refuses_a_short_union(tmp_path):
    """46 in, 43 out, and nothing says so -- refused, with the missing ids named."""
    panel = _panel(tmp_path, 4)
    a = _out(str(tmp_path / "a.json"), ["q0", "q2"])
    b = _out(str(tmp_path / "b.json"), ["q1"])
    with pytest.raises(S.PanelError, match="does not equal the panel"):
        S.concat(panel, [a, b], str(tmp_path / "all.json"), k=3)


def test_concat_refuses_an_absent_shard(tmp_path):
    panel = _panel(tmp_path, 2)
    a = _out(str(tmp_path / "a.json"), ["q0"])
    with pytest.raises(S.PanelError, match="is absent"):
        S.concat(panel, [a, str(tmp_path / "gone.json")], str(tmp_path / "all.json"), k=3)


def test_concat_refuses_shards_that_ran_under_different_settings(tmp_path):
    """Two shards at different budgets are two runs, and must not share one method id."""
    panel = _panel(tmp_path, 2)
    a = _out(str(tmp_path / "a.json"), ["q0"])
    b = _out(str(tmp_path / "b.json"), ["q1"], resolved_max_new_tokens=384)
    with pytest.raises(S.PanelError, match="resolved_max_new_tokens"):
        S.concat(panel, [a, b], str(tmp_path / "all.json"), k=3)


def test_concat_refuses_a_duplicated_row(tmp_path):
    panel = _panel(tmp_path, 2)
    a = _out(str(tmp_path / "a.json"), ["q0", "q1"])
    b = _out(str(tmp_path / "b.json"), ["q1"])
    with pytest.raises(S.PanelError, match="does not equal the panel|duplicated"):
        S.concat(panel, [a, b], str(tmp_path / "all.json"), k=3)


# ---- the CLI contract the queue runner keys on --------------------------------------------

def test_check_exits_0_only_when_complete(tmp_path):
    panel = _panel(tmp_path, 2)
    good = _out(str(tmp_path / "g.json"), ["q0", "q1"], k=3)
    assert S.main(["check", "--shard-in", panel, "--shard-out", good, "--k", "3"]) == 0
    assert S.main(["check", "--shard-in", panel,
                   "--shard-out", str(tmp_path / "absent.json"), "--k", "3"]) == 1


def test_a_refusal_exits_4_and_never_0(tmp_path):
    """A verifier that returns 0 when it could not decide reproduces the bug one level up."""
    panel = _panel(tmp_path, 2)
    a = _out(str(tmp_path / "a.json"), ["q0"])
    rc = S.main(["concat", "--panel", panel, "--shard-out", a,
                 "--out", str(tmp_path / "x.json"), "--k", "3"])
    assert rc == 4, rc
    assert not os.path.exists(tmp_path / "x.json"), "refused but wrote the artifact anyway"


def test_an_absent_INPUT_panel_is_a_refusal_not_a_pending_shard(tmp_path):
    """Exit 4, not 1. The coordinator measured both at 1 and the distinction matters unattended.

    An absent shard OUTPUT means not-yet-run and the loop should generate. An absent shard INPUT
    means the invocation is wrong and generating is pointless. Both were exit 1 -- the first by
    design, the second because FileNotFoundError escaped main() as a traceback -- so a 03:00 loop
    could not tell "go generate" from "something is broken".
    """
    good = _out(str(tmp_path / "o.json"), ["q0"], k=3)
    rc = S.main(["check", "--shard-in", str(tmp_path / "nope.jsonl"),
                 "--shard-out", good, "--k", "3"])
    assert rc == 4, f"an absent input panel must refuse with 4, got {rc}"

    # And the pending case is still 1, so the two remain distinguishable.
    panel = _panel(tmp_path, 1)
    assert S.main(["check", "--shard-in", panel,
                   "--shard-out", str(tmp_path / "absent.json"), "--k", "3"]) == 1


def test_an_unreadable_path_is_4_and_never_a_verdict(tmp_path):
    """A directory where a file is expected: cannot read is not 'not yet run'."""
    d = tmp_path / "adir"; d.mkdir()
    rc = S.main(["check", "--shard-in", str(d), "--shard-out", str(tmp_path / "x.json"),
                 "--k", "3"])
    assert rc == 4, f"unreadable input must be 4, got {rc}"
