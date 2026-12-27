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


def _trunc_block(n_queries, prod_trunc, prod_bad, attempts=400):
    """A shard's own truncation block, in the shape cli.py publishes it."""
    return {"plans_truncated": 0, "plans_truncated_and_unparseable": 0, "plans_total": 0,
            "slots_spent_by_truncated_plans": 0,
            "products_truncated": prod_trunc, "products_truncated_and_unparseable": prod_bad,
            "attempts_that_called_the_backend": attempts, "attempts_scheduled": attempts,
            "n_queries": n_queries, "parse_policy": "strict_tags",
            "abort": bool(prod_bad) if n_queries <= 16 else False,
            "regime": "gate_panel: ANY truncation aborts (<=16 queries; ...)"}


def test_the_abort_regime_is_chosen_by_the_PANEL_not_the_shard(tmp_path):
    """THE BLOCKER the coordinator found on B, reproduced and fixed.

    Each shard of the 46-query panel carries 8 queries, so `n_queries <= GATE_PANEL_MAX_QUERIES`
    classifies every one of them gate_panel with ZERO truncation tolerance, and each aborts with
    RAISE_MAX_NEW_TOKENS_AND_RERUN. The run actually performed is corpus-scale, where the 1%
    known-tail threshold applies and the measured 2/800 = 0.25% sits comfortably under it.

    Query count was never the property that makes something a gate panel. It was a proxy, and
    sharding broke the proxy -- the same size-proxy defect this codebase has hit repeatedly.
    """
    panel = _panel(tmp_path, 46)
    ids = [f"q{i}" for i in range(46)]
    outs = []
    for s in range(6):
        part = ids[s::6]
        bad = 1 if s < 2 else 0                      # 2 truncated products over 6 shards
        outs.append(_out(str(tmp_path / f"s{s}.json"), part, k=3,
                         **{"truncated_by_our_token_budget":
                            _trunc_block(len(part), bad, bad, attempts=400)}))
        # every shard declares itself unreadable, which is the state the coordinator saw
        assert json.load(open(outs[-1]))["truncated_by_our_token_budget"]["abort"] is bool(bad)

    doc = S.concat(panel, outs, str(tmp_path / "all.json"), k=3)
    block = doc["truncated_by_our_token_budget"]

    assert block["scope"] == "panel"
    assert block["n_queries"] == 46, block["n_queries"]
    assert block["abort"] is False, block.get("verdict")
    assert "corpus" in str(block["regime"]).lower(), block["regime"]
    # The rate is the panel's, over the summed denominator, not a shard's.
    assert block["products_truncated_and_unparseable"] == 2
    # The coordinator's measured denominator: 400 backend calls per shard, 2 truncated in 2,400.
    # My first version of this test used the row count (k=3, so 138) and 2/138 = 1.45% genuinely
    # exceeds the 1% rule -- the code was right and the fixture was wrong, which is the third
    # time today a probe of mine was the defect.
    assert block["attempts_that_called_the_backend"] == 2400
    assert block["product_truncation_rate"] < 0.01


def test_the_per_shard_verdicts_are_preserved_not_overwritten(tmp_path):
    """A reader must see that each shard tripped a zero-tolerance rule, and why it did not apply.

    Overwriting them silently would be the same move as changing a budget after seeing a
    truncation figure: it makes the artifact agree with the conclusion.
    """
    panel = _panel(tmp_path, 20)
    ids = [f"q{i}" for i in range(20)]
    outs = [_out(str(tmp_path / f"p{s}.json"), ids[s::2], k=3,
                 **{"truncated_by_our_token_budget": _trunc_block(10, 1, 1, attempts=400)})
            for s in range(2)]
    doc = S.concat(panel, outs, str(tmp_path / "m.json"), k=3)
    per = doc["truncated_by_our_token_budget_per_shard"]
    assert len(per) == 2
    assert all(p["abort"] is True for p in per), per
    assert all(p["n_queries"] == 10 for p in per), per
    assert doc["truncated_by_our_token_budget"]["abort"] is False


def test_a_shard_with_no_truncation_block_is_not_examinable(tmp_path):
    """Never fabricated: a panel figure over an unstated subset is worse than no figure."""
    panel = _panel(tmp_path, 4)
    a = _out(str(tmp_path / "a.json"), ["q0", "q2"], k=3,
             **{"truncated_by_our_token_budget": _trunc_block(2, 0, 0, attempts=6)})
    b = _out(str(tmp_path / "b.json"), ["q1", "q3"], k=3)          # no block at all
    doc = S.concat(panel, [a, b], str(tmp_path / "m.json"), k=3)
    block = doc["truncated_by_our_token_budget"]
    assert block["abort"] is None
    assert "not_examinable" in block["verdict"] and "unstated subset" in block["verdict"], block


def test_shards_under_two_parse_policies_are_not_pooled(tmp_path):
    panel = _panel(tmp_path, 4)
    ba = _trunc_block(2, 0, 0, attempts=6)
    bb = dict(_trunc_block(2, 0, 0, attempts=6), parse_policy="tags_anywhere")
    a = _out(str(tmp_path / "a.json"), ["q0", "q2"], k=3, **{"truncated_by_our_token_budget": ba})
    b = _out(str(tmp_path / "b.json"), ["q1", "q3"], k=3, **{"truncated_by_our_token_budget": bb})
    doc = S.concat(panel, [a, b], str(tmp_path / "m.json"), k=3)
    assert doc["truncated_by_our_token_budget"]["abort"] is None
    assert "parse_policy" in doc["truncated_by_our_token_budget"]["verdict"]


# ---- partial progress: NOT STARTED and PARTIALLY DONE are different states ---------------

def _partial(dirpath, ids, truncate_last=False):
    """Write a queries_partial.jsonl as the per-query flush does."""
    p = os.path.join(str(dirpath), "queries_partial.jsonl")
    lines = [json.dumps({"query_id": i, "prompt": "p", "attempts": []}) for i in ids]
    text = "\n".join(lines) + ("\n" if not truncate_last else "")
    if truncate_last:
        text = text[:-12]          # a process killed mid-write leaves a half line
    open(p, "w").write(text)
    return p


def test_a_flushed_shard_reports_what_to_resume_instead_of_not_yet_run(tmp_path):
    """A killed shard that flushed 4 of 6 queries must say so, so a resume redoes 2 not 6."""
    panel = _panel(tmp_path, 6)
    rd = tmp_path / "shard00"
    rd.mkdir()
    _partial(rd, [f"q{i}" for i in range(4)])
    ok, why = S.check(panel, str(rd / "infer_M1.json"), 3)
    assert ok is False
    assert "4 of 6" in why and "resume the remaining 2" in why, why


def test_every_query_flushed_is_STILL_NOT_COMPLETE_without_the_artifact(tmp_path):
    """THE HAZARD. queries_partial.jsonl is present and short for the whole shard, so nothing
    may key completeness on it. Even 6 of 6 flushed is NOT complete while the terminal
    artifact is absent: the artifact is the only completion marker, written last. Keying on
    the partial file would read a killed shard as a finished one -- the ignored --out defect
    with the file present rather than absent.
    """
    panel = _panel(tmp_path, 6)
    rd = tmp_path / "shard00"
    rd.mkdir()
    _partial(rd, [f"q{i}" for i in range(6)])          # ALL of them
    ok, why = S.check(panel, str(rd / "infer_M1.json"), 3)
    assert ok is False, "a full partial file must never read as complete"
    assert "artifact not written" in why, why


def test_a_truncated_final_flush_line_keeps_the_rows_before_it(tmp_path):
    """The last line is EXPECTED to be half-written -- that is what being killed looks like.
    The queries before it really did finish, so the scan stops rather than raising."""
    panel = _panel(tmp_path, 6)
    rd = tmp_path / "shard00"
    rd.mkdir()
    _partial(rd, [f"q{i}" for i in range(4)], truncate_last=True)
    ok, why = S.check(panel, str(rd / "infer_M1.json"), 3)
    assert ok is False
    assert "3 of 6" in why, why      # 3 intact, the 4th was cut mid-write


def test_no_partial_file_still_reports_plain_not_yet_run(tmp_path):
    """The common case must not change wording just because the feature exists."""
    panel = _panel(tmp_path, 6)
    rd = tmp_path / "shard00"
    rd.mkdir()
    ok, why = S.check(panel, str(rd / "infer_M1.json"), 3)
    assert ok is False and "not yet run" in why, why


def test_a_complete_artifact_is_still_complete_when_a_partial_file_sits_beside_it(tmp_path):
    """NON-VACUITY: the accept path must survive the new branch. A finished shard leaves both
    files behind, and the partial one must not demote it."""
    panel = _panel(tmp_path, 6)
    rd = tmp_path / "shard00"
    rd.mkdir()
    _partial(rd, [f"q{i}" for i in range(6)])
    _out(str(rd / "infer_M1.json"), [f"q{i}" for i in range(6)], k=3)
    ok, why = S.check(panel, str(rd / "infer_M1.json"), 3)
    assert ok is True, why


# ---------------------------------------------------------------------------
# check_stream: completeness for a SCORED-PATH shard, which carries no marker.
#
# These use CONSTRUCTED fixtures. They test the PARSE AND COMPLETENESS PLUMBING
# only and are not evidence that any model ran or that any real shard is
# complete; the check must be exercised against a real shard artifact before it
# is trusted for a dispatch decision.
# ---------------------------------------------------------------------------

def _stream_panel(tmp_path, n=3):
    panel = [{'inputs': {'parent_smiles': 'CCO', 'objective': 'x'},
              'join_keys': {'query_id': 'q%d' % i}} for i in range(n)]
    p = tmp_path / 'shard.json'
    p.write_text(json.dumps(panel))
    return str(p)


def _write_stream(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return str(p)


def _rows(nq=3, k=2, product='CCN', key='product_smiles_raw'):
    return [{'query_id': 'q%d' % i, 'attempt_index': a, key: product}
            for i in range(nq) for a in range(k)]


def test_a_finished_scored_shard_is_COMPLETE_though_it_has_no_marker(tmp_path):
    """NON-VACUITY. A checker that refused everything would pass every other test here."""
    pin = _stream_panel(tmp_path)
    ok, why = S.check_stream(
        pin, _write_stream(tmp_path, 'a.jsonl', _rows()), 2)
    assert ok, why
    assert '6 of 6 rows carry a product' in why


def test_the_empty_product_stream_is_REFUSED_not_counted_as_complete(tmp_path):
    """A shard dir can hold two streams where one has an empty product on every row.

    Row counts pass identically on both, so counting rows alone accepts the wrong
    file. This is the accept-count-is-not-a-presence-count rule in a checker.
    """
    pin = _stream_panel(tmp_path)
    rows = _rows(key='smiles', product='')
    ok, why = S.check_stream(
        pin, _write_stream(tmp_path, 'b.jsonl', rows), 2)
    assert not ok
    assert 'NOT ONE carries a product' in why
    assert '0 of 6 rows carry a product' in why


def test_a_missing_query_is_incomplete_and_says_which(tmp_path):
    pin = _stream_panel(tmp_path)
    ok, why = S.check_stream(
        pin, _write_stream(tmp_path, 'c.jsonl', _rows()[:4]), 2)
    assert not ok and '1 of 3 queries absent' in why


def test_a_query_short_of_k_attempts_is_incomplete(tmp_path):
    pin = _stream_panel(tmp_path)
    rows = [r for r in _rows() if r['attempt_index'] == 0]
    ok, why = S.check_stream(
        pin, _write_stream(tmp_path, 'd.jsonl', rows), 2)
    assert not ok and 'do not carry 2 attempts' in why


def test_an_absent_stream_reports_not_yet_run_rather_than_failing(tmp_path):
    pin = _stream_panel(tmp_path)
    ok, why = S.check_stream(pin, str(tmp_path / 'nope.jsonl'), 2)
    assert not ok and 'not yet run' in why


def test_a_stream_killed_mid_write_is_incomplete_not_a_crash(tmp_path):
    pin = _stream_panel(tmp_path)
    p = _write_stream(tmp_path, 'e.jsonl', _rows())
    with open(p, 'a') as fh:
        fh.write('{"query_id": "q2", "att')
    ok, why = S.check_stream(pin, p, 2)
    assert not ok and 'truncated' in why
