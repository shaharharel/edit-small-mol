"""Baseline-execution defect, found by base-v2 on 2026-12-24, fixed 2026-12-25.

THE DEFECT. ``assert_single_checkpoint`` enforced one checkpoint per prediction FILE, and
``cli.run``/``score_everything`` called it. A genuine multi-method run carries one checkpoint PER
METHOD by definition -- mol2mol's prior, ChemDFM's weights and a rule baseline's vocabulary are
three different artifacts, and could not be one string if the comparison is to mean anything -- so
every multi-method file was refused:

    writers.write_streams     ACCEPTED two methods with two checkpoints   <- the writer was right
    assert_single_checkpoint  REJECTED: MixedCheckpointError
    cli.run                   REJECTED: MixedCheckpointError

``baselines/writers.py::write_streams`` already keyed the rule per method, so the writer and the
reader disagreed about the same invariant and the reader was the stricter one. Every scored run to
date was single-method as a HARD BLOCK, which reads from the outside like a scheduling choice.

THE RULE IS UNCHANGED, only its scope. Never average two checkpoints into one METHOD's number;
several methods on different checkpoints is a normal comparison. ``assert_single_checkpoint`` is
kept as-is for callers that genuinely want a single-checkpoint file.
"""
from __future__ import annotations

import pytest

from src.covalentformer_eval.io.predictions import (
    MixedCheckpointError, Prediction, assert_one_checkpoint_per_method, assert_single_checkpoint,
)


def pred(query="q1", method="m_a", checkpoint="ckpt/AAA", attempt=0):
    return Prediction(query_id=query, method_id=method, checkpoint=checkpoint, condition_id=None,
                      seed=0, attempt_index=attempt, status="ok", product_smiles_raw="CCO",
                      supplied_text_id=None, generated_objective=None, generated_hypothesis=None,
                      generated_strategy=None, tokens=None, runtime=None)


#: base-v2's reproduction: two methods, one checkpoint each, over one shared query.
TWO_METHODS = [pred(method="m_a", checkpoint="ckpt/AAA", attempt=0),
               pred(method="m_a", checkpoint="ckpt/AAA", attempt=1),
               pred(method="m_b", checkpoint="ckpt/BBB", attempt=0),
               pred(method="m_b", checkpoint="ckpt/BBB", attempt=1)]


class TestTheRuleIsPerMethod:
    def test_a_multi_method_stream_is_accepted_and_maps_each_method(self):
        assert assert_one_checkpoint_per_method(TWO_METHODS) == {"m_a": "ckpt/AAA",
                                                                 "m_b": "ckpt/BBB"}

    def test_one_method_spanning_two_checkpoints_is_still_refused(self):
        """The scientific error itself, which the scope change must NOT weaken."""
        bad = [pred(method="m_a", checkpoint="ckpt/AAA", attempt=0),
               pred(method="m_a", checkpoint="ckpt/BBB", attempt=1)]
        with pytest.raises(MixedCheckpointError, match="span more than one checkpoint"):
            assert_one_checkpoint_per_method(bad)

    def test_a_mixed_method_is_refused_even_when_another_method_is_clean(self):
        """And the error names the culprit, not the whole file: a reader of the message has to
        know WHICH method was assembled wrongly to fix it."""
        with pytest.raises(MixedCheckpointError) as e:
            assert_one_checkpoint_per_method(
                TWO_METHODS + [pred(method="m_a", checkpoint="ckpt/CCC", attempt=2)])
        assert "m_a spans" in str(e.value) and "m_b spans" not in str(e.value)

    def test_the_single_method_and_empty_cases_are_unchanged(self):
        assert assert_one_checkpoint_per_method(TWO_METHODS[:2]) == {"m_a": "ckpt/AAA"}
        assert assert_one_checkpoint_per_method([]) == {}

    def test_the_per_file_function_is_left_alone_for_callers_that_want_it(self):
        with pytest.raises(MixedCheckpointError):
            assert_single_checkpoint(TWO_METHODS)
        assert assert_single_checkpoint(TWO_METHODS[:2]) == "ckpt/AAA"


class TestRowsCarryTheirOwnCheckpoint:
    """A per-file checkpoint stamped on every row would attribute m_b's attempts to m_a's
    checkpoint the moment the file held both. The map, not one value, is what rows read."""

    def test_scoring_stamps_each_row_with_its_own_methods_checkpoint(self, tmp_path):
        import json

        from src.covalentformer_eval.cli import run

        src = "dry_run"
        preds = [json.loads(l) for l in open(f"{src}/mock_predictions.jsonl") if l.strip()]
        for p in preds:
            p["checkpoint"] = f"ckpt/{p['method_id']}"       # one checkpoint per method
        pf = tmp_path / "preds.jsonl"
        pf.write_text("".join(json.dumps(p) + "\n" for p in preds))

        run(str(pf), f"{src}/manifest.json", str(tmp_path / "out"))
        rep = json.loads((tmp_path / "out" / "report.json").read_text())
        t0 = [t for t in rep["tables"] if t["table_id"] == "T0"][0]
        pairs = sorted({(r["method"], r["checkpoint"]) for r in t0["rows"]})
        assert len(pairs) >= 2, "the fixture must exercise more than one method"
        for method, ck in pairs:
            assert ck == f"ckpt/{method}", f"{method} row carries {ck}"

    def test_accounting_reports_the_map_and_leaves_the_scalar_unambiguous(self, tmp_path):
        """`checkpoint` stays a string for a single-checkpoint run so existing readers are
        unaffected, and is None when methods differ -- None meaning SEVERAL, never UNKNOWN, which
        is why `checkpoints` is always written beside it."""
        import json

        from src.covalentformer_eval.cli import run

        src = "dry_run"
        run(f"{src}/mock_predictions.jsonl", f"{src}/manifest.json", str(tmp_path / "one"))
        one = json.loads((tmp_path / "one" / "accounting.json").read_text())
        assert one["checkpoint"] == "mock_ck"
        assert set(one["checkpoints"].values()) == {"mock_ck"}

        preds = [json.loads(l) for l in open(f"{src}/mock_predictions.jsonl") if l.strip()]
        for p in preds:
            p["checkpoint"] = f"ckpt/{p['method_id']}"
        pf = tmp_path / "preds.jsonl"
        pf.write_text("".join(json.dumps(p) + "\n" for p in preds))
        run(str(pf), f"{src}/manifest.json", str(tmp_path / "many"))
        many = json.loads((tmp_path / "many" / "accounting.json").read_text())
        assert many["checkpoint"] is None
        assert len(set(many["checkpoints"].values())) > 1
