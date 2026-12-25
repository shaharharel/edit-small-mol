"""The shared prediction writer, and the end-to-end smoke test through the evaluation CLI.

The end-to-end test is the one that matters: adapter output -> normalized JSONL -> manifest ->
``cli.run`` -> a report with computed numbers in it. Each piece is tested on its own above, but
the joins between them are where a benchmark actually breaks, and nothing in this file is mocked
except the model.

Everything here runs on a stand-in checkpoint and is therefore stamped ``fixture``. That stamp is
asserted, not assumed: a report built from a random model renders the same tables as a real one,
and the stamp is the only difference a reader would see.
"""
import json
import os
import tempfile

import pytest

from src.covalentformer_eval.baselines import writers as W
from src.covalentformer_eval.baselines.lm import adapters as ad
from src.covalentformer_eval.baselines.lm.backends import ScriptedBackend
from src.covalentformer_eval.generation.interface import Mode, build_query
from src.covalentformer_eval.io.predictions import (PredictionContractError, load_predictions,
                                                   reconcile)
from src.covalentformer_eval.molkey import mol_key

PARENT = "c1ccc(CC(=O)N)cc1"
REF = "c1cc(F)c(CC(=O)N)cc1"
OTHER = "c1ccc(CC(=O)NC)cc1"
CK = ad.STAND_IN.checkpoint.checkpoint_id


def _adapter(outputs):
    return ad.LanguageModelAdapter(ad.STAND_IN, ScriptedBackend(outputs, checkpoint_id=CK))


def _query(qid="q1"):
    return build_query(qid, PARENT, Mode.B, goal_text="improve potency", goal_class="potency")


def _stream(budget=3, **kw):
    return W.PredictionStream(ad.STAND_IN.method_id, CK, "control", 1, budget, is_stand_in=True,
                              **kw)


# =============================================================================================
# The contract
# =============================================================================================

def test_rows_validate_against_the_prediction_contract():
    a = _adapter([f"PRODUCT: {REF}", "bad(", ""])
    s = _stream()
    s.extend(a.run_query(_query(), k=3, seed=1))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "p.jsonl")
        s.write(p)
        preds = load_predictions(p)             # re-parses every row through the contract
    assert len(preds) == 3
    assert {p.checkpoint for p in preds} == {CK}
    assert sorted(p.attempt_index for p in preds) == [0, 1, 2]


def test_raw_text_never_reaches_a_prediction_row():
    a = _adapter([f"STRATEGY: fluorinate it.\nPRODUCT: {REF}"])
    s = _stream(budget=1)
    s.extend(a.run_query(_query(), k=1, seed=1))
    with tempfile.TemporaryDirectory() as d:
        p, r = os.path.join(d, "p.jsonl"), os.path.join(d, "raw.jsonl")
        s.write(p, r)
        row = json.loads(open(p).read().strip())
        raw = json.loads(open(r).read().strip())
    assert "raw_text" not in row and "prompt" not in row and "parse_tier" not in row
    assert raw["prompt"] and raw["raw_text"] and raw["parse_tier"] == "tier1_marker"
    assert raw["attempt_uid"].startswith(ad.STAND_IN.method_id)
    # the model's own rationale is contract-optional and allowed; a source quote is not
    assert row["generated_strategy"] == "fluorinate it."


def test_a_structure_is_stripped_from_a_non_ok_row():
    s = _stream(budget=1)
    s.add({"query_id": "q1", "status": "invalid", "attempt_index": 0,
           "product_smiles_raw": REF})
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "p.jsonl")
        s.write(p)
        row = json.loads(open(p).read().strip())
    assert "product_smiles_raw" not in row


def test_forbidden_evidence_field_is_rejected():
    s = _stream(budget=1)
    with pytest.raises((PredictionContractError, W.StreamError)):
        s.add({"query_id": "q1", "status": "ok", "attempt_index": 0,
               "product_smiles_raw": REF, "change_quote": "we replaced H with F"})


# =============================================================================================
# One checkpoint per stream
# =============================================================================================

def test_mixed_checkpoints_in_one_stream_are_rejected():
    s = _stream(budget=2)
    s.add({"query_id": "q1", "status": "ok", "attempt_index": 0, "checkpoint": CK,
           "product_smiles_raw": REF})
    with pytest.raises(W.MixedCheckpointError, match="One checkpoint per stream"):
        s.add({"query_id": "q1", "status": "ok", "attempt_index": 1,
               "checkpoint": "OpenDFM/ChemDFM-v2.0-14B@b3b1d2143bb3",
               "product_smiles_raw": OTHER})


def test_one_method_under_two_checkpoints_in_one_file_is_rejected():
    a = W.PredictionStream("m", "ck_a@1", "control", 1, 1)
    b = W.PredictionStream("m", "ck_b@2", "control", 2, 1)
    for s in (a, b):
        s.add({"query_id": "q1", "status": "ok", "attempt_index": 0,
               "product_smiles_raw": REF})
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(W.MixedCheckpointError, match="not one method"):
            W.write_streams([a, b], os.path.join(d, "p.jsonl"))


def test_two_streams_sharing_method_condition_and_seed_are_rejected():
    a = W.PredictionStream("m", "ck@1", "control", 1, 1)
    b = W.PredictionStream("m", "ck@1", "control", 1, 1)
    for s in (a, b):
        s.add({"query_id": "q1", "status": "ok", "attempt_index": 0,
               "product_smiles_raw": REF})
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(W.StreamError, match="share"):
            W.write_streams([a, b], os.path.join(d, "p.jsonl"))


def test_a_foreign_seed_is_rejected():
    s = _stream(budget=1)
    with pytest.raises(W.StreamError, match="two streams"):
        s.add({"query_id": "q1", "status": "ok", "attempt_index": 0, "seed": 99,
               "product_smiles_raw": REF})


# =============================================================================================
# Attempt accounting at write time
# =============================================================================================

def test_a_short_stream_is_refused():
    s = _stream(budget=3)
    s.add({"query_id": "q1", "status": "ok", "attempt_index": 0, "product_smiles_raw": REF})
    with pytest.raises(W.StreamError, match="never emitted"):
        s.assert_complete()
    assert s.missing() == {"q1": [1, 2]}


def test_missing_attempts_are_filled_only_when_asked_and_are_recorded():
    s = _stream(budget=3)
    s.add({"query_id": "q1", "status": "ok", "attempt_index": 0, "product_smiles_raw": REF})
    assert s.fill_missing_as_error("preempted") == 2
    s.assert_complete()
    acct = s.accounting()
    assert acct["n_filled_as_error"] == 2 and acct["by_contract_status"]["error"] == 2


def test_an_out_of_range_index_is_refused():
    s = _stream(budget=3)
    with pytest.raises(W.StreamError, match="outside the scheduled budget"):
        s.add({"query_id": "q1", "status": "ok", "attempt_index": 7,
               "product_smiles_raw": REF})


def test_an_attempt_without_a_status_is_refused():
    s = _stream(budget=1)
    with pytest.raises(W.StreamError, match="explicit status"):
        s.add({"query_id": "q1", "attempt_index": 0, "product_smiles_raw": REF})


def test_an_undeclared_native_status_raises_rather_than_defaulting():
    s = _stream(budget=1)
    with pytest.raises(W.StreamError, match="no declared mapping"):
        s.add({"query_id": "q1", "status": "weird_new_failure", "attempt_index": 0})


def test_the_rule_baselines_no_match_status_is_translated_and_the_loss_recorded():
    """rules.py speaks a richer vocabulary than the contract; the merge is declared, not silent."""
    s = W.PredictionStream("random_edit", "vocab@prov1", "direct", 1, 2)
    s.add({"query_id": "q1", "status": "no_match", "attempt_index": 0})
    s.add({"query_id": "q1", "status": "ok", "attempt_index": 1, "product_smiles_raw": REF})
    acct = s.accounting()
    assert acct["by_native_status"]["no_match"] == 1
    assert acct["by_contract_status"]["empty"] == 1
    assert "no_match" in acct["lossy_status_mappings"]


# =============================================================================================
# The manifest
# =============================================================================================

def test_a_stand_in_checkpoint_forces_the_manifest_to_fixture():
    a = _adapter([f"PRODUCT: {REF}"] * 3)
    s = _stream()
    s.extend(a.run_query(_query(), k=3, seed=1))
    man = W.build_manifest([s], {"q1": {"parent_smiles": PARENT, "paper_id": "pA"}},
                           budget=3, source="real")
    assert man["source"] == "fixture"
    assert man["generation_record"]["source_forced_to_fixture"] is True
    assert ad.STAND_IN.method_id in man["generation_record"]["stand_in_methods"]


def test_scheduled_counts_total_attempts_so_reconcile_balances():
    """``reconcile`` counts every returned row for a method against one number."""
    a = _adapter([f"PRODUCT: {REF}"] * 6)
    s = _stream()
    s.extend(a.run_query(_query("q1"), k=3, seed=1))
    s.extend(a.run_query(_query("q2"), k=3, seed=1))
    man = W.build_manifest([s], {"q1": {"parent_smiles": PARENT},
                                 "q2": {"parent_smiles": PARENT}},
                           budget=3, source="fixture")
    assert man["scheduled"][ad.STAND_IN.method_id] == 6
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "p.jsonl")
        s.write(p)
        rec = reconcile(load_predictions(p), man["scheduled"])
    assert rec["all_accounted_for"], rec["rows"]
    assert rec["rows"][0]["missing"] == 0 and rec["rows"][0]["out_of_range"] == 0


# =============================================================================================
# End to end, through the evaluation CLI
# =============================================================================================

def test_end_to_end_adapter_to_cli_report():
    """Adapter output scored by the real CLI, producing a real report with computed numbers.

    Three scheduled attempts: one recovers the reference product, one is unparseable, one is
    empty. The report must therefore show validity 1/3 and a hit on level D -- numbers that can
    only come from the inputs.
    """
    from src.covalentformer_eval.cli import run

    a = _adapter([f"STRATEGY: fluorinate.\nPRODUCT: {REF}",
                  "PRODUCT: this(is[not]a molecule",
                  ""])
    s = _stream()
    s.extend(a.run_query(_query("q1"), k=3, seed=1))

    with tempfile.TemporaryDirectory() as d:
        pred = os.path.join(d, "p.jsonl")
        raw = os.path.join(d, "raw.jsonl")
        acct = s.write(pred, raw)
        man = W.build_manifest(
            [s],
            {"q1": {"parent_smiles": PARENT, "paper_id": "pA", "mode": "B", "split": "test"}},
            budget=3, source="real",
            pair_rows=[{"paper_id": "pA", "episode_uid": "e1",
                        "parent_key": mol_key(PARENT).key,
                        "product_key": mol_key(REF).key}],
            method_specs={ad.STAND_IN.method_id: ad.STAND_IN.as_dict()},
        )
        manp = W.write_manifest(os.path.join(d, "m.json"), man)
        out = os.path.join(d, "report")
        res = run(pred, manp, out)

        report = json.load(open(os.path.join(out, "report.json")))
        accounting = json.load(open(os.path.join(out, "accounting.json")))

    assert res["source"] == "fixture"            # stand-in: never presentable as a result
    assert res["all_accounted_for"] is True
    assert res["n_predictions"] == 3 and res["n_scored_rows"] == 1
    assert acct["by_contract_status"] == {"empty": 1, "invalid": 1, "ok": 1}

    rows = [r for t in report["tables"] for r in t["rows"]] if "tables" in report else []
    t0 = next(t for t in report["tables"] if t["table_id"].lower().startswith("t0"))
    row = t0["rows"][0]
    assert row["n_attempts"] == 3
    assert abs(row["validity"] - 1 / 3) < 1e-9, row["validity"]
    assert row["hit_D"] == 1.0, row            # the reference product was recovered
    assert accounting["source"] == "fixture"


# =============================================================================================
# Policy disclosure -- the qualifier that says what the scored output IS
# =============================================================================================

ANCHOR_DISCLOSURE = ("anchor supplied by the harness (enumerated terminal exit vectors), not "
                     "chosen by the method; scored output belongs to 'Delete + enumerated "
                     "anchors'")


def test_an_undeclared_disclosure_is_refused_not_dropped():
    """A qualifier dropped here is how 'Delete + enumerated anchors' becomes 'Delete'."""
    s = W.PredictionStream("delete", "delete.pt@zenodo7985201", "control", 1, 1)
    with pytest.raises(W.StreamError, match="does not declare"):
        s.add({"query_id": "q1", "status": "ok", "attempt_index": 0,
               "product_smiles_raw": REF, "policy_disclosure": ANCHOR_DISCLOSURE})


def test_a_declared_disclosure_reaches_the_accounting_and_the_manifest():
    s = W.PredictionStream("delete", "delete.pt@zenodo7985201", "control", 1, 1,
                           policy_disclosure=ANCHOR_DISCLOSURE)
    s.add({"query_id": "q1", "status": "ok", "attempt_index": 0, "product_smiles_raw": REF,
           "policy_disclosure": ANCHOR_DISCLOSURE})
    assert s.accounting()["policy_disclosure"] == ANCHOR_DISCLOSURE
    man = W.build_manifest([s], {"q1": {"parent_smiles": PARENT}}, budget=1, source="fixture")
    assert man["generation_record"]["policy_disclosures"]["delete"] == ANCHOR_DISCLOSURE


def test_two_streams_of_one_method_may_not_disagree_about_what_they_are():
    a = W.PredictionStream("delete", "delete.pt@zenodo7985201", "control", 1, 1,
                           policy_disclosure=ANCHOR_DISCLOSURE)
    b = W.PredictionStream("delete", "delete.pt@zenodo7985201", "control", 2, 1,
                           policy_disclosure="anchor chosen by the method")
    for s in (a, b):
        s.add({"query_id": "q1", "status": "ok", "attempt_index": 0,
               "product_smiles_raw": REF, "policy_disclosure": s.policy_disclosure})
    with pytest.raises(W.StreamError, match="disagreeing about their policy disclosure"):
        W.build_manifest([a, b], {"q1": {"parent_smiles": PARENT}}, budget=1, source="fixture")


def test_the_disclosure_is_a_method_fact_not_a_row_field():
    """It must not reach the prediction rows: the contract has no field for it, and 50,000
    identical copies of a sentence is not where a qualifier belongs."""
    s = W.PredictionStream("delete", "delete.pt@zenodo7985201", "control", 1, 1,
                           policy_disclosure=ANCHOR_DISCLOSURE)
    s.add({"query_id": "q1", "status": "ok", "attempt_index": 0, "product_smiles_raw": REF,
           "policy_disclosure": ANCHOR_DISCLOSURE})
    with tempfile.TemporaryDirectory() as d:
        p, r = os.path.join(d, "p.jsonl"), os.path.join(d, "raw.jsonl")
        s.write(p, r)
        row = json.loads(open(p).read().strip())
        raw = json.loads(open(r).read().strip())
    assert "policy_disclosure" not in row
    assert raw["policy_disclosure"] == ANCHOR_DISCLOSURE      # kept in the raw log per attempt
