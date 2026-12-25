"""Tests for the Section 6 predictions contract and attempt reconciliation."""
import json, os, tempfile
import pytest
from src.covalentformer_eval.io.predictions import (
    PredictionContractError, Prediction, REQUIRED_FIELDS, FORBIDDEN_FIELDS, VALID_STATUS,
    parse_row, load_predictions, assert_unique_attempts, reconcile,
    assert_equal_budgets, attempts_for_query, write_predictions,
)

def row(**kw):
    base = dict(query_id="q1", method_id="m1", checkpoint="ck1", condition_id="c1",
                seed=7, attempt_index=0, status="ok", product_smiles_raw="CCO")
    base.update(kw); return base

def pred(**kw):
    return parse_row(row(**kw))

# --- required fields ------------------------------------------------------------
def test_parses_a_valid_row():
    p = parse_row(row())
    assert p.query_id == "q1" and p.status == "ok"

@pytest.mark.parametrize("missing", REQUIRED_FIELDS)
def test_each_required_field_is_required(missing):
    r = row(); r.pop(missing)
    with pytest.raises(PredictionContractError, match="missing required fields"):
        parse_row(r)

def test_unknown_status_rejected():
    with pytest.raises(PredictionContractError, match="unknown status"):
        parse_row(row(status="probably_fine"))

@pytest.mark.parametrize("status", sorted(VALID_STATUS))
def test_every_declared_status_parses(status):
    assert parse_row(row(status=status)).status == status

def test_unknown_extra_fields_are_dropped_not_carried():
    p = parse_row(row(some_future_field="x"))
    assert not hasattr(p, "some_future_field")

# --- evidence must not ride along into scoring -----------------------------------
@pytest.mark.parametrize("bad", sorted(FORBIDDEN_FIELDS))
def test_evidence_fields_refused(bad):
    """A quote or measured value attached to a prediction would travel into the scoring path."""
    with pytest.raises(PredictionContractError, match="evidence fields"):
        parse_row(row(**{bad: "anything"}))

def test_forbidden_field_named_in_the_error():
    with pytest.raises(PredictionContractError, match="change_quote"):
        parse_row(row(change_quote="we added a methyl"))

def test_reference_product_is_forbidden():
    """The answer itself must never appear on a prediction row."""
    with pytest.raises(PredictionContractError):
        parse_row(row(reference_product="CCO"))

# --- attempt uniqueness -----------------------------------------------------------
def test_attempt_uid_distinguishes_every_axis():
    base = pred()
    for kw in (dict(method_id="m2"), dict(checkpoint="ck2"), dict(condition_id="c2"),
               dict(seed=8), dict(query_id="q2"), dict(attempt_index=1)):
        assert pred(**kw).attempt_uid != base.attempt_uid

def test_duplicate_attempts_rejected():
    with pytest.raises(PredictionContractError, match="duplicate attempt ids"):
        assert_unique_attempts([pred(), pred()])

def test_distinct_attempts_accepted():
    assert_unique_attempts([pred(attempt_index=0), pred(attempt_index=1)])

# --- round trip --------------------------------------------------------------------
def test_write_then_load_round_trip():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "pred.jsonl")
        n = write_predictions(p, [pred(attempt_index=0), pred(attempt_index=1)])
        got = load_predictions(p)
        assert n == 2 and len(got) == 2

def test_load_reports_file_and_line_on_error():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "pred.jsonl")
        with open(p, "w") as fh:
            fh.write(json.dumps(row()) + "\n")
            fh.write(json.dumps(row(status="nope", attempt_index=1)) + "\n")
        with pytest.raises(PredictionContractError, match=r":2:"):
            load_predictions(p)

def test_blank_lines_ignored():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "pred.jsonl")
        with open(p, "w") as fh:
            fh.write(json.dumps(row()) + "\n\n\n")
        assert len(load_predictions(p)) == 1

def test_load_rejects_duplicates_in_file():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "pred.jsonl")
        with open(p, "w") as fh:
            fh.write(json.dumps(row()) + "\n")
            fh.write(json.dumps(row()) + "\n")
        with pytest.raises(PredictionContractError, match="duplicate"):
            load_predictions(p)

# --- reconciliation: a short return must not shrink the denominator ------------------
def test_missing_attempts_reported():
    r = reconcile([pred(attempt_index=i) for i in range(3)], scheduled={"m1": 5})
    row0 = r["rows"][0]
    assert row0["missing"] == 2 and row0["returned"] == 3
    assert not r["all_accounted_for"] and r["groups_with_missing_attempts"] == ["m1"]

def test_complete_return_is_accounted_for():
    r = reconcile([pred(attempt_index=i) for i in range(5)], scheduled={"m1": 5})
    assert r["all_accounted_for"] and r["rows"][0]["missing"] == 0

def test_status_breakdown():
    preds = [pred(attempt_index=0, status="ok"),
             pred(attempt_index=1, status="invalid"),
             pred(attempt_index=2, status="timeout")]
    row0 = reconcile(preds, scheduled={"m1": 3})["rows"][0]
    assert (row0["ok"], row0["invalid"], row0["other_status"]) == (1, 1, 1)

def test_missing_rate_computed():
    row0 = reconcile([pred()], scheduled={"m1": 4})["rows"][0]
    assert row0["missing_rate"] == 0.75

def test_group_with_no_returns_still_listed():
    r = reconcile([pred()], scheduled={"m1": 1, "m2": 10})
    groups = {x["group"] for x in r["rows"]}
    assert groups == {"m1", "m2"}
    m2 = [x for x in r["rows"] if x["group"] == "m2"][0]
    assert m2["returned"] == 0 and m2["missing"] == 10

def test_unscheduled_group_has_none_missing():
    r = reconcile([pred()], scheduled={})
    assert r["rows"][0]["missing"] is None
    assert r["all_accounted_for"]      # unknown, not unaccounted

def test_queries_touched_counted():
    preds = [pred(query_id="q1"), pred(query_id="q2", attempt_index=1)]
    assert reconcile(preds, scheduled={"m1": 2})["rows"][0]["n_queries_touched"] == 2

# --- equal budgets -------------------------------------------------------------------
def test_unequal_budgets_refused():
    with pytest.raises(PredictionContractError, match="unequal candidate budgets"):
        assert_equal_budgets({"m1": 10, "m2": 50})

def test_equal_budgets_accepted():
    assert_equal_budgets({"m1": 10, "m2": 10})

def test_single_method_budget_fine():
    assert_equal_budgets({"m1": 10})

# --- gaps preserve budget position ------------------------------------------------------
def test_gap_emitted_as_empty_string():
    """A failed attempt consumed budget, so position must stay aligned with attempt_index."""
    preds = [pred(attempt_index=0, product_smiles_raw="CCO"),
             pred(attempt_index=2, product_smiles_raw="CCN")]
    assert attempts_for_query(preds, "q1", "m1") == ["CCO", "", "CCN"]

def test_empty_product_becomes_empty_string():
    preds = [pred(attempt_index=0, status="empty", product_smiles_raw=None)]
    assert attempts_for_query(preds, "q1", "m1") == [""]

def test_attempts_sorted_by_index_not_file_order():
    preds = [pred(attempt_index=1, product_smiles_raw="B"),
             pred(attempt_index=0, product_smiles_raw="A")]
    assert attempts_for_query(preds, "q1", "m1") == ["A", "B"]

def test_condition_filter_applies():
    # attempt_index is scoped WITHIN a condition (it is part of attempt_uid), so each
    # condition's stream starts at 0.
    preds = [pred(attempt_index=0, condition_id="c1", product_smiles_raw="A"),
             pred(attempt_index=0, condition_id="c2", product_smiles_raw="B")]
    assert attempts_for_query(preds, "q1", "m1", condition_id="c2") == ["B"]
    assert attempts_for_query(preds, "q1", "m1", condition_id="c1") == ["A"]


def test_condition_scoped_gap_is_preserved():
    """A condition whose stream starts at index 1 really is missing its first attempt."""
    preds = [pred(attempt_index=1, condition_id="c2", product_smiles_raw="B")]
    assert attempts_for_query(preds, "q1", "m1", condition_id="c2") == ["", "B"]

def test_unknown_query_returns_empty():
    assert attempts_for_query([pred()], "nope", "m1") == []
