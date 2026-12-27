"""`panels.to_records` must not build a population without a stated split decision.

ON 2026-12-27 the expanded 9,271-row panel was found to contain 132 historical TEST
publications -- 36 of them the blind chemist panel's own adjudication evidence -- and two
expanded arms consumed them; M3-R's selected checkpoint drew 23 of those 36. The panel had been
built and verified under the assignment live at the time, so nothing was careless. What was
missing was a mechanism: the audit was something a builder could forget.

So the decision is REQUIRED rather than defaulted. A default of "unaudited" would make the
contaminated case the silent one again, and this project has already recorded a default
silently selecting a regime (GATE_PANEL_MAX_QUERIES) and a clean property that survived only as
a side effect of the 512-episode cap.
"""
import pandas as pd
import pytest

from sarsmith_model.data import panels

ANN = pd.DataFrame({
    'paper_id': ['doc_1'], 'parent_smiles': ['CCO'], 'objective': ['o'],
    'hypothesis': ['h'], 'strategy': ['s'], 'product_smiles': ['CCCO'],
    'episode_uid': ['e1'], 'pair_uid': ['u1'], 'engine': ['gpt'],
    'proxy_edit_revealing': [False], 'proxy_result_revealing': [False],
    'pair_basis': ['explicit'], 'unit_contradiction_state': ['none'],
    'use_quantitative': [1], 'objective_met_states': [''], 'n_outcomes': [1],
})
MASK = pd.Series([True])


def test_building_a_population_with_NO_decision_is_REFUSED():
    with pytest.raises(ValueError) as err:
        panels.to_records(ANN, MASK)
    msg = str(err.value)
    assert 'historical' in msg.lower()
    # the message must name BOTH ways out, or a caller cannot act on it
    assert 'historical_assignment' in msg and 'unaudited_reason' in msg


def test_a_DECLARED_unaudited_build_still_works():
    """THE NON-VACUITY HALF. A guard tested only in the refusing direction is
    indistinguishable from one that refuses everything -- which is the exact criticism this
    campaign has levelled at several guards today, including one of mine.
    """
    recs = panels.to_records(ANN, MASK, unaudited_reason='historical artifact not in tree')
    assert len(recs) == 1
    assert recs[0].paper_id == 'doc_1'
    assert recs[0].parent_smiles == 'CCO'


def test_an_empty_reason_does_not_count_as_a_decision():
    """`unaudited_reason=''` is falsy and must not satisfy the requirement.

    A caller passing an empty string has made no statement, and accepting it would reinstate
    the silent default through the escape hatch rather than through the signature.
    """
    with pytest.raises(ValueError):
        panels.to_records(ANN, MASK, unaudited_reason='')


def test_a_BAD_assignment_path_refuses_by_HASH_not_by_existence(tmp_path):
    """The in-tree SPLIT_ASSIGNMENT.json differs from the historical one in 35.7% of
    publications while carrying the SAME seed and the SAME marginals, so the two are
    indistinguishable by shape. Only the hash separates them, and a file at the expected path
    is not the right file.
    """
    from sarsmith_eval.splits.historical_assignment import SplitAuditError
    wrong = tmp_path / 'SPLIT_ASSIGNMENT.json'
    wrong.write_text('{"assignment": {"doc_1": "train"}}')
    with pytest.raises(SplitAuditError) as err:
        panels.to_records(ANN, MASK, historical_assignment=str(wrong))
    assert 'sha256' in str(err.value).lower() or 'historical' in str(err.value).lower()
