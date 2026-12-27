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


HISTORICAL = 'data/covf_v93_panels_historical/SPLIT_ASSIGNMENT.json'


@pytest.mark.skipif(not __import__('os').path.exists(HISTORICAL),
                    reason='governing assignment absent at %s' % HISTORICAL)
def test_a_TRAIN_publication_is_ACCEPTED_against_the_committed_artifact():
    """THE ACCEPT CASE, which only became testable when the artifact was committed.

    Until then this gate was proven to REFUSE and not proven to ACCEPT -- indistinguishable
    from one that refuses everything. `load_historical` verifies BY HASH, so no fixture could
    ever have stood in for the real file, and relaxing that check to manufacture an accept case
    would have removed the one property that makes the gate worth having.
    """
    from sarsmith_eval.splits.historical_assignment import load_historical
    hist = load_historical(HISTORICAL)
    train = sorted(k for k, v in hist['assignment'].items() if v == 'train')
    assert train, 'the artifact carries no train publications -- fixture, not assignment'
    ann = ANN.copy()
    ann['paper_id'] = [train[0]]
    recs = panels.to_records(ann, MASK, historical_assignment=HISTORICAL)
    assert len(recs) == 1 and recs[0].paper_id == train[0]


@pytest.mark.skipif(not __import__('os').path.exists(HISTORICAL),
                    reason='governing assignment absent at %s' % HISTORICAL)
def test_a_TEST_publication_is_REFUSED_against_the_committed_artifact():
    """The other half of the pair on the SAME artifact: the gate must discriminate, not accept.

    Without this, the accept case above is satisfied by a gate that passes everything.
    """
    from sarsmith_eval.splits.historical_assignment import load_historical, SplitAuditError
    hist = load_historical(HISTORICAL)
    held = sorted(k for k, v in hist['assignment'].items() if v == 'test')
    assert held, 'the artifact carries no test publications -- fixture, not assignment'
    ann = ANN.copy()
    ann['paper_id'] = [held[0]]
    with pytest.raises(SplitAuditError):
        panels.to_records(ann, MASK, historical_assignment=HISTORICAL)


def test_the_data_CLI_defaults_to_the_GOVERNING_assignment_not_to_unaudited():
    """The build driver must audit by DEFAULT and expose a REASON-bearing escape, not a flag.

    `--allow-exposed` takes a REASON string rather than being a bare switch, so rebuilding a
    known-exposed population records why at the point of the decision. The unsafe panel is
    preserved deliberately -- the comparison against what the stopped arms consumed needs it --
    so this path must exist, but it must never be reachable by omission.
    """
    import os
    from sarsmith_model.data import cli as data_cli
    assert data_cli.GOVERNING_ASSIGNMENT.endswith(
        'covf_v93_panels_historical/SPLIT_ASSIGNMENT.json')
    # and it must NOT be the re-run artifact, which is the file a path-based check would take
    assert 'covf_v93_panels/SPLIT_ASSIGNMENT.json' not in data_cli.GOVERNING_ASSIGNMENT
    src = open(os.path.join(os.path.dirname(data_cli.__file__), 'cli.py')).read()
    # both call sites pass the path; neither defaults to a silenced check
    assert src.count('historical_assignment=GOVERNING_ASSIGNMENT') == 2
    assert "unaudited_reason='historical artifact not in tree" not in src
