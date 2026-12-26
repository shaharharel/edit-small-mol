"""E2Dev panel guards.

The non-leakage check is the one that matters here, and it is tested in BOTH directions. Its
first version scanned the serialized inputs for the words 'hypothesis', 'strategy', 'direct' and
'product', and failed on "direct" inside an objective's own prose -- the objectives are English
sentences about chemistry, so a substring scan cannot separate a leaked FIELD from a vocabulary
word. It is now a structural check on key sets, and a replacement guard is worthless until it is
shown to still FIRE, so `test_the_non_leakage_guard_is_not_vacuous` plants a reference field and
requires a failure.
"""
from __future__ import annotations

import json
import os

import pytest

PANEL = os.path.join('data', 'e2dev_panel')
INPUTS = os.path.join(PANEL, 'E2Dev_inputs.json')
SCORING = os.path.join(PANEL, 'E2Dev_scoring_only.json')
WATERFALL = os.path.join(PANEL, 'E2Dev_WATERFALL.json')

ALLOWED_TOP = {'inputs', 'join_keys'}
ALLOWED_INPUTS = {'parent_smiles', 'objective'}
ALLOWED_KEYS = {'query_id'}


def _need(path: str):
    if not os.path.exists(path):
        pytest.skip('E2Dev panel input is absent: %s (build with build_e2dev.py)' % path)
    return json.load(open(path))


def _check_record(rec: dict) -> None:
    """The structural non-leakage rule, as one function so the guard and its
    non-vacuity test cannot drift apart by being written twice."""
    assert set(rec) == ALLOWED_TOP, 'record keys %s' % sorted(rec)
    assert set(rec['inputs']) == ALLOWED_INPUTS, 'inputs keys %s' % sorted(rec['inputs'])
    assert set(rec['join_keys']) == ALLOWED_KEYS, 'join_keys %s' % sorted(rec['join_keys'])


def test_inputs_carry_parent_and_objective_only():
    recs = _need(INPUTS)
    assert recs, 'panel is empty'
    for rec in recs:
        _check_record(rec)


def test_the_non_leakage_guard_is_not_vacuous():
    """Plant each reference field in turn; the guard must reject every one.

    Without this, replacing the substring scan with a key-set check is untested in the only
    direction that matters -- a guard that accepts everything also accepts a clean panel.
    """
    recs = _need(INPUTS)
    base = json.loads(json.dumps(recs[0]))
    for field, value in (('hypothesis', 'a planted hypothesis'),
                         ('strategy', 'a planted strategy'),
                         ('direct', ['CCO']),
                         ('product_smiles', 'CCO')):
        bad = json.loads(json.dumps(base))
        bad['inputs'][field] = value
        with pytest.raises(AssertionError):
            _check_record(bad)
    # and a leak at the top level, not only inside `inputs`
    bad = json.loads(json.dumps(base))
    bad['reasoning'] = {'hypothesis': 'planted'}
    with pytest.raises(AssertionError):
        _check_record(bad)


def test_an_objective_may_contain_the_word_direct():
    """The regression the substring scan caused: ordinary prose must not be a leak.

    This is the case that broke the first guard, kept as a test so the substring version
    cannot be reintroduced without failing here.
    """
    rec = {'inputs': {'parent_smiles': 'CCO',
                      'objective': 'Improve direct inhibition and reduce product degradation.'},
           'join_keys': {'query_id': 'e2_test'}}
    _check_record(rec)


def test_series_level_is_reported_unobtainable_not_zero():
    meta = _need(WATERFALL)
    s = meta['series_level']
    assert s['status'] == 'UNOBTAINABLE', s
    assert s['tables_checked'], 'the claim must name the tables it checked'
    assert 'reason' in s and s['reason']


def test_waterfall_stages_are_monotone_and_nonzero():
    meta = _need(WATERFALL)
    stages = meta['waterfall']
    assert stages, 'no waterfall recorded'
    for a, b in zip(stages, stages[1:]):
        assert b['pairs'] <= a['pairs'], 'stage %r grew the panel' % b['stage']
    for s in stages:
        # A clean zero is the documented trap: the pair flags are STRING "1"/"0", and a
        # `== True` test took 13,335 rows to 0 with no error at all.
        assert s['pairs'] > 0, 'stage %r emptied the panel' % s['stage']


def test_scoring_file_covers_every_input_query():
    recs = _need(INPUTS)
    scoring = _need(SCORING)
    qids = {r['join_keys']['query_id'] for r in recs}
    assert qids == set(scoring), 'inputs and scoring disagree on the query set'
    for qid, v in scoring.items():
        assert v['direct'], 'query %s has no references' % qid
        assert v['n_references'] == len(v['direct'])


def test_panel_is_validation_only():
    meta = _need(WATERFALL)
    assert meta['partition'] == 'validation'
    assert 'SEALED' in meta['held_out_test']
