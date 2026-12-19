#!/usr/bin/env python3
"""Regression suite for FIX 3 -- the v9.3.1 integrity assertions.

WHAT THIS GUARDS. Three confirmed silent half-corpus runs on 2026-12-19, each of which printed a
number that read as a result:

  1. `correction_layer.py --key` defaulted to the v9.2 answer key while `--tasks` pointed at the
     v9.3 run packets. The paper loop was `if not os.path.exists(tp): continue`, so the 50 cohort
     papers the key does not cover were skipped in silence and the layer printed
     "papers swept: 50". A FOURTH spelling made it worse and was never noticed: the v9.3 run key
     spells its documents `doc_36854` while the loop builds `'doc_%s.json' % doc_num`, so running
     the CORRECT key for that cohort looked for `doc_doc_36854.json` and swept 0/100, exit 0.
  2. `export_review_package.answer_key()` returned `{}` for a missing file, which made the
     exporter print "both endpoints with a SMILES: 0/3021 (0.0%)" as a finding about the
     extraction rather than as its own broken input.
  3. A frozen predictions file was nearly written with 0 records because a collection key was
     guessed rather than read.

HOW IT IS GUARDED, AND WHY YOU SHOULD BELIEVE IT. Each defect is REIMPLEMENTED here, in the shape
the old code had, and asserted to produce the wrong answer in silence -- then the new code is run
on the same inputs and asserted to raise. A test that only checks the new behaviour cannot tell
you the check is real; these do, because the broken version is right next to it and fails.

The half-corpus counts (50/100, 0/100) are MEASURED against the real cohorts in this checkout, not
asserted from the brief. Tests that need data skip cleanly when it is absent.

Run:  python tests/test_v9_3_1_integrity.py        (no pytest dependency)
      pytest tests/test_v9_3_1_integrity.py -v
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V931 = os.path.join(ROOT, 'experiments/covalentformer/v9_3_1')


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


IG = _load('v931_integrity', os.path.join(V931, 'integrity.py'))
EXP = _load('v931_export', os.path.join(V931, 'export_review_package.py'))

V92_COHORT = os.path.join(ROOT, 'data/v9_repr100')
V93_COHORT = os.path.join(ROOT, 'data/v9_3_run_cohort')
V92_KEY = os.path.join(V92_COHORT, 'ANSWER_KEY_DO_NOT_SHIP.json')
V93_KEY = os.path.join(V93_COHORT, 'ANSWER_KEY_DO_NOT_SHIP.json')
V93_TASKS = os.path.join(ROOT, 'data/v9_3_run_tasks')


def _raises(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except IG.IntegrityError as ex:
        return str(ex)
    except AssertionError as ex:
        return str(ex)
    raise AssertionError('expected an IntegrityError, got none')


# ===================== identifier normalisation: ONE spelling, in one place =================

def test_norm_doc_collapses_every_spelling_of_one_id():
    """Four spellings of one document id is how the half-corpus sweep got in."""
    for spelling in ('36854', 'doc_36854', 'doc_36854.json', 'doc_36854__a.json',
                     'doc_36854__b.json', '  doc_36854  '):
        assert IG.norm_doc(spelling) == '36854', spelling


def test_the_old_prefix_expression_is_demonstrably_broken_on_the_v93_key():
    """MEASURED, not asserted: the OLD expression finds 0 of 100 v9.3 packets, the new one 100.

    This is the defect nobody noticed: passing the CORRECT answer key for the v9.3 run cohort made
    the correction layer sweep ZERO papers and exit 0.
    """
    if not (os.path.exists(V93_KEY) and os.path.isdir(V93_TASKS)):
        return
    key = [d for d in json.load(open(V93_KEY)) if d != 'meta']
    assert len(key) == 100, len(key)
    old = sum(1 for d in key if os.path.exists(os.path.join(V93_TASKS, 'doc_%s.json' % d)))
    new = sum(1 for d in key
              if os.path.exists(os.path.join(V93_TASKS, 'doc_%s.json' % IG.norm_doc(d))))
    assert old == 0, 'the broken expression should reach 0 packets, reached %d' % old
    assert new == 100, 'normalised lookup should reach all 100 packets, reached %d' % new


# ===================== the measured half-corpus sweep ========================================

def test_measured_half_corpus_sweep_is_reproducible():
    """The v9.2 key covers exactly 50 of the 100 v9.3 cohort papers -- the confirmed defect.

    The old loop `continue`s over the other 50 and prints the remainder as if it were the corpus.
    Both halves are measured here so the fix is anchored to a number, not a story.
    """
    if not (os.path.exists(V92_KEY) and os.path.exists(V93_KEY)):
        return
    k92 = IG.norm_docs(d for d in json.load(open(V92_KEY)) if d != 'meta')
    cohort93 = IG.norm_docs(os.path.basename(f)
                            for f in glob.glob(os.path.join(V93_COHORT, 'workspaces/*/out/*__a.json')))
    assert len(cohort93) == 100 and len(k92) == 100
    assert len(cohort93 & k92) == 50, 'expected the documented 50/100 overlap, got %d' % len(cohort93 & k92)

    # the OLD behaviour, reimplemented: skip and carry on
    swept = [d for d in cohort93 if d in k92]
    assert len(swept) == 50, 'the broken loop must silently sweep 50'

    # the NEW behaviour on the same inputs: an error naming the count
    msg = _raises(IG.require_key_covers_cohort, k92, cohort93, 'answer key vs cohort')
    assert 'reached 50/100' in msg, msg
    assert 'ERROR, not a skip' in msg


def test_coverage_exemptions_must_be_named_not_budgeted():
    """A paper is exempted by NAME and on the record, never by an invisible `continue`."""
    exp, got = {'1', '2', '3'}, {'1', '2'}
    _raises(IG.require_coverage, exp, got, 'stage')
    r = IG.require_coverage(exp, got, 'stage', allow_missing=['3'])
    assert r['exempted'] == ['3'] and r['missing'] == []
    # a budget works too, but it must be asked for
    r = IG.require_coverage(exp, got, 'stage', max_missing=1)
    assert r['missing'] == ['3']


# ===================== missing input is never an empty default ==============================

def test_require_file_refuses_a_missing_or_empty_input():
    msg = _raises(IG.require_file, os.path.join(ROOT, 'no/such/key.json'), 'answer key')
    assert 'does not exist' in msg
    with tempfile.NamedTemporaryFile(suffix='.json') as fh:
        assert _raises(IG.require_file, fh.name, 'answer key').count('empty')


def test_answer_key_no_longer_returns_an_empty_dict_for_a_missing_file():
    """Defect 2, directly. The old function was `if not os.path.exists(path): return {}`."""
    src = open(os.path.join(V931, 'export_review_package.py')).read()
    assert 'if not os.path.exists(path): return {}' not in src, \
        'the silent {} default is back; a missing answer key blanks every structure column'
    _raises(EXP.answer_key, os.path.join(ROOT, 'no/such/answer_key.json'))


def test_an_empty_or_zero_row_output_fails_loudly():
    """Defect 3. Zero records is a broken input, not a result."""
    assert 'broken input, not a finding' in _raises(IG.require_nonempty, [], 'frozen predictions')
    assert _raises(IG.require_cardinality, 0, 244, 'frozen predictions')
    IG.require_nonempty([1], 'frozen predictions')          # and a real one passes


# ===================== join completeness ====================================================

def test_require_join_fails_below_the_declared_floor_and_names_the_misses():
    msg = _raises(IG.require_join, ['a', 'b', 'c', 'd'], ['a', 'b'], 'uid join')
    assert 'joined' in msg or 'join hit 2/4' in msg, msg
    assert "'c'" in msg and "'d'" in msg, 'the misses must be named: %s' % msg
    IG.require_join(['a', 'b'], ['a', 'b', 'z'], 'uid join')


def test_an_empty_left_side_is_not_a_perfect_join():
    """0/0 is 100% by arithmetic and nothing by meaning. It must raise."""
    assert _raises(IG.require_join, [], ['a'], 'uid join')


# ===================== schema compatibility =================================================

def test_required_columns_must_be_present():
    msg = _raises(IG.require_columns, ['a', 'b'], ['a', 'unit_suspect'], 'pairs CSV schema')
    assert 'unit_suspect' in msg


def test_a_populated_field_without_a_column_is_an_error_not_a_silent_drop():
    """The direct guard on DictWriter(extrasaction='ignore'), which destroyed `unit_suspect`."""
    msg = _raises(IG.require_fields_exported, ['endpoint', 'unit_suspect'], ['endpoint'],
                  'outcome schema')
    assert 'unit_suspect' in msg and 'extrasaction' in msg
    IG.require_fields_exported(['endpoint', 'debug'], ['endpoint'], 'outcome schema',
                               allow_dropped=['debug'])


# ===================== MUTATION: break the checks, prove the suite notices ==================

def test_mutation_removing_the_coverage_check_is_caught_by_this_suite():
    """Injected mutation: make require_coverage permissive. The suite above must then fail.

    This is how the earlier preflights established their checks were real: a check nobody has seen
    fail is a check nobody has tested.
    """
    real = IG.require_coverage
    try:
        IG.require_coverage = lambda exp, got, what, **kw: {
            'n_expected': len(set(exp)), 'n_reached': len(set(exp) & set(got)),
            'missing': [], 'unexpected_extra': [], 'exempted': []}
        caught = False
        try:
            test_coverage_exemptions_must_be_named_not_budgeted()
        except AssertionError:
            caught = True
        assert caught, 'MUTATION SURVIVED: a permissive require_coverage passed the suite'
    finally:
        IG.require_coverage = real


def test_mutation_restoring_the_silent_continue_is_caught():
    """Injected mutation: the old `if not exists: continue` loop, run on the real v9.3 inputs.

    Asserted to sweep 50 and say nothing -- which is the bug -- so the assertion that the new
    code raises on the same inputs is a comparison, not a claim.
    """
    if not (os.path.exists(V92_KEY) and os.path.isdir(V93_TASKS)):
        return
    key = [d for d in json.load(open(V92_KEY)) if d != 'meta']
    swept, skipped = [], []
    for d in key:                                   # the OLD loop, verbatim in shape
        tp = os.path.join(V93_TASKS, 'doc_%s.json' % d)
        if not os.path.exists(tp):
            skipped.append(d)
            continue
        swept.append(d)
    assert len(swept) == 50 and len(skipped) == 50, (len(swept), len(skipped))
    # and nothing about `skipped` ever reached the output -- that is the whole defect.
    cov = _raises(IG.require_coverage,
                  IG.norm_docs(os.path.basename(f) for f in glob.glob(os.path.join(
                      V93_COHORT, 'workspaces/*/out/*__a.json'))),
                  IG.norm_docs(swept), 'cohort papers swept')
    assert '50/100' in cov


def test_mutation_an_empty_answer_key_cannot_pass_the_exporter():
    """Injected mutation: an answer key whose every entry is empty. Must raise, not export."""
    d = tempfile.mkdtemp()
    p = os.path.join(d, 'ANSWER_KEY_DO_NOT_SHIP.json')
    json.dump({'36854': {}}, open(p, 'w'))
    assert _raises(EXP.answer_key, p)


# ===================== the stages themselves refuse a half corpus ============================

def test_score_all_refuses_a_cohort_whose_paper_count_is_not_what_was_declared():
    scorer = os.path.join(V931, 'score_all.py')
    V = os.path.join(ROOT, 'data/v9_final_validation')
    if not (os.path.exists(scorer) and os.path.isdir(V)):
        return
    p = subprocess.run([sys.executable, scorer, '--validation', V,
                        '--cohort', 'data/v9_repr100/workspaces/*/out/*__a.json',
                        '--expect-papers', '99', '--boot', '1', '--no-corrections'],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode != 0, 'a 100-paper cohort passed an --expect-papers 99 assertion'
    assert 'INTEGRITY' in (p.stdout + p.stderr)


def test_correction_layer_source_no_longer_holds_the_silent_continue():
    src = open(os.path.join(V931, 'correction_layer.py')).read()
    assert 'BARE number in the key, doc_ in tasks' not in src, \
        'the unnormalised packet-path expression is back'
    assert 'IG.require_key_covers_cohort' in src and 'IG.require_coverage' in src
    assert 'IG.require_nonempty(papers' in src


# ===================== runner ================================================================

def _main():
    fns = [(k, v) for k, v in sorted(globals().items())
           if k.startswith('test_') and callable(v)]
    bad = 0
    for name, fn in fns:
        try:
            fn()
            print('  PASS  %s' % name)
        except Exception as ex:
            bad += 1
            print('  FAIL  %s\n        %s' % (name, str(ex).replace('\n', '\n        ')[:600]))
    print('\n%d/%d passed' % (len(fns) - bad, len(fns)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(_main())
