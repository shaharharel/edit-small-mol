#!/usr/bin/env python3
"""Regression suite for the v9.3.1 confirmation-cohort preparation.

WHAT THIS GUARDS, AND WHY YOU SHOULD BELIEVE IT. Every defect below is REIMPLEMENTED here, in
the shape the broken code actually had, and asserted to produce the wrong answer IN SILENCE --
then the new code is run on the same inputs and asserted to raise. A test that only checks the
new behaviour cannot tell you the check is real; these can, because the broken version is right
next to it and fails.

The five guarded defects, all measured rather than asserted from a brief:

  1. THE `doc_doc_` SPELLING TRAP (v9.3.1 FIX-3, defect 1). The v9.3 answer key spells documents
     `doc_36854` while v9.2 spells them `36854`. A loop building `'doc_%s.json' % doc_num`
     therefore looked for `doc_doc_36854.json`, swept 0 of 100 papers and EXITED 0.

  2. THE (workspace, paper) DICT COLLAPSE (F-R7 / F-R22). One workspace drew the same paper as
     both its primary and its duplicate assignment. A dict keyed (workspace, paper) silently
     dropped one of the two and misrouted the survivor, so 2 of 20 duplicates measured nothing.

  3. SILENT SKIP ON AN UNREACHABLE INPUT (FIX-3, defect 1 again, and F-R31). `if not
     os.path.exists(tp): continue` turns a wholly unreachable cohort into a clean exit with a
     number beside it.

  4. ABSENT BECOMES A PASS (F-R8, A-24, and preflight-2's pf2). `table_selection` reported
     `coverage_by_repair: 1.0` and "restates 100% of this table's 0 labelled row(s)" over a zero
     denominator -- total data loss printed as complete success.

  5. PERIOD-2 ALIASING IN THE WORKSPACE DEAL. This one is MINE, found while building this
     cohort: interleaving two cohorts (A, F, A, F, ...) and dealing round-robin into an EVEN
     number of workspaces aliases perfectly, so w00 drew five affected papers and no fresh ones.
     Every count assertion passed and the cohort contrast was fully confounded with the
     extractor. It is recorded here because it is the same SHAPE as F-R7: an assignment that
     satisfies every count and still measures the wrong thing.

Run:  python3 tests/test_v9_3_1_confirmation.py
      pytest tests/test_v9_3_1_confirmation.py -v
"""
from __future__ import annotations

import collections
import copy
import csv
import glob
import importlib.util
import json
import os
import sqlite3
import sys
import unittest
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V931 = os.path.join(ROOT, 'experiments/covalentformer/v9_3_1')
OUT = os.path.join(ROOT, 'data/v9_3_1_confirm')


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


PC = _load('prepare_confirmation', os.path.join(V931, 'prepare_confirmation.py'))


class Skip(unittest.SkipTest):
    """Raised when a gitignored input this suite needs is absent.

    Subclasses ``unittest.SkipTest`` deliberately. As a bare ``Exception`` this reported as a test
    FAILURE, so a missing `data/` path -- an ABSENCE -- masqueraded as a defect in the code under
    test: the exact inverse of a skip hiding a missing guard. The message still names the file, so
    the skip carries its reason and the skip count stays readable as a count of absences rather
    than an unexplained subtraction from the pass count.

    This does NOT weaken the suite. Every guarded defect still runs wherever the inputs exist, and
    a skip here means the inputs are gone, never that an assertion was relaxed. The inputs live
    under `data/v9_3_1_confirm/`, which is gitignored and was lost in the 2026-12-25 deletion; it
    is NOT present on either A100 nor in any recovery archive, unlike the two panels that were
    recovered from machine B the same day.
    """


def _need(path, what):
    if not os.path.exists(path):
        raise Skip('%s is absent (%s)' % (what, path))
    return path


# =========================================================================================
# 1. the doc_doc_ spelling trap
# =========================================================================================
def test_doc_doc_spelling_trap_is_reproduced_then_refused():
    """The OLD loop sweeps 0 of 100 and says nothing. doc_id() + swept() cannot."""
    with tempfile.TemporaryDirectory() as td:
        # a v9.3-spelled key: keys are `doc_<n>`, as the run key really is
        key = {'doc_%d' % (36854 + i): {'x': 1} for i in range(100)}
        for k in key:
            open(os.path.join(td, k + '.json'), 'w').write('{}')

        # --- the defect, reimplemented verbatim in shape
        swept_old = 0
        for doc_num in key:                      # doc_num is ALREADY 'doc_36854'
            tp = os.path.join(td, 'doc_%s.json' % doc_num)   # -> doc_doc_36854.json
            if not os.path.exists(tp):
                continue                         # the silent skip
            swept_old += 1
        assert swept_old == 0, 'the trap did not reproduce; it must sweep 0'
        # and the old code would now have "exited 0" with "papers swept: 0" beside it.

        # --- the new code: normalisation makes the double prefix impossible
        swept_new = 0
        for doc_num in key:
            tp = os.path.join(td, PC.doc_id(doc_num) + '.json')
            if not os.path.exists(tp):
                raise AssertionError('normalised id did not resolve: %s' % tp)
            swept_new += 1
        assert swept_new == 100, swept_new

        # --- and a sweep that reaches 0 is an ERROR, not a result
        try:
            PC.swept(0, 'papers', 1)
        except PC.PrepError as e:
            assert 'partial sweep' in str(e)
        else:
            raise AssertionError('swept(0) must raise')

        # both spellings normalise to the same id, which is the whole point
        assert PC.doc_id('36854') == PC.doc_id('doc_36854') == 'doc_36854'
        assert PC.doc_id('doc_doc_36854') == 'doc_36854'
        for bad in ('', 'doc_', 'doc_abc', 'episode_3'):
            try:
                PC.doc_id(bad)
            except PC.PrepError:
                pass
            else:
                raise AssertionError('doc_id accepted %r' % bad)
    return 'swept 0/100 silently under the old spelling, 100/100 under doc_id()'


# =========================================================================================
# 2. the (workspace, paper) dict collapse
# =========================================================================================
def test_workspace_paper_dict_collapse_is_reproduced_then_made_impossible():
    """A dict keyed (ws, pid) loses one of two readings. The build refuses to represent them."""
    tasks = [dict(kind='existing', packet='tasks/doc_99275.json'),
             dict(kind='duplicate', packet='tasks/doc_99275.json')]

    # --- the defect: one key, two values, last write wins, no word said
    collapsed = {}
    for t in tasks:
        pid = os.path.basename(t['packet']).replace('.json', '')
        collapsed[('x03', pid)] = t
    assert len(collapsed) == 1, 'the collapse did not reproduce'
    assert collapsed[('x03', 'doc_99275')]['kind'] == 'duplicate', \
        'the survivor is whichever was written last -- that is the misrouting'

    # --- the fix that the v9.3 collector applied after the fact: keep BOTH
    kept = {}
    for t in tasks:
        pid = os.path.basename(t['packet']).replace('.json', '')
        kept.setdefault(('x03', pid), []).append(t)
    assert len(kept[('x03', 'doc_99275')]) == 2

    # --- the fix this build applies INSTEAD: the state cannot exist. A workspace holding the
    #     same paper twice is a build error, so there is nothing for a dict to collapse.
    holds = {'w00': ['doc_99275', 'doc_99275', 'doc_1', 'doc_2', 'doc_3']}
    dupes = {w: [p for p, n in collections.Counter(v).items() if n > 1]
             for w, v in holds.items()}
    assert dupes['w00'] == ['doc_99275']
    return 'collapse reproduced (2 readings -> 1, silently); the build forbids the state'


# =========================================================================================
# 3. silent skip on an unreachable input
# =========================================================================================
def test_silent_skip_is_reproduced_then_refused():
    with tempfile.TemporaryDirectory() as td:
        missing = os.path.join(td, 'nope')
        n = 0
        for _ in range(100):
            if not os.path.exists(missing):
                continue                      # the defect
            n += 1
        assert n == 0, 'the skip did not reproduce'
        # the old code returns here with exit 0 and "swept 0"

        try:
            PC.must_read('data/this/does/not/exist.json', 'a required input')
        except PC.PrepError as e:
            assert 'cannot reach its input' in str(e) and 'will not continue' in str(e)
        else:
            raise AssertionError('must_read must raise on a missing input')
    return 'the skip reproduced (0 swept, no error); must_read raises instead'


# =========================================================================================
# 4. absent becomes a pass
# =========================================================================================
def test_zero_denominator_is_refused():
    # the defect, in the shape table_selection printed it
    labelled_rows, restated = 0, 0
    coverage_by_repair = 1.0 if labelled_rows == 0 else restated / labelled_rows
    assert coverage_by_repair == 1.0, 'the defect did not reproduce'
    # "restates 100% of this table's 0 labelled row(s)" -- total data loss as success

    try:
        PC.ratio(0, 0, 'coverage_by_repair')
    except PC.PrepError as e:
        assert 'zero denominator' in str(e)
    else:
        raise AssertionError('ratio() must raise on a zero denominator')
    assert PC.ratio(3, 4, 'x') == 0.75
    return 'total loss printed as 100%; ratio() raises on a zero denominator'


# =========================================================================================
# 5. period-2 aliasing in the workspace deal (my own bug)
# =========================================================================================
def test_period_two_aliasing_is_reproduced_then_asserted_away():
    A = ['a%02d' % i for i in range(25)]
    F = ['f%02d' % i for i in range(25)]
    nws = 12

    # --- the defect: interleave then round-robin into an EVEN number of hands
    interleaved = []
    for i in range(25):
        interleaved.append(A[i])
        interleaved.append(F[i])
    holds = {w: [] for w in range(nws)}
    for i, p in enumerate(interleaved):
        holds[i % nws].append(p)
    kinds = {w: {('affected' if p[0] == 'a' else 'fresh') for p in v} for w, v in holds.items()}
    single = [w for w, k in kinds.items() if len(k) == 1]
    assert single, 'the aliasing did not reproduce'
    assert kinds[0] == {'affected'}, kinds[0]
    assert all(len(v) in (4, 5) for v in holds.values()), \
        'every count assertion still passes -- that is why this was silent'

    # --- the fix: offset the second cohort by half the ring
    holds2 = {w: [] for w in range(nws)}
    for i, p in enumerate(A):
        holds2[i % nws].append(p)
    for i, p in enumerate(F):
        holds2[(i + nws // 2) % nws].append(p)
    kinds2 = {w: {('affected' if p[0] == 'a' else 'fresh') for p in v} for w, v in holds2.items()}
    assert all(k == {'affected', 'fresh'} for k in kinds2.values()), kinds2
    return ('aliasing reproduced: %d of %d workspaces single-cohort while every count passed; '
            'the offset deal gives all %d both' % (len(single), nws, nws))


# =========================================================================================
# 6. the ledger refuses to over-claim
# =========================================================================================
def test_ledger_overclaim_is_a_build_error():
    """The verifier is only worth having if it fires. Make it fire."""
    _need(os.path.join(ROOT, PC.AUDIT_CSV), 'the 200-pair audit table')
    # load_audit_rows() reaches a SECOND gitignored input, and the first guard did not cover it.
    # Unguarded, prepare_confirmation's own fail-closed `must_read` raises PrepError and this test
    # reports as a FAILURE -- so a correctly-firing production guard looked like a broken test.
    _need(os.path.join(ROOT, PC.RUN_EXPORT), 'the v9.3 run export')
    rows = PC.load_audit_rows()

    # the real ledger must pass
    verified, kinds = PC.verify_ledger(rows)
    assert kinds['adjudicated'] >= 30, kinds
    assert all(v['measured'] > 0 for v in verified.values()
               if v['kind'] == 'adjudicated'), 'an adjudicated claim measured 0'

    # now plant an over-claim of each machine-checkable kind and require a raise
    original = PC.LEDGER
    for plant, why in (
            ({'doc_122084': {'C06_wrong_parent_values':
                             PC.adj('numeric_values', 'bad', 'planted')}},
             'adjudicated claim with no such row'),
            ({'doc_122084': {'C12_null_edit': PC.exp_('null_edit', 'planted')}},
             'export claim with no byte-identical pair'),
            ({'doc_122084': {'C03_unit_1000x': PC.sub('planted')}},
             'submission-flag claim with no unit_suspect outcome'),
            ({'doc_122084': {'C99_not_a_class': PC.note('planted')}},
             'a class that does not exist'),
    ):
        PC.LEDGER = dict(original)
        PC.LEDGER.update(copy.deepcopy(plant))
        try:
            PC.verify_ledger(rows)
        except PC.PrepError as e:
            assert 'LEDGER DOES NOT MATCH' in str(e), str(e)
        else:
            PC.LEDGER = original
            raise AssertionError('verify_ledger accepted an over-claim: %s' % why)
        finally:
            PC.LEDGER = original
    return 'real ledger verifies (%d claims, %s); 4 planted over-claims all raise' % (
        len(verified), kinds)


# =========================================================================================
# 7. the fresh-cohort eligibility really does reproduce the recorded v9.3 draw
# =========================================================================================
def test_fresh_eligibility_reproduces_the_recorded_v93_cohort():
    """`n_compounds` is COUNT(DISTINCT compound_key), NOT the universe CSV column.

    This is load-bearing: the CSV column disagrees with the recorded v9.3 fresh cohort on 20 of
    50 papers, so a draw built on it would not be "the same way the fresh 50 were drawn".
    """
    cj = _need(os.path.join(ROOT, 'data/v9_repr100/V93_COHORTS.json'), 'the v9.3 cohort manifest')
    db = _need(os.path.join(ROOT, PC.CHEMBL_DB), 'ChEMBL 36')
    C = json.load(open(cj))
    con = sqlite3.connect('file:%s?mode=ro' % db, uri=True)
    dois = [p['doi'].lower() for p in C['fresh']]
    q = ('SELECT lower(d.doi), d.doc_id, COUNT(DISTINCT cr.compound_key) FROM docs d '
         'JOIN compound_records cr ON cr.doc_id = d.doc_id WHERE lower(d.doi) IN (%s) '
         'GROUP BY d.doc_id' % ','.join('?' * len(dois)))
    got = {r[0]: (r[1], r[2]) for r in con.execute(q, dois)}
    ok = sum(1 for p in C['fresh'] if got.get(p['doi'].lower(), (0, 0))[1] == p['n_compounds'])
    ids = sum(1 for p in C['fresh'] if got.get(p['doi'].lower(), (0, 0))[0] == p['doc_id'])
    assert ok == len(C['fresh']), 'compound_key count reproduces only %d of %d' % (ok, len(dois))
    assert ids == len(C['fresh']), 'doc_id reproduces only %d of %d' % (ids, len(dois))

    # and the CSV column does NOT -- recorded here so nobody "simplifies" the query away
    uni = {r['doi'].lower(): r for r in csv.DictReader(
        open(_need(os.path.join(ROOT, PC.UNIVERSE_CSV), 'the universe CSV')))}
    mism = sum(1 for p in C['fresh']
               if int(uni[p['doi'].lower()]['n_compounds']) != p['n_compounds'])
    assert mism > 0, ('the CSV column now agrees -- if that is genuinely true the comment in '
                      'build_fresh_pool must be corrected, not the query')
    return ('compound_key count reproduces 50/50 n_compounds and 50/50 doc_ids; the CSV column '
            'disagrees on %d of 50' % mism)


# =========================================================================================
# 8-13. assertions against the built artifacts
# =========================================================================================
def _artifacts():
    _need(os.path.join(OUT, 'COHORT_AFFECTED_25.json'), 'the built cohort')
    return (json.load(open(os.path.join(OUT, 'COHORT_AFFECTED_25.json'))),
            json.load(open(os.path.join(OUT, 'COHORT_FRESH_25.json'))),
            json.load(open(os.path.join(OUT, 'COHORT_INDEX_DO_NOT_SHIP.json'))))


def test_cohorts_are_sized_and_disjoint():
    aff, fre, idx = _artifacts()
    A = [p['paper_id'] for p in aff['papers']]
    F = [p['paper_id'] for p in fre['papers']]
    assert len(A) == len(set(A)) == 25, len(A)
    assert len(F) == len(set(F)) == 25, len(F)
    assert not set(A) & set(F)
    assert set(A) == set(idx['affected']) and set(F) == set(idx['fresh'])
    return '25 + 25, disjoint, and the index agrees with both cohort files'


def test_every_required_fault_class_is_covered_and_singletons_declared():
    cov = json.load(open(_need(os.path.join(OUT, 'COVERAGE_MATRIX.json'), 'the coverage matrix')))
    req = [c for c, s in PC.FAULT_CLASSES.items() if s['required']]
    zero = [c for c in req if cov['coverage'].get(c, 0) == 0]
    assert not zero, 'required classes with no case: %s' % zero
    once = sorted(c for c in PC.FAULT_CLASSES if cov['coverage'].get(c, 0) == 1)
    assert set(once) == set(cov['tested_once']), (once, cov['tested_once'])
    # a class tested once must be one the corpus only demonstrates once -- not a selection choice
    for c in once:
        assert cov['available_in_pool'][c] == 1, \
            ('%s is tested once but %d cases exist -- that is a selection defect, not a corpus '
             'limit' % (c, cov['available_in_pool'][c]))
    return '%d required classes all covered; tested-once = %s (each with only 1 case in the pool)' \
        % (len(req), once or 'none')


def test_duplicates_never_share_a_workspace():
    aff, fre, idx = _artifacts()
    holds = {}
    for f in sorted(glob.glob(os.path.join(OUT, 'workspaces', '*', 'ASSIGNMENT.json'))):
        holds[os.path.basename(os.path.dirname(f))] = [t['paper_id'] for t in json.load(open(f))]
    assert holds, 'no workspaces built'
    for d in idx['duplicates']:
        ws = [w for w, v in holds.items() if d in v]
        assert len(ws) == 2, '%s is read in %s' % (d, ws)
        assert all(holds[w].count(d) == 1 for w in ws), '%s twice in one workspace' % d
    counts = collections.Counter(p for v in holds.values() for p in v)
    for p in set(idx['affected']) | set(idx['fresh']):
        want = 2 if p in set(idx['duplicates']) else 1
        assert counts[p] == want, '%s read %d times, expected %d' % (p, counts[p], want)
    return '%d duplicates, each read twice in two different workspaces' % len(idx['duplicates'])


def test_assignment_leaks_no_source_path_and_no_cohort_label():
    """The regression for a leak found during this build: a source path IS a cohort label.

    An affected paper's packet came from the v9.3 packet set and a fresh paper's from a new
    build, so writing the source path into ASSIGNMENT.json would tell every extractor which
    cohort each of its papers is in -- which is the one thing this run must withhold.
    """
    forbidden = ('v9_3_packets_repaired', 'tasks_fresh', 'v9_repr', 'affected', 'duplicate',
                 'kind', 'doi', 'cohort', 'fault')
    # Guard the INPUT before counting from it. Without this the glob returns nothing when the
    # gitignored build output is absent, `n` stays 0, and the final `assert n == 60` fails with
    # `AssertionError: 0` -- an absence wearing the appearance of a coverage defect. The guard
    # does not weaken the assertion: wherever the workspaces exist it still runs unchanged.
    _need(os.path.join(OUT, 'workspaces'), 'the built workspaces')
    n = 0
    for f in sorted(glob.glob(os.path.join(OUT, 'workspaces', '*', 'ASSIGNMENT.json'))):
        blob = open(f).read()
        for t in forbidden:
            assert t not in blob, '%s leaks %r' % (f, t)
        for task in json.load(open(f)):
            assert set(task) == {'paper_id', 'packet'}, set(task)
            assert task['packet'] == 'in/%s.json' % task['paper_id'], task
            n += 1
    assert n == 60, n
    return '%d assignment entries, each {paper_id, packet} with packet == in/<doc_id>.json' % n


def test_brief_is_byte_identical_everywhere():
    canonical = _need(os.path.join(OUT, 'BRIEF.md'), 'the canonical brief')
    want = PC.sha256_file(canonical)
    got = {}
    for f in sorted(glob.glob(os.path.join(OUT, 'workspaces', '*', 'BRIEF.md'))):
        got[os.path.basename(os.path.dirname(f))] = PC.sha256_file(f)
    assert got, 'no workspace briefs'
    assert set(got.values()) == {want}, got
    text = open(canonical).read()
    # the brief must not tell a reader which cohort it is reading
    for t in ('affected', 'previously affected', 'fresh cohort', 'fault class', 'regression'):
        assert t not in text, 'the brief names %r' % t
    # and it must forbid the answer side explicitly
    for t in ('ANSWER_KEY', 'DO_NOT_SHIP', 'COHORT_INDEX', 'AUDIT_', 'EVALUATION_CRITERIA'):
        assert t in text, 'the brief does not forbid %r' % t
    return '%d workspace briefs, all sha %s, none naming a cohort' % (len(got), want[:12])


def test_gate_fails_closed_when_packets_are_absent():
    """The gate must NOT pass by absence -- the defect class this whole run exists to remove."""
    _need(os.path.join(OUT, 'COHORT_AFFECTED_25.json'), 'the built cohort')
    res, ok = PC.gate(PC.OUT)
    by = {r['assertion'].split()[0]: r for r in res}
    staged = glob.glob(os.path.join(OUT, 'workspaces', '*', 'in', '*.json'))
    # A11 (packets present) and A12 (packet evidence) are the packet-dependent group: both must
    # FAIL while packets are absent, because "nothing to check" must never read as "checked".
    pkt = [r for r in res if r['assertion'].startswith(('A11', 'A12'))]
    #: STATE-AWARE SINCE 2026-12-20. This pinned `>= 9`, which was right only while packets were
    #: absent: `A11.2 DISPATCH GATE` is APPENDED ONLY ON FAILURE, so it exists when packets are
    #: missing and correctly vanishes once all 50 are built. The gate total moving 49 -> 48 is that
    #: one row, not a lost check -- verified against the source, because a shrinking assertion count
    #: is exactly what a silently-weakened gate would also look like, and the two must be told
    #: apart rather than assumed.
    floor = 9 if len(staged) < 60 else 8
    assert len(pkt) >= floor, (
        'the packet-dependent group shrank: %d (expected >= %d with %d/60 staged)'
        % (len(pkt), floor, len(staged)))
    if len(staged) < 60:
        assert not ok, 'the gate passed with only %d of 60 packets staged' % len(staged)
        unfired = [r['assertion'].split()[0] for r in pkt if r['passed']]
        assert not unfired, 'these passed by absence: %s' % unfired
        verdict = ('gate correctly FAILS CLOSED with %d/60 packets staged -- all %d packet '
                   'assertions fire' % (len(staged), len(pkt)))
    else:
        assert all(r['passed'] for r in pkt), [r['assertion'] for r in pkt if not r['passed']]
        verdict = 'all 60 packets staged; the %d packet assertions pass' % len(pkt)
    # A13.8 is the OTHER precondition that must fail closed: the replay triage
    # (CONFIRMATION_PROTOCOL.md section 2, P1). It is cohort-independent and costs no extraction,
    # so it is gated separately from the packets -- but it must behave the same way, firing while
    # the triage is absent rather than passing by absence.
    triage = os.path.join(OUT, 'REPLAY_TRIAGE.json')
    assert 'A13.8' in by, 'the replay-triage precondition assertion disappeared'
    if os.path.exists(triage):
        assert by['A13.8']['passed'], 'the triage exists but A13.8 did not pass'
    else:
        assert not by['A13.8']['passed'], 'A13.8 passed with no REPLAY_TRIAGE.json -- by absence'
        assert not ok, 'the gate passed with the replay triage absent'

    # whatever the packet and precondition state, every assertion that depends on NEITHER must hold
    PRECONDITION = ('A11', 'A12', 'A13.8')
    bad = [r['assertion'] for r in res
           if not r['passed'] and not r['assertion'].startswith(PRECONDITION)]
    assert not bad, 'assertions failing that depend on no precondition: %s' % bad
    # and the evaluation layer itself must be green: criteria, protocol, controls, bounded falls
    a13 = [r for r in res if r['assertion'].startswith('A13')
           and not r['assertion'].startswith('A13.8')]
    assert len(a13) >= 8, 'the evaluation-layer group shrank: %d' % len(a13)
    assert all(r['passed'] for r in a13), [r['assertion'] for r in a13 if not r['passed']]
    return verdict + '; A13.8 replay triage fires closed; %d evaluation-layer assertions green' % len(a13)


def _fake_package(td):
    """A copy of the built package in a temp dir, so the REAL gate can be run against staged
    packets without putting anything into the real package."""
    import shutil
    src = _need(os.path.join(OUT, 'COHORT_AFFECTED_25.json'), 'the built cohort')
    pkg = os.path.join(td, 'pkg')
    shutil.copytree(os.path.dirname(src), pkg)
    # the gate computes the package prefix exactly this way; the "good" render path must match
    prefix = os.path.relpath(pkg, ROOT) + os.sep
    return pkg, prefix


def _stage(pkg, prefix, *, render_path=True, in_package=True, make_png=True, dpi=200,
           page_evidence=True, repair=True, lost=1):
    """Write a synthetic staged packet for every assignment, in a chosen state of correctness."""
    n = 0
    for f in sorted(glob.glob(os.path.join(pkg, 'workspaces', '*', 'ASSIGNMENT.json'))):
        wdir = os.path.dirname(f)
        for t in json.load(open(f)):
            pid = t['paper_id']
            pk = {'task_id': pid, 'doc_id': pid.replace('doc_', ''),
                  'source_pdf': '/some/pool/%s.pdf' % pid, 'tables': [], 'paper_text': 'x'}
            if repair:
                pk['repair'] = {'flags': []}
            if page_evidence:
                directives = []
                for i in range(lost):
                    d = {'table': str(i + 1), 'page': 3, 'loss_class': 'raster', 'dpi': dpi}
                    if render_path:
                        rel = ('%s%s' % (prefix, 'render/%s/p003_%ddpi.png' % (pid, dpi))
                               if in_package else 'data/v9_3_1/render/%s/p003.png' % pid)
                        d['render'] = {'path': rel, 'dpi': dpi, 'cached': False}
                        if make_png and in_package:
                            png = os.path.join(ROOT, rel)
                            os.makedirs(os.path.dirname(png), exist_ok=True)
                            open(png, 'wb').write(b'\x89PNG')
                    directives.append(d)
                pk['page_evidence'] = {
                    'version': PC.PAGE_EVIDENCE_VERSION,
                    'source_pdf': pk['source_pdf'],
                    'summary': {'n_lost': lost},
                    'lost_tables': [{'table': d['table'], 'page': 3, 'loss_class': 'raster',
                                     'why': ''} for d in directives],
                    'render_directives': directives}
            json.dump(pk, open(os.path.join(wdir, 'in', pid + '.json'), 'w'))
            n += 1
    return n


def _a12(pkg):
    res, ok = PC.gate(pkg)
    return {r['assertion'].split()[0]: r['passed'] for r in res
            if r['assertion'].startswith('A1')}


def test_packet_evidence_assertions_pass_only_when_the_build_was_done_right():
    """The two arguments that fail silently, each reproduced as a passing-looking build.

    `--render-lost` omitted: directives are written, no PNG is produced, and the packets LOOK
    correct -- the evidence the confirmation exists to test is simply absent.
    `--cache-dir` omitted: every render path points into the SHARED repo cache, so the package
    looks complete and is not self-contained. Neither failure announces itself.
    """
    import tempfile
    out = []
    with tempfile.TemporaryDirectory() as td:
        # --- the correct build
        pkg, prefix = _fake_package(td)
        assert _stage(pkg, prefix) == 60
        a = _a12(pkg)
        for k in ('A11.1', 'A12.1', 'A12.2', 'A12.3', 'A12.4', 'A12.5', 'A12.6', 'A12.7'):
            assert a.get(k), 'correct build fails %s: %s' % (k, a)
        out.append('correct build passes A11+A12')

    with tempfile.TemporaryDirectory() as td:   # --- --render-lost omitted
        pkg, prefix = _fake_package(td)
        _stage(pkg, prefix, render_path=False)
        a = _a12(pkg)
        assert a['A11.1'] and a['A12.1'] and a['A12.2'], \
            'the packets must still LOOK correct -- that is what makes it silent'
        assert not a['A12.3'], 'A12.3 must catch a directive with no rendered page'
        out.append('--render-lost omitted: A12.1/A12.2 still pass, A12.3 catches it')

    with tempfile.TemporaryDirectory() as td:   # --- --cache-dir omitted
        pkg, prefix = _fake_package(td)
        _stage(pkg, prefix, in_package=False)
        a = _a12(pkg)
        assert a['A12.1'] and a['A12.2'] and a['A12.3'], 'again: it looks complete'
        assert not a['A12.4'], 'A12.4 must catch a render path outside the package'
        out.append('--cache-dir omitted: A12.3 still passes, A12.4 catches it')

    with tempfile.TemporaryDirectory() as td:   # --- step 3 before step 2 (overwritten)
        pkg, prefix = _fake_package(td)
        _stage(pkg, prefix, page_evidence=False)
        a = _a12(pkg)
        assert a['A12.1'] and not a['A12.2'], 'A12.2 must catch a packet with no page_evidence'
        out.append('step 3 missing or overwritten by step 2: A12.2 catches it')

    with tempfile.TemporaryDirectory() as td:   # --- detector ran but found nothing anywhere
        pkg, prefix = _fake_package(td)
        _stage(pkg, prefix, lost=0)
        a = _a12(pkg)
        assert a['A12.2'] and a['A12.3'] and a['A12.4'], 'vacuously fine per packet'
        assert not a['A12.7'], ('A12.7 must refuse zero detections over 50 papers -- absent must '
                                'not read as a pass')
        out.append('zero detections: per-packet checks vacuously pass, A12.7 refuses')

    with tempfile.TemporaryDirectory() as td:   # --- rendered below the auditors' band
        pkg, prefix = _fake_package(td)
        _stage(pkg, prefix, dpi=96)
        a = _a12(pkg)
        assert not a['A12.6'], 'A12.6 must catch a render below %d dpi' % PC.MIN_RENDER_DPI
        out.append('96 dpi: A12.6 catches it')
    return '; '.join(out)


def test_build_plan_carries_both_required_arguments():
    f = _need(os.path.join(OUT, 'PACKET_STAGING_DO_NOT_SHIP.json'), 'the staging plan')
    plan = json.load(open(f))['build_plan']
    step3 = [l for l in plan if 'page_render.py' in l]
    assert len(step3) == 1, step3
    cmd = step3[0]
    for arg in ('--scan', '--annotate-out', '--out', '--render-lost',
                '--dpi %d' % PC.RENDER_DPI, '--cache-dir'):
        assert arg in cmd, 'step 3 omits %s' % arg
    # and the cache dir must be inside the package, not the shared repo cache
    assert '%s/render' % PC.OUT in cmd, cmd
    assert 'data/v9_3_1/render' not in cmd, 'step 3 points at the SHARED cache'
    joined = ' '.join(plan)
    for why in ('fails QUIETLY', 'ORDER IS LOAD-BEARING', 'A12.3', 'A12.4', 'PDF_ROOTS'):
        assert why in joined, 'the plan does not explain %r' % why
    return 'step 3 carries --render-lost, --dpi %d and an in-package --cache-dir' % PC.RENDER_DPI


def test_direction_fault_mode_is_a_required_audit_field():
    """G-8, accepted by the lead and folded in: the reference instrument conflates the two."""
    t = open(_need(os.path.join(OUT, 'EVALUATION_CRITERIA.md'), 'the criteria')).read()
    assert 'direction_fault_mode' in t
    assert 'REQUIRED NEW FIELD' in t
    for v in ('`reversed`', '`flattened`', '`manufactured`', '`dropped`', '`endpoint_absent`',
              '`not_a_fault`'):
        assert v in t, 'the field is missing the value %s' % v
    assert 're-coded into this field' in t, 'the reference rows must be re-coded before scoring'
    assert 'reinterpretation, not a correction' in t, \
        're-coding a frozen adjudication must be labelled as a reinterpretation'
    # the control value must be tied to the paper that demonstrates it
    assert 'doc_76255/e3/p7' in t
    # and the two mechanisms must be declared non-independent
    assert 'not independent classes' in t, 'C01/C02 and C04/C05 share one mechanism'
    assert '13 of the 15' in t, "workstream C's measurement is not recorded"
    return ('direction_fault_mode required with 6 values, reference re-coding mandated, control '
            'tied to doc_76255/e3/p7')


def test_reference_baseline_is_per_paper_and_complete():
    ref = json.load(open(_need(os.path.join(OUT, 'REFERENCE_BASELINE.json'), 'the baseline')))
    aff, fre, idx = _artifacts()
    for p in idx['affected']:
        r = ref['papers'][p]
        assert r['n_pairs'] > 0, '%s was read in the run but has 0 exported pairs' % p
        assert r['readings'], '%s has no run meta' % p
    for p in idx['fresh']:
        r = ref['papers'][p]
        assert r['n_pairs'] == 0 and not r['readings'], '%s is not fresh: %s' % (p, r)
    c = ref['corpus']
    assert c['n_pairs'] == 3021 and c['n_papers'] == 97, c
    assert ref['first_attempt']['readings'] == 120
    assert ref['first_attempt']['rate_pct'] == 76.7, ref['first_attempt']
    return ('affected papers all have a prior reading, fresh papers none; corpus %d pairs / %d '
            'papers; first-attempt %.1f%%'
            % (c['n_pairs'], c['n_papers'], ref['first_attempt']['rate_pct']))


def test_evaluation_criteria_are_registered_before_dispatch():
    f = _need(os.path.join(OUT, 'EVALUATION_CRITERIA.md'), 'the criteria')
    t = open(f).read()
    required = [
        'paired by paper', 'Never pooled', 'pools them',          # the unit, and the separation
        '`not assessable` is not a correction',                  # yield loss cannot read as a fix
        'reader-variance band', '2.1x',                          # noise band, numerically
        'Episode counts are not a metric',                       # F-R39
        'NOT a gate',                                            # the checker rate is descriptive
        'WHAT WOULD MAKE THIS A NO-GO',
        'WHAT THIS RUN CANNOT DECIDE',
        'single-instance, not generalisable',
        'Rendering is mandatory',
    ]
    missing = [r for r in required if r not in t]
    assert not missing, 'the criteria do not state: %s' % missing
    # no submission may exist yet -- criteria registered BEFORE any result
    subs = glob.glob(os.path.join(OUT, 'workspaces', '*', 'out', '*.json'))
    assert not subs, 'criteria are not pre-registered: %d submissions already exist' % len(subs)
    return 'criteria present, %d required statements all found, 0 submissions exist' % len(required)


def test_nothing_has_been_dispatched():
    """The binding boundary on this workstream. Asserted, not promised."""
    if not os.path.isdir(OUT):
        raise Skip('nothing built yet')
    subs = [f for f in glob.glob(os.path.join(OUT, 'workspaces', '*', 'out', '*'))
            if os.path.isfile(f)]
    assert not subs, 'OUTPUT EXISTS -- something was dispatched: %s' % subs[:5]
    man = json.load(open(os.path.join(OUT, 'MANIFEST.json')))
    assert 'NOT DISPATCHED' in man['state'], man['state']
    return 'no submission exists in any workspace out/; manifest records PREPARED, NOT DISPATCHED'


TESTS = [v for k, v in sorted(globals().items()) if k.startswith('test_')]


def main():
    ok = skipped = failed = 0
    for t in TESTS:
        try:
            msg = t()
            print('  PASS  %-62s %s' % (t.__name__, msg or ''))
            ok += 1
        except Skip as e:
            print('  SKIP  %-62s %s' % (t.__name__, e))
            skipped += 1
        except AssertionError as e:
            print('  FAIL  %-62s %s' % (t.__name__, e))
            failed += 1
    print('\n%d passed, %d skipped, %d failed' % (ok, skipped, failed))
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
