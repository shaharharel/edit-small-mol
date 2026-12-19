#!/usr/bin/env python3
"""Guards for the three FALSE-METRIC-REPORTING defects in the v9.3.1 scoring path (M-1/M-2/M-3).

ONE FAILURE MODE, THREE INSTANCES. Every defect pinned here is the same shape: **a stage that
cannot reach its input reports success instead of raising.** The project has paid for this shape
repeatedly -- a correction layer that swept 0 of 100 papers and exited 0 because the key was spelled
`doc_36854` while the loop built `doc_doc_36854.json`; an `answer_key()` that returned `{}` so a
metric read 0/3021 instead of 2,969/3,021; a verdict parser that returned None for three dialects
and silently dropped 72 of 240 readings.

  M-1  `load_cohort_rows` guarded the outcome join with `if O:`. A `cohort_glob` matching NOTHING
       therefore skipped the join entirely and the run still printed `joint_strict` 49/100 while
       `outcome_source` named a glob it never reached. A published figure computed from an input
       that was never read is an invalid evaluation, not an inconvenience.
  M-2  `load_outcome_flags` stripped only `__a.json` / `__b.json`. Pointed at the UN-BRIDGED run
       layout (`out/<doc_id>.json`) it returned 3,187 records every one keyed
       `doc_122084.json/e0/p0` -- the extension ON THE KEY -- 0 of them joinable, and reported
       success.
  M-3  The cohort cardinality check was opt-in (`--expect-papers`, default None) while the cohort
       shipped `SAMPLE.json` declaring `n: 100` RIGHT BESIDE the records, unread. A 50-paper
       cohort exported a plausible 1,476-row CSV.

EVERY GUARD HERE IS PROVED BY INJECTING THE FAULT IT CLAIMS TO CATCH -- an empty glob, a
`.json`-infixed key, a `doc_doc_` misspelling, a truncated cohort -- and asserting both that it
raises AND that the message names the cause. An assertion nobody has watched fail is decoration.

The last two tests are the counterweight: the guards must not move a published figure. `joint_strict`
is still the audited 49/100 and `joint_practical` 67/100 on the real cohort.

Run:  python tests/test_v9_3_1_scoring_guards.py
      pytest tests/test_v9_3_1_scoring_guards.py -v
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V931 = os.path.join(ROOT, 'experiments/covalentformer/v9_3_1')
SCORER = os.path.join(V931, 'score_all.py')
VALIDATION = os.path.join(ROOT, 'data/v9_final_validation')
REPR100 = os.path.join(ROOT, 'data/v9_repr100/workspaces/*/out/*__a.json')
RUN_COHORT = os.path.join(ROOT, 'data/v9_3_run_cohort/workspaces/*/out/*__a.json')
UNBRIDGED = os.path.join(ROOT, 'data/v9_3_run/workspaces/*/out/*.json')


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


S = _load('score_all', SCORER)

have_validation = pytest.mark.skipif(not os.path.isdir(VALIDATION),
                                     reason='validation cohort absent')
have_repr100 = pytest.mark.skipif(not glob.glob(REPR100), reason='v9_repr100 cohort absent')
have_unbridged = pytest.mark.skipif(not glob.glob(UNBRIDGED),
                                    reason='un-bridged v9_3_run layout absent')


def _fake_cohort(names, declared=None):
    """A cohort directory holding `names` as submissions, optionally DECLARING a paper count.

    The files are empty on purpose where only the cardinality is under test: the count is read
    from the filenames, and a fixture that cannot be confused with real data is a better fixture.
    """
    t = tempfile.mkdtemp(prefix='v931_guard_')
    out = os.path.join(t, 'workspaces', 'run', 'out')
    os.makedirs(out)
    for n in names:
        open(os.path.join(out, n), 'w').write('{}')
    if declared is not None:
        json.dump({'n': declared, 'records': []}, open(os.path.join(t, 'SAMPLE.json'), 'w'))
    return t, os.path.join(t, 'workspaces', '*', 'out', '*__a.json')


# ============================================================ M-1  the unreachable outcome source

@have_validation
def test_m1_injected_fault_an_empty_outcome_glob_raises_instead_of_scoring():
    """INJECTED FAULT: a `--cohort` glob pointing at a directory that does not exist.

    Before: 100 rows scored, `outcome_join=None`, `outcome_scored` True on 0/100, and
    `joint_strict` reported as 49/100 against a source the stage never read.
    """
    with pytest.raises(AssertionError) as ei:
        S.load_cohort_rows(VALIDATION, cohort_glob=os.path.join(ROOT, 'data/NOTHING_HERE/*__a.json'))
    msg = str(ei.value)
    assert 'reached 0 submissions' in msg, msg
    # the message must NAME the glob it tried and the directory it searched, or the failure is
    # mysterious rather than diagnosable
    assert 'data/NOTHING_HERE/*__a.json' in msg, msg
    assert "directory searched='%s'" % os.path.join(ROOT, 'data/NOTHING_HERE') in msg, msg
    assert 'exists=False' in msg, msg


@have_validation
def test_m1_injected_fault_a_reachable_directory_with_no_submissions_also_raises():
    """INJECTED FAULT: the directory EXISTS and is empty -- the subtler half of the same defect."""
    t = tempfile.mkdtemp(prefix='v931_guard_empty_')
    try:
        with pytest.raises(AssertionError) as ei:
            S.load_cohort_rows(VALIDATION, cohort_glob=os.path.join(t, '*__a.json'))
        assert 'exists=True' in str(ei.value), str(ei.value)
    finally:
        shutil.rmtree(t, ignore_errors=True)


@have_validation
def test_m1_injected_fault_an_outcome_csv_that_yields_no_pair_raises():
    """INJECTED FAULT: a header-only export CSV. A named source that reaches nothing is broken."""
    t = tempfile.mkdtemp(prefix='v931_guard_csv_')
    try:
        p = os.path.join(t, 'pairs.csv')
        open(p, 'w').write('pair_uid,n_outcomes,endpoints,outcome_unit_suspect,'
                           'outcome_value_suspect\n')
        with pytest.raises(AssertionError) as ei:
            S.load_cohort_rows(VALIDATION, outcome_csv=p)
        assert 'broken input' in str(ei.value), str(ei.value)
    finally:
        shutil.rmtree(t, ignore_errors=True)


@have_validation
def test_m1_absence_is_a_request_and_is_MARKED_in_the_output():
    """The legitimate mode survives, but it must be ASKED FOR and it must say so in the output."""
    rows, ctx = S.load_cohort_rows(VALIDATION, outcomes_not_measured=True)
    assert len(rows) == 100
    assert ctx['outcomes_not_measured'] is True
    assert 'NOT MEASURED' in ctx['outcome_source']
    block = S._outcome_block(rows, ctx)
    assert block['measured'] is False
    assert block['outcomes_not_measured'] is True
    assert 'NOT MEASURED' in block['source']
    res = S.score_rows(rows, ctx, n_boot=1)
    # the outcome TIER carries its measured-ness beside its value, so a tier that is 0 because
    # nothing was read cannot be misread as a tier that is genuinely 0
    assert res['joint']['outcome_tier_measured'] is False
    assert 'NOT MEASURED' in res['joint']['outcome_tier_source']


@have_validation
def test_m1_absence_cannot_be_requested_together_with_a_source():
    """`outcomes_not_measured` is a statement about the run, never a fallback for a failed load."""
    with pytest.raises(AssertionError) as ei:
        S.load_cohort_rows(VALIDATION, cohort_glob=REPR100, outcomes_not_measured=True)
    assert 'name a source or disclaim one, not both' in str(ei.value)


# ================================================================= M-2  the key that joins nothing

@have_unbridged
def test_m2_injected_fault_the_unbridged_run_layout_raises_and_names_the_key():
    """INJECTED FAULT: the real, un-bridged run layout (`out/<doc_id>.json`).

    Before: 3,187 records, every key `doc_122084.json/e0/p0`, 0 joinable, returned as success.
    """
    with pytest.raises(AssertionError) as ei:
        S.load_outcome_flags(UNBRIDGED)
    msg = str(ei.value)
    assert 'MALFORMED pair_uid' in msg, msg
    assert '.json/e' in msg, msg                       # the offending key itself is quoted
    assert 'collect_run_cohort.py' in msg, msg         # and the bridge that fixes it is named


def test_m2_the_key_shape_is_checked_where_the_key_is_BUILT():
    """The guard belongs in the function, not in a downstream join: a join only notices when a
    validation sample happens to be in play."""
    src = open(SCORER, encoding='utf-8').read()
    assert 'PAIR_UID_RE' in src and 'fullmatch(uid)' in src
    assert src.index('PAIR_UID_RE.fullmatch') < src.index('def load_outcome_flags_from_csv')


@have_validation
@have_repr100
def test_m2_injected_fault_a_zero_join_names_a_key_from_EACH_side():
    """INJECTED FAULT: `doc_doc_` -- the exact misspelling that swept 0 of 100 papers and exited 0.

    The keys are WELL FORMED, so the shape guard cannot see them; only the join can. A 0/N join
    against a non-empty right side must say which two spellings failed to meet.
    """
    src = sorted(glob.glob(REPR100))[:3]
    t = tempfile.mkdtemp(prefix='v931_guard_doc_doc_')
    try:
        out = os.path.join(t, 'workspaces', 'run', 'out')
        os.makedirs(out)
        for f in src:
            shutil.copy2(f, os.path.join(out, 'doc_' + os.path.basename(f)))
        with pytest.raises(AssertionError) as ei:
            S.load_cohort_rows(VALIDATION, cohort_glob=os.path.join(t, 'workspaces/*/out/*__a.json'))
        msg = str(ei.value)
        assert 'key SHAPE mismatch' in msg, msg
        assert 'left example=' in msg and 'right example=' in msg, msg
        assert 'doc_doc_' in msg, msg
    finally:
        shutil.rmtree(t, ignore_errors=True)


# ====================================================== M-3  the declared count nobody was reading

def test_m3_injected_fault_a_truncated_cohort_is_refused_against_its_OWN_declaration():
    """INJECTED FAULT: 50 submissions beside a `SAMPLE.json` that declares 100."""
    names = ['doc_%06d__a.json' % i for i in range(50)]
    t, pat = _fake_cohort(names, declared=100)
    try:
        with pytest.raises(AssertionError) as ei:
            S.require_declared_cohort_size(pat)
        msg = str(ei.value)
        assert 'reaches 50 paper(s)' in msg, msg
        assert 'declares 100' in msg, msg
        assert 'SAMPLE.json' in msg, msg
    finally:
        shutil.rmtree(t, ignore_errors=True)


@have_validation
def test_m3_injected_fault_the_loader_itself_refuses_the_truncated_cohort():
    """The check is wired into `load_cohort_rows`, before anything is measured -- not only into a
    CLI flag somebody has to remember to pass."""
    names = ['doc_%06d__a.json' % i for i in range(50)]
    t, pat = _fake_cohort(names, declared=100)
    try:
        with pytest.raises(AssertionError) as ei:
            S.load_cohort_rows(VALIDATION, cohort_glob=pat)
        assert 'reaches 50 paper(s)' in str(ei.value)
    finally:
        shutil.rmtree(t, ignore_errors=True)


def test_m3_an_explicit_expect_papers_overrides_the_declaration_and_still_fires():
    names = ['doc_%06d__a.json' % i for i in range(50)]
    t, pat = _fake_cohort(names, declared=50)
    try:
        assert S.require_declared_cohort_size(pat)['asserted'] is True      # declaration agrees
        with pytest.raises(AssertionError) as ei:
            S.require_declared_cohort_size(pat, expect_papers=100)
        assert '--expect-papers' in str(ei.value)
    finally:
        shutil.rmtree(t, ignore_errors=True)


def test_m3_an_undeclared_cohort_reports_UNCHECKED_rather_than_passing():
    """Absence of a declaration is reported as unchecked. It is never recorded as a pass."""
    names = ['doc_%06d__a.json' % i for i in range(7)]
    t, pat = _fake_cohort(names, declared=None)
    try:
        card = S.require_declared_cohort_size(pat)
        assert card['asserted'] is False
        assert card['n_declared'] is None and card['declared_by'] is None
        assert 'UNCHECKED' in card['why_not_asserted']
    finally:
        shutil.rmtree(t, ignore_errors=True)


def test_m3_the_declaration_is_read_from_the_cohort_root_not_guessed():
    names = ['doc_%06d__a.json' % i for i in range(100)]
    t, pat = _fake_cohort(names, declared=100)
    try:
        n, src = S.declared_cohort_size(pat)
        assert n == 100 and src == os.path.join(t, 'SAMPLE.json')
        assert S.require_declared_cohort_size(pat)['asserted_against'] == src
    finally:
        shutil.rmtree(t, ignore_errors=True)


@have_validation
def test_m3_injected_fault_the_CLI_exits_non_zero_on_a_declared_mismatch():
    """INJECTED FAULT: the same truncated cohort, through `score_all.py` as a user runs it.

    The exporter's and the collector's own guards are out of this file's scope; this one pins the
    stage that PUBLISHES the metric.
    """
    names = ['doc_%06d__a.json' % i for i in range(50)]
    t, pat = _fake_cohort(names, declared=100)
    try:
        p = subprocess.run([sys.executable, SCORER, '--validation', VALIDATION,
                            '--cohort', pat, '--boot', '1', '--no-corrections'],
                           capture_output=True, text=True, cwd=ROOT)
        assert p.returncode != 0, 'a 50-paper cohort declaring 100 was scored silently'
        assert 'INTEGRITY' in (p.stdout + p.stderr)
        assert 'declares 100' in (p.stdout + p.stderr)
    finally:
        shutil.rmtree(t, ignore_errors=True)


@have_validation
@have_repr100
def test_m3_the_real_cohort_is_asserted_by_DEFAULT_with_no_flag_at_all():
    card = S.require_declared_cohort_size(REPR100)
    assert card['asserted'] is True and card['n_papers_found'] == card['n_declared'] == 100
    assert card['declared_by'].endswith('data/v9_repr100/SAMPLE.json')


# ====================================================== the counterweight: no figure may move

@have_validation
@have_repr100
def test_the_guards_do_not_move_the_published_figures():
    """`joint_strict` is the audited 49/100 and `joint_practical` 67/100, before and after.

    A guard that changes a figure is a FINDING, not a fix; this test is where that would surface.
    """
    rows, ctx = S.load_cohort_rows(VALIDATION, cohort_glob=REPR100)
    assert len(rows) == 100
    assert sum(1 for r in rows if r['joint_strict']) == 49
    assert sum(1 for r in rows if r['joint_practical']) == 67
    assert sum(1 for r in rows if r['outcome_scored']) == 100
    assert ctx['outcome_join']['n_joined'] == 100
    assert ctx['outcomes_not_measured'] is False
    assert ctx['cohort_cardinality']['asserted'] is True


@have_validation
def test_the_absence_mode_does_not_move_them_either():
    """The outcome tier collapses when outcomes are not measured -- the other figures do not."""
    rows, _ = S.load_cohort_rows(VALIDATION, outcomes_not_measured=True)
    assert sum(1 for r in rows if r['joint_strict']) == 49
    assert sum(1 for r in rows if r['joint_practical']) == 67
    assert sum(1 for r in rows if r['outcome_scored']) == 0


def test_the_frozen_v9_3_directory_was_not_touched_by_these_fixes():
    """M-3 was fixed in `score_all.py`, the stage that publishes the metric, precisely so the
    FROZEN `experiments/covalentformer/v9_3/` could stay byte-identical."""
    out = subprocess.run(['git', 'status', '--porcelain', 'experiments/covalentformer/v9_3'],
                         cwd=ROOT, capture_output=True, text=True).stdout
    changed = [l for l in out.splitlines() if l.strip() and not l.endswith('.pyc')]
    assert not changed, 'the frozen v9_3 directory has been modified:\n%s' % '\n'.join(changed)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
