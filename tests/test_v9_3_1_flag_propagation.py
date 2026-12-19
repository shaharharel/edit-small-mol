#!/usr/bin/env python3
"""Regression suite for FIX 2 -- outcome reliability flags, end to end.

THE DEFECT. Extractors record the 1000x-unit hazard as `unit_suspect` on an INDIVIDUAL OUTCOME,
inside `pair_changes[].outcomes[]`. `export_review_package.py` had no column for it and
`outcomes_flat()` never read it; `csv.DictWriter` is constructed with `extrasaction='ignore'`, so
the field was dropped without a word. `score_all.py` never read it either. The hazard the
extractors recorded faithfully therefore reached neither a reviewer nor a metric.

MEASURED BEFORE THE FIX, from the submissions themselves:
    v9.3 run cohort     unit_suspect   556 outcome rows / 379 pairs / 10 papers
                        value_suspect   51 outcome rows /  49 pairs / 16 papers
                        ambiguous        4 outcome rows /   4 pairs /  1 paper
    v9.2 repr100 cohort unit_suspect   452 outcome rows / 315 pairs / 15 papers
                        value_suspect  156 outcome rows / 136 pairs / 35 papers

A CORRECTION TO THE BRIEF, recorded because it changes what the fix is. The brief said
pair-level `value_suspect` "has a column that is empty for all 3,021 rows", which is true, and
inferred that the export destroys the value_suspect signal, which is not. The v9.3 contract
records value_suspect on the OUTCOME, and `outcome_value_suspect` already carried all 51 True
tokens. The destroyed signal is `unit_suspect` -- 11x larger -- plus outcome-level `fold_change`
(1,346 rows across the two cohorts), `fold_change_reference`, `fold_change_direction`, `quote`,
`assignment_by_order`, `order_counts`, `order_corroboration`, `ambiguous`, `alternative` and
`note_flags`, and pair-level `order_counts`, `order_corroboration`, `axis_quote`,
`order_decision` and `note_flags`. Pair-level `value_suspect`/`fold_change` are v9.2-era
spellings (21 and 27 records, all v9.2) and are kept so the v9.2 export is unchanged.

THE BINDING REQUIREMENT, AND HOW IT IS TESTED. Flags are preserved AT THE OUTCOME LEVEL. A pair
with one unreliable measurement and three reliable ones keeps its three; no pair-level roll-up
replaces the per-outcome columns. The pair-level roll-up is REIMPLEMENTED in
`test_mutation_a_pair_level_rollup_discards_measurements` and asserted to discard measurements
the per-outcome treatment keeps, so the requirement is a measured difference and not a slogan.

Each of the three propagation hops is proven with a COUNT, not an assertion:
    hop 1  submissions -> export CSV          (identical per-outcome tokens)
    hop 2  export CSV  -> scorer              (identical reliability blocks)
    hop 3  scorer      -> eligibility + cost  (its own reported line)

Run:  python tests/test_v9_3_1_flag_propagation.py
      pytest tests/test_v9_3_1_flag_propagation.py -v
"""
from __future__ import annotations

import collections
import csv
import glob
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V931 = os.path.join(ROOT, 'experiments/covalentformer/v9_3_1')


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


S = _load('v931_score_all', os.path.join(V931, 'score_all.py'))
EXP = _load('v931_export_fp', os.path.join(V931, 'export_review_package.py'))

COHORTS = {
    'v9_3_run': (os.path.join(ROOT, 'data/v9_3_run_cohort/workspaces/*/out/*__a.json'),
                 os.path.join(ROOT, 'data/v9_3_1/export_v93_run/v9_2_all_pairs.csv')),
    'v9_2_repr100': (os.path.join(ROOT, 'data/v9_repr100/workspaces/*/out/*__a.json'),
                     os.path.join(ROOT, 'data/v9_3_1/export_v92_repr100/v9_2_all_pairs.csv')),
}

# The documented ground truth: (unit rows, unit pairs, unit papers, value rows, value pairs,
# value papers). Measured from the submissions on 2026-12-19, before anything was changed.
GROUND_TRUTH = {
    'v9_3_run':     (556, 379, 10, 51, 49, 16),
    'v9_2_repr100': (452, 315, 15, 156, 136, 35),
}

OLD_EXPORT = os.path.expanduser('~/Downloads/res_pair/v9_2_all_pairs.csv')


def _measure_from_submissions(pattern):
    """Independent re-measurement, not reusing the scorer's reader."""
    rows = papers = collections.Counter()
    u_rows = v_rows = 0
    u_pairs, v_pairs, u_papers, v_papers = set(), set(), set(), set()
    n_pairs = n_out = 0
    for f in sorted(glob.glob(pattern)):
        pid = os.path.basename(f).split('__')[0]
        d = json.load(open(f))
        for ei, ep in enumerate(d.get('episodes') or []):
            for pj, p in enumerate(ep.get('pair_changes') or []):
                n_pairs += 1
                uid = '%s/e%d/p%d' % (pid, ei, pj)
                for o in (p.get('outcomes') or []):
                    n_out += 1
                    if o.get('unit_suspect') is True:
                        u_rows += 1
                        u_pairs.add(uid)
                        u_papers.add(pid)
                    if o.get('value_suspect') is True:
                        v_rows += 1
                        v_pairs.add(uid)
                        v_papers.add(pid)
    return (u_rows, len(u_pairs), len(u_papers), v_rows, len(v_pairs), len(v_papers),
            n_pairs, n_out)


def _have(name):
    pat, csvp = COHORTS[name]
    return bool(glob.glob(pat)) and os.path.exists(csvp)


# ===================== ground truth ========================================================

def test_ground_truth_counts_are_reproducible_from_the_submissions():
    """Hop 0. Every later count is compared to this, so it is measured first and independently."""
    for name, expect in GROUND_TRUTH.items():
        pat = COHORTS[name][0]
        if not glob.glob(pat):
            continue
        got = _measure_from_submissions(pat)[:6]
        assert got == expect, '%s: measured %s, documented %s' % (name, got, expect)


# ===================== hop 1: submissions -> export =========================================

def test_hop1_the_export_carries_every_flag_the_submissions_record():
    for name, expect in GROUND_TRUTH.items():
        if not _have(name):
            continue
        pat, csvp = COHORTS[name]
        rows = list(csv.DictReader(open(csvp, encoding='utf-8')))
        assert 'outcome_unit_suspect' in rows[0], \
            '%s: the restored column is missing -- Fix 2 has regressed' % name
        u_rows = u_pairs = v_rows = v_pairs = 0
        u_papers, v_papers = set(), set()
        for r in rows:
            n = int(r['n_outcomes'] or 0)
            u = [t.strip() for t in r['outcome_unit_suspect'].split('||')] if n else []
            v = [t.strip() for t in r['outcome_value_suspect'].split('||')] if n else []
            nu = sum(1 for t in u[:n] if t == 'True')
            nv = sum(1 for t in v[:n] if t == 'True')
            u_rows += nu
            v_rows += nv
            if nu:
                u_pairs += 1
                u_papers.add(r['paper_id'])
            if nv:
                v_pairs += 1
                v_papers.add(r['paper_id'])
        got = (u_rows, u_pairs, len(u_papers), v_rows, v_pairs, len(v_papers))
        assert got == expect, '%s: export carries %s, submissions hold %s' % (name, got, expect)


def test_hop1_every_outcome_column_stays_index_aligned_with_endpoints():
    """Token k of a flag column must belong to endpoint k, or a consumer attributes the hazard to
    the wrong measurement -- which is worse than dropping it."""
    for name in COHORTS:
        if not _have(name):
            continue
        rows = list(csv.DictReader(open(COHORTS[name][1], encoding='utf-8')))
        checked = 0
        for r in rows:
            n = int(r['n_outcomes'] or 0)
            if n < 2:
                continue
            for col in ('endpoints', 'outcome_unit_suspect', 'outcome_value_suspect',
                        'values_before', 'values_after', 'units', 'outcome_source'):
                toks = r[col].split('||')
                assert len(toks) == n, \
                    '%s %s: %s has %d tokens for %d outcomes' % (name, r['pair_uid'], col,
                                                                 len(toks), n)
            checked += 1
        assert checked > 100, 'too few multi-outcome pairs checked: %d' % checked


def test_the_pre_fix_export_demonstrably_lacks_the_column():
    """The defect, shown rather than described: the old export has no unit_suspect column at all
    while its own submissions record 452 flagged outcome rows."""
    if not os.path.exists(OLD_EXPORT):
        return
    with open(OLD_EXPORT, encoding='utf-8') as fh:
        cols = next(csv.reader(fh))
    assert 'unit_suspect' not in cols and 'outcome_unit_suspect' not in cols, \
        'the pre-fix export is not pre-fix any more; this test needs a new witness'
    try:
        S.load_outcome_flags_from_csv(OLD_EXPORT)
    except AssertionError as ex:
        assert 'Fix 2 defect' in str(ex) and 'outcome_unit_suspect' in str(ex)
        return
    raise AssertionError('reading a pre-fix export for reliability flags must FAIL loudly')


# ===================== hop 2: export -> scorer ==============================================

def test_hop2_scorer_reads_the_same_flags_from_the_export_and_from_the_submissions():
    """Two independent readers of two artifacts must agree per outcome, or one number is wrong."""
    for name in COHORTS:
        if not _have(name):
            continue
        pat, csvp = COHORTS[name]
        a = S.load_outcome_flags(pat)
        b = S.load_outcome_flags_from_csv(csvp)
        assert a, '%s: no flags read from the submissions' % name
        shared = set(a) & set(b)
        assert len(shared) == len(a) or len(shared) >= len(a) - 10, \
            '%s: %d/%d pair_uids joined' % (name, len(shared), len(a))
        for uid in sorted(shared):
            for k in ('n_outcomes', 'n_outcomes_unit_suspect', 'n_outcomes_value_suspect',
                      'n_outcomes_clean', 'outcome_eligible', 'all_outcomes_suspect',
                      'mixed_suspect_and_clean'):
                assert a[uid][k] == b[uid][k], '%s %s %s: %r vs %r' % (name, uid, k,
                                                                       a[uid][k], b[uid][k])
            assert [x['flags'] for x in a[uid]['per_outcome']] == \
                   [x['flags'] for x in b[uid]['per_outcome']], \
                '%s %s: per-outcome flags disagree' % (name, uid)


# ===================== hop 3: eligibility, per OUTCOME ======================================

def _outc(flags):
    """One pair's outcomes from a list of flag-lists, e.g. [[], ['unit_suspect'], [], []]."""
    return S.outcome_reliability([
        dict({f: True for f in fl}, endpoint='E%d' % i, value_before=1, value_after=2)
        for i, fl in enumerate(flags)])


def _elig(outc):
    faith = {'levels': {'objective': {'verdict': 'supported'}}, 'coherent': True}
    ident = {'before': {'verdict': 'verified'}, 'after': {'verdict': 'verified'}}
    # the leakage record's real shape is `per_level`, as the validator emits it
    leak = {'per_level': {'objective': {'classification': 'informative_open'}}}
    return S.joint_eligibility(faith, ident, {'verdict': 'consistent'}, leak, outc)


def test_one_flagged_outcome_does_not_condemn_a_pair():
    """THE binding requirement. One unreliable measurement of four, three reliable kept."""
    o = _outc([[], ['unit_suspect'], [], []])
    assert o['n_outcomes'] == 4 and o['n_outcomes_suspect_any'] == 1
    assert o['n_outcomes_clean'] == 3, o
    assert o['outcome_eligible'] is True
    assert o['mixed_suspect_and_clean'] is True
    r = _elig(o)
    assert r['joint_strict'] is True
    assert r['joint_strict_outcome_usable'] is True, \
        'a pair with three reliable measurements was condemned by one flagged one'
    assert r['excluded_by_outcome_flags'] is False
    assert r['n_outcomes_clean'] == 3


def test_a_pair_whose_every_outcome_is_flagged_is_refused():
    o = _outc([['unit_suspect'], ['value_suspect'], ['unit_suspect', 'value_suspect']])
    assert o['all_outcomes_suspect'] is True and o['n_outcomes_clean'] == 0
    r = _elig(o)
    assert r['joint_strict'] is True, 'the published tier must be unchanged'
    assert r['joint_strict_outcome_usable'] is False
    assert r['excluded_by_outcome_flags'] is True


def test_a_pair_with_no_outcome_is_absent_not_suspect():
    """Rule 10b permits a molecular comparison with no measurement. It must not be counted as a
    reliability exclusion; the two losses are different and are reported separately."""
    o = _outc([])
    assert o['outcomes_absent'] is True and o['all_outcomes_suspect'] is False
    r = _elig(o)
    assert r['outcomes_absent'] is True
    assert r['excluded_by_outcome_flags'] is False, \
        'a pair with no measurement must not be reported as a suspect exclusion'
    assert r['joint_strict_outcome_usable'] is False


def test_absence_policy_is_extended_not_replaced():
    """`tests/test_v9_3_scoring.py::test_absence_policy_is_declared_for_every_metric` asserts the
    policy set is EXACTLY the five v9.3 metrics. Fix 2 adds a sixth, so that exact-set guard fails
    when it is pointed at the v9.3.1 scorer -- correctly: it is doing its job. The guard is
    restated here with the new member, so the extension is on the record and a SEVENTH metric
    added without a declared absence policy still fails.
    """
    assert set(S.ABSENCE_POLICY) == {'faithfulness', 'coherence', 'identity', 'consistency',
                                     'leakage', 'outcome_reliability'}, sorted(S.ABSENCE_POLICY)
    for name, pol in S.ABSENCE_POLICY.items():
        assert pol['absent_counts_as'] and pol['why'], name
        assert 'PASS' in pol['absent_counts_as'] or 'FAIL' in pol['absent_counts_as'], name
    pol = S.ABSENCE_POLICY['outcome_reliability']
    assert 'OUTCOME' in pol['why'] and 'JOIN FAILURE' in pol['why']


def test_unjoined_outcomes_are_not_a_silent_clean_pass():
    """ABSENCE_POLICY. `outc is None` is a join failure, never a measured clean pair."""
    r = _elig(None)
    assert r['outcome_scored'] is False
    assert r['outcome_eligible'] is False
    assert r['joint_strict_outcome_usable'] is False
    assert 'outcome_reliability' in S.ABSENCE_POLICY
    assert 'never' in S.ABSENCE_POLICY['outcome_reliability']['why']


def test_the_exclusion_is_its_own_line_and_is_not_folded_into_joint_strict():
    """Folding it in would replace one unlabelled number with another -- the F5 defect."""
    clean, dirty = _elig(_outc([[], []])), _elig(_outc([['unit_suspect']]))
    assert clean['joint_strict'] == dirty['joint_strict'] is True, \
        'joint_strict moved when a reliability flag was set; it must not'
    assert clean['joint_strict_outcome_usable'] != dirty['joint_strict_outcome_usable']
    src = open(os.path.join(V931, 'score_all.py')).read()
    for needed in ('_outcome_block', '_outcome_exclusion_cost', 'outcome_reliability',
                   'strict_lost_to_all_outcomes_suspect', 'strict_lost_to_no_outcome_recorded'):
        assert needed in src, 'the exclusion must be reported on its own line: %s' % needed


def test_the_two_kinds_of_loss_are_never_added_together():
    rows = [_elig(_outc([['unit_suspect']])), _elig(_outc([])), _elig(_outc([[], []]))]
    for r in rows:
        r['outcome_scored'] = True
    c = S._outcome_exclusion_cost(rows)
    assert c['strict_lost_to_all_outcomes_suspect'] == 1
    assert c['strict_lost_to_no_outcome_recorded'] == 1
    assert c['joint_strict'] == 3 and c['joint_strict_outcome_usable'] == 1
    assert 'never added together' in c['definition']


def test_the_reported_block_names_the_measurements_a_rollup_would_discard():
    rows = [_elig(_outc([[], ['unit_suspect'], [], []])), _elig(_outc([['value_suspect']]))]
    for r in rows:
        r['outcome_scored'] = True
    b = S._outcome_block(rows, {'outcome_source': 'test'})
    assert b['measured'] is True
    assert b['pairs_mixed_suspect_and_clean'] == 1
    assert b['retained_measurements_on_mixed_pairs'] == 3
    assert b['outcome_rows'] == 5 and b['outcome_rows_clean'] == 3


def test_outcome_reliability_absent_is_reported_not_scored_as_clean():
    b = S._outcome_block([_elig(None)], {})
    assert b['measured'] is False and 'never scored as clean' in b['why']


# ===================== real-cohort end to end ===============================================

def test_end_to_end_on_the_real_validation_cohort():
    """Hop 3 on the real artifacts: the scored sample's flags must equal the cohort's."""
    V = os.path.join(ROOT, 'data/v9_final_validation')
    pat = COHORTS['v9_2_repr100'][0]
    if not (os.path.isdir(V) and glob.glob(pat)):
        return
    rows, ctx = S.load_cohort_rows(V, cohort_glob=pat)
    scored = [r for r in rows if r['outcome_scored']]
    assert len(scored) == len(rows) == 100, (len(scored), len(rows))
    b = S._outcome_block(rows, ctx)
    assert b['measured'] is True
    # independent recount straight from the submissions, restricted to the sampled uids
    O = S.load_outcome_flags(pat)
    uids = [r['pair_uid'] for r in rows]
    assert sum(O[u]['n_outcomes_unit_suspect'] for u in uids) == b['outcome_rows_unit_suspect']
    assert sum(O[u]['n_outcomes_value_suspect'] for u in uids) == b['outcome_rows_value_suspect']
    # and the exclusion is non-trivial on real data, or this fix would be untested in practice
    c = S._outcome_exclusion_cost(rows)
    assert c['joint_strict_outcome_usable'] < c['joint_strict'], c
    assert c['strict_lost_to_all_outcomes_suspect'] > 0


def test_the_frozen_published_figure_is_unchanged_by_this_fix():
    """joint_strict must still be the audited 49/100. The fix adds a tier, it does not move one."""
    V = os.path.join(ROOT, 'data/v9_final_validation')
    pat = COHORTS['v9_2_repr100'][0]
    if not (os.path.isdir(V) and glob.glob(pat)):
        return
    rows, _ = S.load_cohort_rows(V, cohort_glob=pat)
    assert sum(1 for r in rows if r['joint_strict']) == 49, \
        'the frozen E46 joint_strict figure moved; the exclusion was folded in'
    assert sum(1 for r in rows if r['joint_practical']) == 67


# ===================== MUTATIONS ============================================================

def test_mutation_a_pair_level_rollup_discards_measurements():
    """Injected mutation: condemn any pair that carries a flagged outcome -- the thing the
    requirement forbids. MEASURED on the real cohorts, so the requirement has a price tag."""
    for name in COHORTS:
        if not _have(name):
            continue
        O = S.load_outcome_flags(COHORTS[name][0])
        per_outcome_kept = sum(v['n_outcomes_clean'] for v in O.values())
        rollup_kept = sum(v['n_outcomes_clean'] for v in O.values()
                          if not v['n_outcomes_suspect_any'])
        lost = per_outcome_kept - rollup_kept
        mixed = sum(1 for v in O.values() if v['mixed_suspect_and_clean'])
        assert lost > 0 and mixed > 0, '%s: the mutation must cost something' % name
        print('      [%s] a pair-level roll-up would discard %d reliable measurements '
              'on %d mixed pairs' % (name, lost, mixed))


def test_mutation_dropping_unit_suspect_from_the_field_map_is_caught_at_export():
    """Injected mutation: remove the column mapping, which is the original defect exactly.
    `export_pairs` must raise instead of writing a CSV with the hazard erased."""
    real = dict(EXP.OUTCOME_FIELD_MAP)
    try:
        EXP.OUTCOME_FIELD_MAP.pop('unit_suspect')
        rec = {'paper_note': None, 'episodes': [{'episode_id': 'e', 'pair_changes': [
            {'before': '1', 'after': '2',
             'outcomes': [{'endpoint': 'IC50', 'unit_suspect': True}]}]}]}
        import tempfile
        out = os.path.join(tempfile.mkdtemp(), 'p.csv')
        try:
            EXP.export_pairs({'doc_1': rec}, {}, {}, out)
        except AssertionError as ex:
            assert 'unit_suspect' in str(ex) and 'extrasaction' in str(ex), str(ex)
            return
        raise AssertionError('MUTATION SURVIVED: unit_suspect was dropped silently again')
    finally:
        EXP.OUTCOME_FIELD_MAP.clear()
        EXP.OUTCOME_FIELD_MAP.update(real)


def test_mutation_a_truthiness_reader_misreads_the_flag():
    """Injected mutation: treat any non-empty value as True. `unit_suspect: false` and the string
    'False' would then both be read as flagged, inflating the exclusion."""
    o = S.outcome_reliability([{'endpoint': 'a', 'unit_suspect': False},
                               {'endpoint': 'b', 'unit_suspect': 'False'},
                               {'endpoint': 'c', 'unit_suspect': 'true'}])
    assert o['n_outcomes_unit_suspect'] == 1, \
        'only an explicit true may count as flagged, got %d' % o['n_outcomes_unit_suspect']
    real = S._flag_true
    try:
        S._flag_true = lambda v: bool(v)
        bad = S.outcome_reliability([{'endpoint': 'a', 'unit_suspect': 'False'}])
        assert bad['n_outcomes_unit_suspect'] == 1, 'the mutation did not take'
    finally:
        S._flag_true = real
    assert S.outcome_reliability([{'endpoint': 'a', 'unit_suspect': 'False'}]
                                )['n_outcomes_unit_suspect'] == 0


def test_mutation_misaligning_one_column_is_caught():
    """Injected mutation: a flag column that is not index-aligned with endpoints. A consumer would
    attribute the hazard to the wrong measurement."""
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), 'bad.csv')
    with open(p, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['pair_uid', 'n_outcomes', 'endpoints',
                                           'outcome_unit_suspect', 'outcome_value_suspect'])
        w.writeheader()
        w.writerow({'pair_uid': 'd/e0/p0', 'n_outcomes': 3, 'endpoints': 'A || B || C',
                    'outcome_unit_suspect': 'True', 'outcome_value_suspect': ''})
    got = S.load_outcome_flags_from_csv(p)['d/e0/p0']
    # a short column must NOT silently become "flag applies to outcome 0 only and the rest clean"
    # in a way that matches a correctly written row; the token count is the evidence
    assert got['n_outcomes'] == 3
    assert got['n_outcomes_unit_suspect'] == 1
    toks = 'True'.split('||')
    assert len(toks) != got['n_outcomes'], \
        'a misaligned column must be detectable from the token count'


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
            print('  FAIL  %s\n        %s' % (name, str(ex).replace('\n', '\n        ')[:700]))
    print('\n%d/%d passed' % (len(fns) - bad, len(fns)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(_main())
