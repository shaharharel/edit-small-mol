#!/usr/bin/env python3
"""Workstream: DATA INTEGRITY AND REPRODUCIBILITY of the v9.3.1 release candidate.

Every assertion in this file corresponds to a defect that actually shipped, and every
assertion is PROVED to fire by injecting the corresponding fault in the same test or in
the test immediately below it. A guard whose only evidence is a corpus that happens to
satisfy it is not proven.

THE GOVERNING PRINCIPLE
    Silent partial processing must be impossible.
      * A stage that cannot reach its input RAISES.
      * A sweep that reaches 0 RAISES.
      * A zero denominator RAISES.
      * ABSENT MUST NEVER BECOME A PASS.

THE DEFECTS THIS FILE PINS (all measured, none hypothetical)
  D1  A dispatch ledger keyed `(workspace, paper_id)` silently dropped one of two
      assignments drawn for the same paper in the same workspace. MEASURED on
      data/v9_3_run: 122 assignments collapse to 120. Every count assertion passed.
  D2  `answer_key()` returned `{}` for a missing file; a metric then read 0/3021
      instead of 2,969/3,021 and was reported as a finding about the extraction.
  D3  A correction layer swept 0 of 100 papers and EXITED 0, because the key spells
      `doc_36854` while the loop built `'doc_%s.json' % doc` -> `doc_doc_36854.json`.
      An earlier run of the same layer swept 50 of 100 and reported success.
  D4  A case-folded label join merged `7l` and `7L` -- two different compounds in
      doc_16893 -- and exported one structure under both labels. Silent scientific
      corruption.
  D5  Five outcome fields were populated by extractors and silently absent from the
      exporter, dropped by `DictWriter(extrasaction='ignore')`.
  D6  `' || '` joins of empty tokens are TRUTHY and carry no observation. MEASURED:
      17,839 such cells in the shipped v9.3 run export.
  D7  A verdict parser returned None for three auditor dialects, silently excluding
      72 of 240 readings and inventing a coverage gap that did not exist.
  D8  A weighted rate kept empty strata in the denominator while dropping them from
      the numerator, producing 93.3% where the truth was 98.1%.

CORPUS SLICES NAMED BESIDE EVERY NUMBER
  RUN        data/v9_3_run                  -- 22 workspaces, 122 assignments, 120 submissions
  COHORT     data/v9_3_run_cohort           -- 100 primary readings (50 fresh + 50 existing)
  DUP        data/v9_3_run_cohort_dup       -- 20 independent duplicate readings
  EXPORT     data/v9_3_1/export_v93_run_fix45 -- the export to CONSUME (3,021 pairs, 100 papers)
  STALE      data/v9_3_run_export           -- the PRE-Fix-4 export, reference only
  AUDIT200   data/v9_3_audit200             -- 240 readings over 200 unique pairs, 10 auditors

Run:  python3 -m pytest tests/test_v9_3_1_data_integrity.py -q
"""
from __future__ import annotations

import collections
import csv
import glob
import importlib.util
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V931 = os.path.join(ROOT, 'experiments/covalentformer/v9_3_1')
V93 = os.path.join(ROOT, 'experiments/covalentformer/v9_3')

RUN = os.path.join(ROOT, 'data/v9_3_run')
COHORT = os.path.join(ROOT, 'data/v9_3_run_cohort')
DUP = os.path.join(ROOT, 'data/v9_3_run_cohort_dup')
RUN_KEY = os.path.join(COHORT, 'ANSWER_KEY_DO_NOT_SHIP.json')
EXPORT = os.path.join(ROOT, 'data/v9_3_1/export_v93_run_fix45')
STALE_EXPORT = os.path.join(ROOT, 'data/v9_3_run_export')
#: The pre-Fix-4 reference export (REFERENCE ONLY, never consumed, never regenerated). It is
#: where F-1's 91 columns and F-2's 17,839 truthy-but-empty join cells are still MEASURABLE after
#: both findings were fixed in the consumable EXPORT -- so the two proofs below stay proofs on a
#: real artifact instead of becoming quoted history.
PREFIX4_EXPORT = os.path.join(ROOT, 'data/v9_3_1/export_v93_run')
AUDIT200 = os.path.join(ROOT, 'data/v9_3_audit200')
CONFIRM = os.path.join(ROOT, 'data/v9_3_1_confirm')


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


EXP = _load('v931_export_di', os.path.join(V931, 'export_review_package.py'))
#: THE SAME module object the exporter raises from. Loading integrity.py a second time under
#: another name would give a second IntegrityError class, and `except IntegrityError` would
#: then miss the exporter's own raises -- a guard that looks armed and is not.
IG = EXP.IG
AN = _load('v93_audit_normalise_di', os.path.join(V93, 'audit_normalise.py'))


def _raises(exc, fn, *a, **k):
    """Call fn and return the exception message. FAIL if it did not raise."""
    try:
        fn(*a, **k)
    except exc as e:
        return str(e)
    pytest.fail('%s did not raise %s -- the guard does not fire, so it is not proven'
                % (getattr(fn, '__name__', fn), exc.__name__))


# =========================================================================== measured constants
#: MEASURED from the named slice, re-derived by the tests below. Not targets.
M = {
    # RUN
    'assignments': 122, 'fresh': 50, 'existing': 50, 'duplicate_assignments': 22,
    'workspaces': 22,
    'collapsed_by_ws_pid_key': 120,          # D1: what the old dict produced
    'colliding_keys': [('x03', 'doc_99275'), ('x08', 'doc_57829')],
    'retired_not_independent': 2,
    # COHORT / DUP
    'primary': 100, 'dup': 20,
    # EXPORT
    'pairs': 3021, 'episodes': 625, 'papers': 100, 'papers_with_a_pair': 97,
    'zero_yield_papers': 3, 'pairs_both_smiles': 2969,
    'enumeration_violations_in_stale_export': 914,
    'contract_explicit': 1197, 'contract_enumerated': 1824,
    'empty_join_cells': 17839,            # F-2: truthy, zero observations (pre-Fix-4 export)
    'true_unit_flagged_pairs': 379,       # n_outcomes_unit_suspect > 0; 556 outcomes, 10 papers
    # AUDIT200
    'readings': 240, 'unique_audited': 200, 'double_scored': 40, 'auditors': 10,
}


# ---------------------------------------------------------------------- cached corpus loaders
_cache: dict = {}


def assignments():
    """RUN: every dispatched task, kept as a LIST per (workspace, paper) -- never a dict value."""
    if 'assign' not in _cache:
        rows = []
        files = sorted(glob.glob(os.path.join(RUN, 'workspaces/*/ASSIGNMENT.json')))
        IG.require_nonempty(files, 'RUN assignment glob')
        for f in files:
            ws = os.path.basename(os.path.dirname(f))
            for i, t in enumerate(json.load(open(f))):
                pid = os.path.basename(t['packet']).replace('.json', '')
                rows.append({'ws': ws, 'pid': pid, 'kind': t['kind'], 'ordinal': i})
        _cache['assign'] = rows
    return _cache['assign']


def sample(root):
    p = os.path.join(root, 'SAMPLE.json')
    IG.require_file(p, 'cohort SAMPLE.json for %s' % root)
    return json.load(open(p))['records']


def export_rows(d=EXPORT, name='v9_2_all_pairs.csv'):
    k = (d, name)
    if k not in _cache:
        p = os.path.join(d, name)
        IG.require_file(p, 'export %s' % p)
        with open(p, newline='', encoding='utf-8') as fh:
            _cache[k] = list(csv.DictReader(fh))
        IG.require_nonempty(_cache[k], 'export rows of %s' % p)
    return _cache[k]


def audit200():
    if 'audit' not in _cache:
        p = os.path.join(AUDIT200, 'AUDIT_CONSOLIDATED_200.csv')
        IG.require_file(p, 'AUDIT_CONSOLIDATED_200.csv')
        with open(p, newline='', encoding='utf-8') as fh:
            _cache['audit'] = list(csv.DictReader(fh))
    return _cache['audit']


def readings240():
    if 'readings' not in _cache:
        p = os.path.join(AUDIT200, 'AUDIT_READINGS_240.csv')
        IG.require_file(p, 'AUDIT_READINGS_240.csv')
        with open(p, newline='', encoding='utf-8') as fh:
            _cache['readings'] = list(csv.DictReader(fh))
    return _cache['readings']


def submissions():
    """RUN: all 120 structured records, keyed by (cohort, filename) so a paper read twice
    stays TWO records. A dict keyed on paper_id alone is the D1 defect."""
    if 'subs' not in _cache:
        out = []
        for tag, root in (('primary', COHORT), ('duplicate', DUP)):
            fs = sorted(glob.glob(os.path.join(root, 'workspaces/*/out/*__a.json')))
            IG.require_nonempty(fs, '%s submission glob' % tag)
            for f in fs:
                out.append((tag, os.path.basename(f), json.load(open(f))))
        _cache['subs'] = out
    return _cache['subs']


def weighted(rows, pred, weight_of):
    """A weighted rate whose numerator and denominator come from THE SAME row set.

    D8: a rate that drops rows from the numerator while keeping them in the denominator
    reported 93.3% where the truth was 98.1%. `pred` returning None means the row carries
    nothing to judge, and such a row leaves BOTH sides.
    """
    judged = [(r, pred(r)) for r in rows]
    judged = [(r, v) for r, v in judged if v is not None]
    if not judged:
        IG._fail('weighted rate has a zero denominator: no row carries a judgement',
                 n_rows=len(rows))
    wd = sum(weight_of(r) for r, _ in judged)
    wn = sum(weight_of(r) for r, v in judged if v)
    if wd <= 0:
        IG._fail('weighted rate has a zero weight denominator', n_judged=len(judged))
    return {'pct': 100.0 * wn / wd, 'wn': wn, 'wd': wd,
            'raw_n': sum(1 for _, v in judged if v), 'raw_d': len(judged)}


def design_weight(r):
    return float(r['design_weight'])


# ============================================================ 1. EVERY REQUESTED PAPER, EXACTLY
# D1: the dispatch ledger. Counts are ASSERTED against the ledger, never inferred from
# whatever the loader happened to reach.

def test_the_dispatch_ledger_is_122_assignments_and_the_count_is_asserted():
    """RUN: 122 assignments = 50 fresh + 50 existing + 22 duplicate, over 22 workspaces."""
    a = assignments()
    IG.require_cardinality(len(a), M['assignments'], 'RUN dispatch ledger')
    kinds = collections.Counter(t['kind'] for t in a)
    assert dict(kinds) == {'fresh': M['fresh'], 'existing': M['existing'],
                           'duplicate': M['duplicate_assignments']}, dict(kinds)
    assert len({t['ws'] for t in a}) == M['workspaces']
    # The 100-paper primary cohort is fresh + existing, and they are disjoint papers.
    prim = {t['pid'] for t in a if t['kind'] in ('fresh', 'existing')}
    assert len(prim) == M['primary'], len(prim)


def test_a_dict_keyed_by_workspace_and_paper_silently_drops_two_assignments():
    """INJECTED FAULT (D1, verbatim): the old ledger shape. 122 -> 120, exit code 0.

    This is the defect, reproduced on the real RUN slice: two papers were drawn as BOTH
    the primary and the duplicate reading inside one workspace, and `dict[(ws, pid)] = t`
    keeps only the second.
    """
    a = assignments()
    broken = {}
    for t in a:
        broken[(t['ws'], t['pid'])] = t            # <-- the defect
    assert len(broken) == M['collapsed_by_ws_pid_key'] == 120
    assert len(a) - len(broken) == 2, 'the collapse must lose exactly the two collisions'

    counted = collections.Counter((t['ws'], t['pid']) for t in a)
    collisions = sorted(k for k, n in counted.items() if n > 1)
    assert collisions == sorted(tuple(x) for x in M['colliding_keys']), collisions

    # PROOF THE GUARD FIRES: the cardinality check rejects the collapsed ledger.
    msg = _raises(IG.IntegrityError, IG.require_cardinality,
                  len(broken), M['assignments'], 'RUN dispatch ledger (collapsed)')
    assert 'produced 120 rows, expected 122' in msg

    # And the correct shape -- a list per key -- loses nothing.
    kept = {}
    for t in a:
        kept.setdefault((t['ws'], t['pid']), []).append(t)
    assert sum(len(v) for v in kept.values()) == M['assignments']


def test_every_assignment_is_accounted_for_as_a_submission_or_an_EXPLICIT_retirement():
    """RUN: 122 assigned = 100 primary + 20 duplicate + 2 retired, and the 2 are NAMED.

    An assignment that produced nothing is accounted for by name on the record, never by a
    `continue` nobody sees.
    """
    retired = sorted(glob.glob(os.path.join(RUN, 'workspaces/*/out/*.NOT_INDEPENDENT')))
    retired = [f for f in retired if not f.endswith('.meta.json.NOT_INDEPENDENT')]
    assert len(retired) == M['retired_not_independent'], retired
    retired_keys = sorted(
        (f.split('/')[-3], os.path.basename(f).replace('dup__', '').replace('.json.NOT_INDEPENDENT', ''))
        for f in retired)
    assert retired_keys == sorted(tuple(x) for x in M['colliding_keys']), retired_keys

    n_pri, n_dup = len(sample(COHORT)), len(sample(DUP))
    assert n_pri == M['primary'] and n_dup == M['dup']
    assert n_pri + n_dup + len(retired) == M['assignments'], (
        'assignments must balance: %d + %d + %d != %d'
        % (n_pri, n_dup, len(retired), M['assignments']))


def test_no_paper_is_processed_twice_inside_one_cohort():
    """COHORT: 100 distinct papers. DUP: 20 distinct papers. No file written twice."""
    pri, dup = sample(COHORT), sample(DUP)
    assert len({r['pid'] for r in pri}) == len(pri) == M['primary']
    assert len({r['pid'] for r in dup}) == len(dup) == M['dup']
    assert len({r['as'] for r in pri}) == len(pri), 'a primary output filename is reused'
    assert len({r['as'] for r in dup}) == len(dup), 'a duplicate output filename is reused'
    on_disk = [os.path.basename(f) for f in
               glob.glob(os.path.join(COHORT, 'workspaces/*/out/*__a.json'))]
    assert sorted(on_disk) == sorted(r['as'] for r in pri)


def test_a_missing_assignment_is_an_ERROR_not_a_skip():
    """PROOF THE GUARD FIRES: drop one assigned paper from what a stage reached."""
    a = assignments()
    expected = sorted({t['pid'] for t in a if t['kind'] in ('fresh', 'existing')})
    reached = [r['pid'] for r in sample(COHORT)]
    r = IG.require_coverage(expected, reached, 'COHORT vs RUN ledger')
    assert r['n_reached'] == r['n_expected'] == M['primary'] and not r['missing']

    msg = _raises(IG.IntegrityError, IG.require_coverage,
                  expected, reached[:-1], 'COHORT vs RUN ledger (one paper dropped)')
    assert 'reached 99/100' in msg and 'is an ERROR, not a skip' in msg
    # And a budget cannot be used to wave it through without naming the paper.
    named = IG.require_coverage(expected, reached[:-1], 'exempted by name',
                                allow_missing=[expected[-1]] if expected[-1] not in reached[:-1]
                                else [sorted(set(expected) - set(reached[:-1]))[0]])
    assert named['exempted'], 'an exemption must appear on the record'


def test_the_confirmation_cohort_does_not_overlap_the_v93_run():
    """CONFIRM (id list only -- the 25 holdout papers are NOT read here): disjoint from RUN."""
    p = os.path.join(CONFIRM, 'COHORT_FRESH_25.json')
    if not os.path.exists(p):
        pytest.skip('confirmation cohort not present')
    fresh25 = {e['paper_id'] for e in json.load(open(p))['papers']}
    assert len(fresh25) == 25
    run_papers = {t['pid'] for t in assignments()}
    assert not (fresh25 & run_papers), sorted(fresh25 & run_papers)


# ================================================================= 2. ANSWER-KEY COVERAGE (D2)

def test_the_answer_key_covers_every_paper_of_the_primary_cohort():
    """COHORT: the run key indexes all 100 papers, and the index is non-empty."""
    idx = EXP.answer_key(RUN_KEY)
    cohort = [r['pid'] for r in sample(COHORT)]
    r = IG.require_key_covers_cohort(set(idx), cohort, 'run answer key vs COHORT')
    assert r['n_reached'] == M['primary'], r
    assert sum(1 for v in idx.values() if v) > 0


def test_a_missing_or_empty_answer_key_RAISES_instead_of_returning_an_empty_mapping(tmp_path):
    """PROOF THE GUARD FIRES (D2): three ways to have no key, three raises, no `{}`."""
    msg = _raises(IG.IntegrityError, EXP.answer_key, str(tmp_path / 'nope.json'))
    assert 'file does not exist' in msg

    empty = tmp_path / 'empty.json'
    empty.write_bytes(b'')
    assert 'file is empty' in _raises(IG.IntegrityError, EXP.answer_key, str(empty))

    braces = tmp_path / 'braces.json'
    braces.write_text('{}')
    msg = _raises(IG.IntegrityError, EXP.answer_key, str(braces))
    assert 'answer key label index' in msg and 'broken input, not a finding' in msg


def test_an_answer_key_whose_labels_carry_no_structure_RAISES(tmp_path):
    """A key that parses but resolves nothing is a broken input, not a 0% finding."""
    p = tmp_path / 'hollow.json'
    p.write_text(json.dumps({'doc_1': {'1': [{}], '2': []}, 'doc_2': {}}))
    msg = _raises(IG.IntegrityError, EXP.answer_key, str(p))
    assert 'answer key label index produced 0 item(s)' in msg


def test_the_2969_of_3021_figure_is_a_measurement_not_a_broken_key():
    """EXPORT: both endpoints carry a SMILES on 2,969/3,021 pairs.

    D2's signature was this number reading 0/3021. Asserting the measurement is what
    distinguishes 'the extraction has a gap' from 'the key could not be reached'.
    """
    rows = export_rows()
    both = sum(1 for r in rows if r['parent_smiles'] and r['product_smiles'])
    assert len(rows) == M['pairs']
    assert both == M['pairs_both_smiles'], '%d/%d' % (both, len(rows))
    assert both > 0, 'a zero here is a broken key, never a finding about the extraction'


# ============================================ 3. DUPLICATE ASSIGNMENTS STAY DISTINGUISHABLE (D1)

def test_duplicate_readings_are_preserved_and_distinguishable_from_the_primary():
    """DUP: all 20 duplicated papers also appear in COHORT, under DIFFERENT filenames."""
    pri = {r['pid']: r for r in sample(COHORT)}
    dup = sample(DUP)
    for r in dup:
        assert r['pid'] in pri, 'a duplicate of a paper that was never read primarily'
        assert r['as'] != pri[r['pid']]['as'], r['pid']
        assert r['workspace'] in r['as'], 'the duplicate name must carry its workspace'
        assert r['workspace'] != pri[r['pid']]['workspace'], (
            'a duplicate read in the SAME workspace is not independent: %s' % r['pid'])


def test_a_paper_keyed_only_by_paper_id_collapses_the_20_duplicate_readings():
    """INJECTED FAULT (D1): key the 120 submissions on paper_id and 20 readings vanish."""
    subs = submissions()
    assert len(subs) == M['primary'] + M['dup'] == 120

    collapsed = {}
    for tag, name, rec in subs:
        collapsed[rec.get('paper_id') or name.split('__')[0]] = (tag, name)
    assert len(collapsed) == M['primary'], len(collapsed)
    assert len(subs) - len(collapsed) == M['dup']

    msg = _raises(IG.IntegrityError, IG.require_cardinality,
                  len(collapsed), len(subs), 'submissions keyed on paper_id alone')
    assert 'produced 100 rows, expected 120' in msg


def test_the_duplicate_cohort_exports_as_its_own_440_pair_table():
    """DUP: 440 pairs over 20 papers, in a SEPARATE table, so a double reading cannot
    inflate the 3,021."""
    d = os.path.join(ROOT, 'data/v9_3_1/export_v93_run_dup_fix45')
    if not os.path.exists(os.path.join(d, 'v9_2_all_pairs.csv')):
        pytest.skip('duplicate export not present')
    rows = export_rows(d)
    assert len(rows) == 440
    pids = {r['paper_id'] for r in rows}
    dup_pids = {r['pid'] for r in sample(DUP)}
    # 19 of the 20 yield a pair. The 20th is NOT missing -- it is a zero-yield paper, named.
    assert len(pids) == 19 and sorted(dup_pids - pids) == ['doc_36854'], sorted(dup_pids - pids)
    IG.require_coverage(dup_pids, pids, 'DUP export vs DUP cohort',
                        allow_missing=['doc_36854'])
    # Same pair_uid space, different table: the 440 must NOT be merged into the 3,021.
    assert len({r['pair_uid'] for r in export_rows()}) == M['pairs']


# ================================================================ 4. FAILED JOINS RAISE (D3)

def test_one_identifier_spelled_four_ways_normalises_to_one():
    """The four real spellings of one document id across key / cohort / packet / submission."""
    for s in ('36854', 'doc_36854', 'doc_36854.json', 'doc_36854__a.json',
              'doc-36854', ' doc_36854 '):
        assert IG.norm_doc(s) == '36854', s
    assert IG.norm_docs(['36854', 'doc_36854']) == {'36854'}


def test_the_doc_doc_spelling_either_resolves_or_RAISES_but_never_matches_nothing():
    """D3 EXACTLY: an id spelled three ways, joined by the historical expression.

    The layer built `'doc_%s.json' % doc_num` from a key already spelled `doc_36854`,
    producing `doc_doc_36854.json`, which exists for no paper. It swept 0/100 and exited 0.
    """
    packets = [os.path.basename(f) for f in
               glob.glob(os.path.join(RUN, 'tasks_fresh/*.json'))]
    if not packets:
        pytest.skip('run packets not present')
    key_spellings = [p.replace('.json', '') for p in packets]        # 'doc_36854'
    assert all(s.startswith('doc_') for s in key_spellings)

    broken = ['doc_%s.json' % s for s in key_spellings]              # 'doc_doc_36854.json'
    assert all(b.startswith('doc_doc_') for b in broken)
    assert not (set(broken) & set(packets)), 'the broken join must hit nothing'

    # PROOF THE GUARD FIRES: zero hits is an error that NAMES the misses, not a silent 0.
    msg = _raises(IG.IntegrityError, IG.require_join,
                  broken, packets, 'correction layer packet join (doc_doc_ spelling)')
    assert 'join hit 0/' in msg and 'doc_doc_' in msg

    # The same join through norm_doc resolves completely.
    fixed = ['doc_%s.json' % IG.norm_doc(s) for s in key_spellings]
    r = IG.require_join(fixed, packets, 'correction layer packet join (normalised)')
    assert r['hit_rate'] == 1.0 and r['n_hits'] == len(packets)


def test_a_half_corpus_join_RAISES_rather_than_reporting_its_own_count_as_the_corpus():
    """D3's first form: a key covering 50 of 100 papers printed `papers swept: 50`."""
    cohort = [r['pid'] for r in sample(COHORT)]
    half = cohort[:50]
    msg = _raises(IG.IntegrityError, IG.require_key_covers_cohort,
                  half, cohort, 'half-corpus key vs COHORT')
    assert 'reached 50/100' in msg
    msg = _raises(IG.IntegrityError, IG.require_join, cohort, half,
                  'half-corpus join', 1.0)
    assert 'join hit 50/100 (50.0%)' in msg


def test_an_empty_left_side_is_not_a_perfect_join():
    """A sweep that reaches 0 RAISES. 0/0 = 100% is the shape of every silent no-op."""
    msg = _raises(IG.IntegrityError, IG.require_join, [], ['a', 'b'], 'empty sweep')
    assert 'left side of the join is empty' in msg


def test_the_real_key_to_cohort_join_is_total_on_the_v93_run():
    """COHORT: 100/100 papers join from the run key through norm_doc. Stated, not assumed."""
    key_docs = list(json.load(open(RUN_KEY)))
    cohort = [r['pid'] for r in sample(COHORT)]
    r = IG.require_join(IG.norm_docs(cohort), IG.norm_docs(key_docs),
                        'COHORT -> run answer key', 1.0)
    assert r['n_hits'] == M['primary'] and r['hit_rate'] == 1.0


# ================================= 5. CASE-SENSITIVE MOLECULAR IDENTIFIERS STAY DISTINCT (D4)

def test_the_real_case_collision_in_doc_16893_is_two_different_compounds():
    """COHORT answer key: `7l` and `7L` carry DIFFERENT structures. One document, two labels."""
    k = json.load(open(RUN_KEY))['doc_16893']
    assert '7l' in k and '7L' in k
    a, b = k['7l'][0]['smiles'], k['7L'][0]['smiles']
    assert a != b, 'the premise of this guard no longer holds; re-measure before relaxing it'

    # The whole-key census, so the exposure is stated and not guessed.
    docs, labels = 0, 0
    for doc, labs in json.load(open(RUN_KEY)).items():
        if not isinstance(labs, dict):
            continue
        c = collections.Counter(str(x).strip().lower() for x in labs)
        hit = {f: n for f, n in c.items() if n > 1}
        if hit:
            docs += 1
            labels += sum(hit.values())
    assert (docs, labels) == (1, 2), 'case-collision census changed: %d docs / %d labels' % (docs, labels)


def test_an_exact_label_wins_and_an_ambiguous_fold_refuses_to_guess():
    """`smiles_for` must return 7L's molecule for 7L, and NEVER 7l's."""
    idx = EXP.answer_key(RUN_KEY)
    k = json.load(open(RUN_KEY))['doc_16893']
    assert EXP.smiles_for(idx, 'doc_16893', '7L') == k['7L'][0]['smiles']
    assert EXP.smiles_for(idx, 'doc_16893', '7l') == k['7l'][0]['smiles']
    # A spelling that matches neither exactly and folds onto BOTH must return None.
    assert EXP.smiles_for({'p': {'7l': 'A', '7L': 'B'}}, 'p', '7_L') is None
    assert EXP.smiles_for({'p': {'7l': 'A', '7L': 'B'}}, 'p', ' 7L ') == 'B'
    # A fold that collides with nothing is still allowed -- that is where it helps.
    assert EXP.smiles_for({'p': {'5A': 'X'}}, 'p', '5a') == 'X'


def test_INJECTED_a_lowercasing_join_merges_two_compounds_and_the_guard_catches_it():
    """PROOF THE GUARD FIRES (D4): fold the real key and one molecule is exported twice."""
    k = json.load(open(RUN_KEY))['doc_16893']
    folded = {}
    for lab, ents in k.items():
        folded[str(lab).strip().lower()] = ents[0]['smiles']        # <-- the defect
    assert len(folded) == len(k) - 1, 'the fold must lose exactly one label'
    # Both labels now resolve to the SAME structure. That is the corruption.
    assert folded['7l'] == folded.get('7L'.lower())
    assert folded['7l'] in (k['7l'][0]['smiles'], k['7L'][0]['smiles'])
    assert not (folded['7l'] == k['7l'][0]['smiles'] and folded['7l'] == k['7L'][0]['smiles'])

    # The cardinality guard names the loss rather than letting the export look complete.
    msg = _raises(IG.IntegrityError, IG.require_cardinality,
                  len(folded), len(k), 'doc_16893 label index (case-folded)')
    assert 'expected %d' % len(k) in msg


def test_the_shipped_export_carries_the_case_correct_structure_for_7L():
    """EXPORT: doc_16893/e1/p129 is the one real row that touches the collision."""
    k = json.load(open(RUN_KEY))['doc_16893']
    rows = [r for r in export_rows()
            if r['paper_id'] == 'doc_16893' and (r['parent_label'] in ('7l', '7L')
                                                or r['product_label'] in ('7l', '7L'))]
    assert len(rows) == 1, [r['pair_uid'] for r in rows]
    r = rows[0]
    assert r['product_label'] == '7L'
    assert r['product_smiles'] == k['7L'][0]['smiles']
    assert r['product_smiles'] != k['7l'][0]['smiles'], 'the 7l molecule was exported under 7L'


def test_pair_uids_are_case_sensitive_and_unique_across_the_export():
    """EXPORT: 3,021 distinct pair_uids, and they stay distinct under no normalisation."""
    uids = [r['pair_uid'] for r in export_rows()]
    assert len(uids) == len(set(uids)) == M['pairs']
    assert len({u.lower() for u in uids}) == len(set(uids)), (
        'two pair_uids differ only by case; a case-folded join would merge them')


# ======================================================= 6. EVERY FIELD SURVIVES EXPORT (D5)

def _populated_outcome_fields():
    seen = set()
    for _tag, _name, rec in submissions():
        for ep in rec.get('episodes') or []:
            for p in ep.get('pair_changes') or []:
                for o in p.get('outcomes') or []:
                    for k, v in o.items():
                        if v is not None and v != '' and v != [] and v != {}:
                            seen.add(k)
    return seen


def test_every_outcome_field_an_extractor_POPULATED_has_a_column():
    """RUN (all 120 submissions): the exporter's map covers every field actually written.

    D5: `DictWriter(extrasaction='ignore')` drops a populated field without a word. The
    declared map is checked against the CORPUS, not trusted to be complete.
    """
    seen = _populated_outcome_fields()
    assert seen, 'no outcome fields found -- a broken scan, not an empty corpus'
    IG.require_fields_exported(seen, set(EXP.OUTCOME_FIELD_MAP),
                               'populated outcome fields vs OUTCOME_FIELD_MAP')
    header = list(export_rows()[0])
    IG.require_columns(header, [EXP.OUTCOME_FIELD_MAP[f] for f in sorted(seen)],
                       'EXPORT header vs populated outcome fields')


def test_the_restored_fix2_flag_fields_are_present_in_the_export_header():
    """EXPORT: the per-outcome reliability flags that Fix 2 restored now have columns."""
    header = list(export_rows()[0])
    IG.require_columns(header, ['outcome_unit_suspect', 'outcome_value_suspect',
                                'n_outcomes_unit_suspect', 'n_outcomes_value_suspect',
                                'n_outcomes_suspect_any', 'pair_has_a_clean_outcome'],
                       'EXPORT header vs the Fix 2 reliability flags')
    flagged = sum(1 for r in export_rows() if int(r['n_outcomes_unit_suspect'] or 0) > 0)
    assert flagged == 379, flagged          # 379 pairs / 556 outcomes / 10 papers


#: F-1's five columns: declared by `OUTCOME_FIELD_MAP` after rule 9c-bis, absent from the
#: 91-column artifact that shipped before the map was extended.
F1_FIVE = ['observed_direction_basis', 'outcome_direction_quote', 'units_verbatim',
           'values_after_normalised', 'values_before_normalised']


def test_FINDING_F1_the_stale_91_column_export_is_still_measurable_and_is_not_the_consumable():
    """F-1, AS IT WAS MEASURED, on the artifact that still carries it.

    The consumable EXPORT shipped with **91** columns while `export_review_package.py`
    declared **96** through `OUTCOME_FIELD_MAP`. No value was lost -- 0 of the 120 RUN
    submissions populate the five source fields -- but the rule-9c-bis unit-correction guard
    reads `units_verbatim` token by token, and against a CSV with no such column it can only
    ever read 0: a guard that cannot see its own input reports clean forever.

    The finding is FIXED in EXPORT (next test). It is still measurable here on
    `data/v9_3_1/export_v93_run`, the pre-Fix-4 reference export, which is never consumed and
    was deliberately not regenerated -- so this proof stays a measurement.
    """
    if not os.path.exists(os.path.join(PREFIX4_EXPORT, 'v9_2_all_pairs.csv')):
        pytest.skip('pre-Fix-4 reference export not present')
    header = list(export_rows(PREFIX4_EXPORT)[0])
    declared = [EXP.OUTCOME_FIELD_MAP[k] for k in EXP.OUTCOME_FIELD_MAP]
    assert sorted({c for c in declared if c not in header}) == F1_FIVE
    assert len(header) == 91, len(header)
    # No value was lost: the corpus does not populate their source fields.
    srcs = {k for k, v in EXP.OUTCOME_FIELD_MAP.items() if v in F1_FIVE}
    assert srcs & _populated_outcome_fields() == set(), srcs & _populated_outcome_fields()


def test_F1_IS_FIXED_the_consumable_export_header_is_exactly_what_its_exporter_declares():
    """EXPORT regenerated: 91 -> 96 -> 105 columns, and the header IS the declared schema.

    Equality in both directions, not presence: a header carrying a column nobody declares is
    the same staleness seen from the other side. `pair_cols()` recomputes the outcome block
    from `OUTCOME_FIELD_MAP` on every call, so the two cannot drift again. 96 after rule
    9c-bis's five outcome fields (F-1); 105 after C-1's nine pair-level rule-4b/8c/9e fields.
    """
    header = list(export_rows()[0])
    assert len(header) == 105, len(header)
    for c in ('change_quote_kind', 'row_before', 'row_after', 'column', 'pair_units',
              'reported_before', 'reported_after', 'order_reversed', 'stereo_class'):
        assert c in header, c
    assert [c for c in F1_FIVE if c not in header] == [], [c for c in F1_FIVE if c not in header]
    IG.require_schema_exact(header, EXP.pair_cols(), 'EXPORT header vs the declared schema')
    # and the rule-9c-bis guard can now actually see its input
    assert 'units_verbatim' in header and 'outcome_unit_suspect' in header


def test_INJECTED_dropping_one_field_from_the_map_is_caught_not_silently_ignored():
    """PROOF THE GUARD FIRES (D5): remove `unit_suspect` and the export must fail."""
    seen = _populated_outcome_fields()
    assert 'unit_suspect' in seen, 'the corpus no longer exercises this field'
    mutilated = {k: v for k, v in EXP.OUTCOME_FIELD_MAP.items() if k != 'unit_suspect'}
    msg = _raises(IG.IntegrityError, IG.require_fields_exported,
                  seen, set(mutilated), 'populated outcome fields vs a mutilated map')
    assert 'unit_suspect' in msg and "extrasaction='ignore'" in msg

    # And the column-side guard fires too, on the header of an export built without it.
    header = [c for c in export_rows()[0] if c != 'outcome_unit_suspect']
    msg = _raises(IG.IntegrityError, IG.require_columns, header,
                  ['outcome_unit_suspect'], 'EXPORT header (column removed)')
    assert 'required column(s) absent' in msg


def test_the_STALE_export_is_proven_missing_the_flag_column_and_must_not_be_consumed():
    """STALE (data/v9_3_run_export): the PRE-Fix-4/5 export. Pinned so it cannot be mistaken
    for the release artifact -- it has no unit_suspect column and 914 contradicting classes."""
    if not os.path.exists(os.path.join(STALE_EXPORT, 'v9_2_all_pairs.csv')):
        pytest.skip('stale export not present')
    stale = export_rows(STALE_EXPORT)
    assert 'outcome_unit_suspect' not in stale[0], (
        'the stale export now has the column; re-point this guard')
    viol = sum(1 for r in stale
               if r['pair_basis'] and r['enumeration_class']
               != IG.ENUMERATION_CLASS_BY_PAIR_BASIS[r['pair_basis']])
    assert viol == M['enumeration_violations_in_stale_export'], viol


def test_the_consumable_export_agrees_with_the_contract_mapping_on_every_pair():
    """EXPORT: 0 of 3,021 pairs contradict CONTRACT.md rule 9e's fixed and total mapping."""
    rows = export_rows()
    IG.require_enumeration_mapping([r['pair_basis'] for r in rows], 'EXPORT pair_basis')
    assert IG.require_pair_basis_total(
        len(rows), sum(1 for r in rows if not r['pair_basis']),
        'EXPORT pair_basis totality') == 'v9_3_pair_basis_present'
    bad = [r['pair_uid'] for r in rows
           if r['enumeration_class'] != IG.ENUMERATION_CLASS_BY_PAIR_BASIS[r['pair_basis']]]
    assert bad == [], bad[:5]
    dist = collections.Counter(r['enumeration_class'] for r in rows)
    assert dist['explicitly_discussed'] == M['contract_explicit']
    assert dist['systematically_enumerated'] == M['contract_enumerated']


# ============================= 7. A MISSING OBSERVATION IS NEVER AN AUTOMATIC PASS (D6)

def observations(cell):
    """The ONLY sanctioned reading of a ' || ' cell: tokens that carry something.

    D6: `' ||  || '` is a truthy string with three empty tokens. `if cell:` reads it as
    present. Absent must never become a pass -- nor a flag.
    """
    if cell is None:
        return []
    if not isinstance(cell, str):
        raise TypeError('a join cell must be a string, got %s' % type(cell).__name__)
    return [t for t in (x.strip() for x in cell.split(' || ')) if t]


@pytest.mark.parametrize('cell,n', [
    (None, 0), ('', 0), ('   ', 0),
    (' || ', 0), (' ||  || ', 0), (' ||  ||  || ', 0),
    ('true', 1), ('true || ', 1), (' || true', 1), ('true || false', 2),
])
def test_the_four_shapes_of_absence_are_each_handled_explicitly(cell, n):
    assert len(observations(cell)) == n
    if n == 0 and cell:
        assert bool(cell) is True, 'this case only matters because the cell is TRUTHY'


def test_a_missing_key_is_absence_and_absence_is_not_a_pass():
    row = {'outcome_unit_suspect': ' ||  || '}
    assert observations(row.get('outcome_value_suspect')) == []      # absent key
    assert observations(row['outcome_unit_suspect']) == []           # truthy, empty
    flagged = lambda c: any(t.lower() == 'true' for t in observations(c))
    assert flagged(row.get('outcome_value_suspect')) is False
    assert flagged(row['outcome_unit_suspect']) is False
    # The naive reading is the defect, and it disagrees.
    assert bool(row['outcome_unit_suspect']) is True


def _empty_join_cells(rows):
    """Truthy cells carrying zero observations, by column, over the reviewer's column set."""
    join_cols = [c for c in rows[0]
                 if c.startswith('outcome_') or c in ('units', 'units_verbatim', 'endpoints',
                                                      'values_before', 'values_after',
                                                      'observed_direction', 'desired_direction',
                                                      'objective_met')]
    empty = collections.Counter()
    for r in rows:
        for c in join_cols:
            if r[c] and not observations(r[c]):
                empty[c] += 1
    return empty


def test_FINDING_F2_the_naive_truthiness_reading_misreported_1186_rows_as_flagged():
    """F-2, AS IT WAS MEASURED (D6), on the artifact that still carries it.

    The pre-Fix-4 reference export carries **17,839** truthy-but-empty join cells over the
    column set above, **1,186** of them in `outcome_unit_suspect`: a consumer writing
    `if row['outcome_unit_suspect']:` reads 1,186 rows as carrying a unit flag when not one of
    them does, against a true flagged count of **379** pairs -- a 3.1x overstatement.

    FIXED in the consumable EXPORT (next test). Measured here on
    `data/v9_3_1/export_v93_run`, which is never consumed and was not regenerated, so the
    figure stays a measurement rather than a quotation. (That export is pre-Fix-4, so its
    `enumeration_class` differs on 914 rows; every join cell is identical to what the
    consumable shipped, which the stale-vs-fixed test below asserts.)
    """
    if not os.path.exists(os.path.join(PREFIX4_EXPORT, 'v9_2_all_pairs.csv')):
        pytest.skip('pre-Fix-4 reference export not present')
    rows = export_rows(PREFIX4_EXPORT)
    empty = _empty_join_cells(rows)
    assert sum(empty.values()) == M['empty_join_cells'], sum(empty.values())
    assert empty['outcome_unit_suspect'] == 1186, empty['outcome_unit_suspect']

    naive = sum(1 for r in rows if r['outcome_unit_suspect'])
    honest = sum(1 for r in rows
                 if any(t.lower() == 'true' for t in observations(r['outcome_unit_suspect'])))
    assert naive - honest == 1186, (naive, honest)
    assert honest == M['true_unit_flagged_pairs'] == sum(
        1 for r in rows if int(r['n_outcomes_unit_suspect'] or 0) > 0), (
        'the honest reading must agree with the exporter own per-pair count')


def test_F2_IS_FIXED_no_cell_of_the_consumable_export_is_truthy_and_empty():
    """EXPORT regenerated: an all-empty join is now '' and the obvious reading is the honest one.

    Both halves, because the fix is only correct if it is narrow:
      * a cell in which NO outcome populates the field is FALSY, so
        `if row['outcome_unit_suspect']:` reads 379 -- the true flagged count, not 1,565;
      * a cell carrying at least one observation KEEPS ITS POSITIONS, so a multi-outcome pair
        with one real flag still says WHICH endpoint carried it.
    """
    rows = export_rows()
    assert sum(_empty_join_cells(rows).values()) == 0
    naive = sum(1 for r in rows if r['outcome_unit_suspect'])
    honest = sum(1 for r in rows
                 if any(t.lower() == 'true' for t in observations(r['outcome_unit_suspect'])))
    counted = sum(1 for r in rows if int(r['n_outcomes_unit_suspect'] or 0) > 0)
    assert naive == honest == counted == M['true_unit_flagged_pairs'], (naive, honest, counted)
    # position is still significant: at least one row flags a later endpoint and not the first
    positional = [r for r in rows if int(r['n_outcomes'] or 0) > 1
                  and r['outcome_unit_suspect'].split(' || ')[:1] == ['']
                  and observations(r['outcome_unit_suspect'])]
    assert positional, 'no row proves an empty LEADING token survived; position may be lost'
    for r in positional:
        assert len(r['outcome_unit_suspect'].split(' || ')) == int(r['n_outcomes'])


def test_a_null_verdict_never_scores_as_a_correct_one():
    """AUDIT200 normaliser: every token meaning 'nothing to judge' returns None, and None
    leaves both sides of a rate."""
    for t in ('unverifiable', 'not_recorded', 'not_applicable', 'n/a', 'absent', 'missing', ''):
        assert AN.verdict(t) is None, t
    assert AN.verdict(None) is None
    assert AN.verdict({'note': 'nothing to see'}) is None
    assert AN.verdict('not_applicable (pIC50) || not_applicable') is None
    # and the rate helper drops such a row from NUMERATOR AND DENOMINATOR together
    rows = [{'w': 1.0, 'v': 'correct'}, {'w': 9.0, 'v': 'unverifiable'}]
    r = weighted(rows, lambda x: None if AN.verdict(x['v']) is None
                 else AN.verdict(x['v']) == 'correct', lambda x: x['w'])
    assert (r['raw_n'], r['raw_d'], r['wn'], r['wd']) == (1, 1, 1.0, 1.0)


def test_a_zero_denominator_RAISES_rather_than_printing_a_rate():
    msg = _raises(IG.IntegrityError, weighted,
                  [{'w': 1.0, 'v': 'unverifiable'}],
                  lambda x: None, lambda x: x['w'])
    assert 'zero denominator' in msg


# ================================= 8. ALL TEN HISTORICAL AUDITOR DIALECTS STILL PARSE (D7)

def _auditor_files():
    return sorted(glob.glob(os.path.join(AUDIT200, 'auditors/*/out/verdicts.json')))


AXES = ('applicability', 'faithfulness', 'attribution', 'identity_parent',
        'identity_product', 'structural_consistency', 'leakage')


def test_all_ten_auditor_files_parse_strictly_and_yield_240_readings():
    """AUDIT200: 10 files, 240 readings, 0 unknown shapes. The count is ASSERTED."""
    files = _auditor_files()
    IG.require_cardinality(len(files), M['auditors'], 'auditor verdict files')
    total = 0
    for f in files:
        d = json.load(open(f))
        if isinstance(d, dict):
            for k in ('verdicts', 'records', 'results'):
                if isinstance(d.get(k), list):
                    d = d[k]
                    break
        assert isinstance(d, list), f
        for r in d:
            if not (isinstance(r, dict) and r.get('pair_uid')):
                continue
            total += 1
            for ax in AXES:
                AN.verdict(r.get(ax), field=ax)          # strict: must not raise
            AN.numeric(r)                                # strict: must not raise
    IG.require_cardinality(total, M['readings'], 'auditor readings parsed')


def test_the_three_dialects_that_cost_real_observations():
    """D7, verbatim shapes: nested boolean attribution, `status` identity, joined numerics."""
    assert AN.verdict({'recorded': 'firsthand', 'correct': True}) == 'correct'
    assert AN.verdict({'recorded': 'reported', 'correct': False,
                       'should_be': 'firsthand'}) == 'incorrect'
    assert AN.verdict({'status': 'verified', 'stereo_class': 'not_applicable'}) == 'verified'
    assert AN.verdict({'status': 'unverifiable', 'stereo_class': 'not_applicable'}) is None
    assert AN.verdict('false || true') == 'incorrect', 'a defect in ANY outcome is a defect'
    assert AN.verdict('true || true || true || true') == 'correct'
    assert AN.numeric({'numeric_check': {'direction_correct': 'false || true'}})['direction'] == 'bad'


def test_the_identity_vocabulary_survives_AS_ITSELF():
    """Mapping `verified` onto `correct` would collapse four distinct identity outcomes."""
    terms = ['verified', 'contradicted', 'source_conflict', 'supported', 'overstated',
             'implements_or_tests', 'series_context_only', 'product_revealing',
             'informative_open', 'extra_change', 'retrospective']
    out = [AN.verdict(t) for t in terms]
    assert out == terms, out
    assert 'verified' not in AN.TRUE_TOKENS and 'supported' not in AN.TRUE_TOKENS
    assert len(set(out)) == len(terms), 'two vocabulary terms collapsed onto one'


def test_INJECTED_collapsing_verified_onto_correct_loses_the_identity_distinction():
    """PROOF THE GUARD FIRES: with the collapse, `verified` and `contradicted` become
    indistinguishable from a boolean, and the 95.07% identity rate loses its denominator."""
    collapsed = dict(TRUE={'true', 'correct', 'ok', 'yes', 'pass', 'verified', 'supported'},
                     FALSE={'false', 'incorrect', 'wrong', 'no', 'fail', 'contradicted'})

    def bad_verdict(t):
        s = str(t).strip().lower()
        if s in collapsed['TRUE']:
            return 'correct'
        if s in collapsed['FALSE']:
            return 'incorrect'
        return AN.verdict(t)

    terms = ['verified', 'supported', 'contradicted', 'source_conflict']
    assert len({bad_verdict(t) for t in terms}) == 3 < len({AN.verdict(t) for t in terms}) == 4
    # `source_conflict` is a FAULT and `unverifiable` is not; the collapse cannot tell
    # `verified` from `supported`, which are verdicts on two different axes.
    assert bad_verdict('verified') == bad_verdict('supported') == 'correct'
    assert AN.verdict('verified') != AN.verdict('supported')


def test_INJECTED_a_none_returning_parser_silently_excludes_72_of_240_readings():
    """PROOF ON THE REAL CORPUS (D7): the parser that returned None for the nested
    `attribution` shape dropped exactly the readings of a00, a01 and a05."""
    dropped = 0
    total = 0
    for f in _auditor_files():
        d = json.load(open(f))
        if isinstance(d, dict):
            for k in ('verdicts', 'records', 'results'):
                if isinstance(d.get(k), list):
                    d = d[k]
                    break
        for r in d:
            if not (isinstance(r, dict) and r.get('pair_uid')):
                continue
            total += 1
            v = r.get('attribution')
            # the OLD parser: a dict without a string verdict key -> None -> scored as absent
            if isinstance(v, dict) and not any(isinstance(v.get(k), str) for k in AN.VERDICT_KEYS):
                dropped += 1
    assert total == M['readings']
    assert dropped == 72, dropped
    # The current normaliser recovers every one of them.
    recovered = 0
    for f in _auditor_files():
        d = json.load(open(f))
        if isinstance(d, dict):
            for k in ('verdicts', 'records', 'results'):
                if isinstance(d.get(k), list):
                    d = d[k]
                    break
        for r in d:
            v = r.get('attribution') if isinstance(r, dict) and r.get('pair_uid') else None
            if isinstance(v, dict) and not any(isinstance(v.get(k), str) for k in AN.VERDICT_KEYS):
                if AN.verdict(v, field='attribution') is not None:
                    recovered += 1
    assert recovered == 72, recovered


# ============================= 9. AN UNKNOWN SCHEMA REPRESENTATION FAILS EXPLICITLY (D7)

@pytest.mark.parametrize('bad', [
    {'ruling': 'probably_fine'},
    {'opinion': 'fine', 'severity': 2},
    'Table 1 (PDF p.3367): 13 hP2X7 6.9 (0.3) vs 14 at 22.4',
    'the auditor wrote a whole paragraph of chemistry into the verdict slot here',
])
def test_an_unknown_shape_RAISES_UnknownVerdictShape(bad):
    with pytest.raises(AN.UnknownVerdictShape):
        AN.verdict(bad)


def test_an_unsupported_type_and_an_unknown_joined_vocabulary_both_RAISE():
    with pytest.raises(AN.UnknownVerdictShape):
        AN.verdict(object())
    with pytest.raises(AN.UnknownVerdictShape):
        AN.verdict('a free sentence here || another free sentence there')


def test_the_normaliser_NEVER_returns_none_for_an_unrecognised_shape():
    """The whole point: silence scores as absence, so refuse to be silent."""
    for bad in ({'ruling': 'x'}, 'a long free-text explanation of the chemistry here', object()):
        try:
            v = AN.verdict(bad)
        except AN.UnknownVerdictShape:
            continue
        pytest.fail('silently returned %r for %r instead of raising' % (v, bad))


def test_numeric_propagates_the_raise_in_strict_mode_and_only_softens_when_asked():
    rec = {'numeric_check': {'values_correct': {'ruling': 'mystery'}}}
    with pytest.raises(AN.UnknownVerdictShape):
        AN.numeric(rec)
    assert AN.numeric(rec, strict=False)['values'] == 'unknown'


# ============================= 10. EVERY REPORTED METRIC RECONCILES WITH THE v9.3 BASELINE

def test_corpus_shape_reconciles_3021_pairs_625_episodes_97_plus_3_papers():
    """EXPORT: the headline corpus shape, with its exact denominators."""
    pairs = export_rows()
    eps = export_rows(EXPORT, 'v9_2_all_episodes.csv')
    assert len(pairs) == M['pairs']
    assert len(eps) == M['episodes']
    assert len({r['paper_id'] for r in eps}) == M['papers']
    with_pairs = {r['paper_id'] for r in pairs}
    assert len(with_pairs) == M['papers_with_a_pair']
    assert M['papers'] - M['papers_with_a_pair'] == M['zero_yield_papers']
    zero = sorted({r['paper_id'] for r in eps} - with_pairs)
    assert len(zero) == M['zero_yield_papers'], zero


def test_audit_sample_reconciles_240_readings_200_pairs_40_double_scored():
    """AUDIT200: the readings table and the consolidated table agree on the sample."""
    rd, cons = readings240(), audit200()
    assert len(rd) == M['readings'] and len(cons) == M['unique_audited']
    assert len({r['pair_uid'] for r in rd}) == M['unique_audited']
    assert len({r['pair_uid'] for r in cons}) == M['unique_audited']
    twice = [u for u, n in collections.Counter(r['pair_uid'] for r in rd).items() if n == 2]
    assert len(twice) == M['double_scored']
    assert len(rd) - len(cons) == M['double_scored']
    byn = collections.Counter(r['n_readers'] for r in cons)
    assert byn['2'] == M['double_scored'] and byn['1'] == M['unique_audited'] - M['double_scored']
    IG.require_join([r['pair_uid'] for r in rd], [r['pair_uid'] for r in cons],
                    'readings -> consolidated', 1.0)


def test_weighted_joint_usability_tiers_reconcile_with_their_exact_denominators():
    """AUDIT200, design-weighted over the 3,021-pair population; denominator = all 200."""
    R = audit200()
    strict_appl = lambda r: r['applicability'] == 'implements_or_tests'
    broad_appl = lambda r: r['applicability'] in ('implements_or_tests', 'series_context_only')
    t1 = lambda r: r['joint_usable_strict_retro'] == 'yes' and strict_appl(r)
    t2 = lambda r: t1(r) and r['leakage'] == 'informative_open'

    broad = weighted(R, lambda r: r['joint_usable'] == 'yes', design_weight)
    assert round(broad['pct'], 2) == 53.35, broad
    assert (broad['raw_n'], broad['raw_d']) == (115, 200)
    assert abs(broad['wn'] - 1611.725) < 0.01 and abs(broad['wd'] - 3021.0) < 0.01

    a = weighted(R, t1, design_weight)
    assert round(a['pct'], 2) == 40.88 and (a['raw_n'], a['raw_d']) == (91, 200)
    assert abs(a['wn'] - 1235.05) < 0.01 and abs(a['wd'] - 3021.0) < 0.01

    b = weighted(R, t2, design_weight)
    assert round(b['pct'], 2) == 27.97 and (b['raw_n'], b['raw_d']) == (67, 200)
    assert abs(b['wn'] - 845.1) < 0.01 and abs(b['wd'] - 3021.0) < 0.01

    # The broad-applicability tier is a DIFFERENT number and is never averaged with these.
    c = weighted(R, lambda r: r['joint_usable_strict_retro'] == 'yes' and broad_appl(r),
                 design_weight)
    assert round(c['pct'], 1) == 47.1 and (c['raw_n'], c['raw_d']) == (106, 200)


def test_identity_verification_among_verifiable_records_reconciles_at_95_07():
    """AUDIT200: 180/198 adjudicable pairs positively verified, weighted 2826.65/2973.1."""
    R = [r for r in audit200() if r['identity_pair_verified'] != 'unadjudicable']
    assert len(R) == 198
    r = weighted(R, lambda x: x['identity_pair_verified'] == 'verified', design_weight)
    assert round(r['pct'], 2) == 95.07, r
    assert (r['raw_n'], r['raw_d']) == (180, 198)
    assert abs(r['wn'] - 2826.65) < 0.01 and abs(r['wd'] - 2973.1) < 0.01


def test_numeric_axes_reconcile_at_98_9_values_92_2_units_89_0_direction():
    """AUDIT200: weighted accuracy AMONG CHECKABLE, per axis, with its own denominator."""
    R = audit200()
    want = {'numeric_values': (98.9, 147, 148), 'numeric_units': (92.2, 141, 149),
            'numeric_direction': (89.0, 175, 190)}
    for fld, (pct, n, d) in want.items():
        rows = [r for r in R if r[fld] in ('ok', 'bad')]
        r = weighted(rows, lambda x, f=fld: x[f] == 'ok', design_weight)
        assert (r['raw_n'], r['raw_d']) == (n, d), (fld, r)
        assert round(r['pct'], 1) == pct, (fld, r)
        # `unknown` is NOT checkable and must stay out of BOTH sides.
        assert len(rows) < len(R), fld


def test_INJECTED_keeping_unjudged_rows_in_the_denominator_moves_every_axis():
    """PROOF THE GUARD FIRES (D8): the 93.3%-vs-98.1% defect, reproduced per axis.

    Dropping a row from the numerator while keeping it in the denominator is the exact
    shape of the defect. `weighted` makes it impossible: a None drops both sides together.
    """
    R = audit200()
    for fld, truth in (('numeric_values', 98.9), ('numeric_units', 92.2),
                       ('numeric_direction', 89.0)):
        honest = weighted([r for r in R if r[fld] in ('ok', 'bad')],
                          lambda x, f=fld: x[f] == 'ok', design_weight)
        wn = sum(design_weight(r) for r in R if r[fld] == 'ok')
        wd = sum(design_weight(r) for r in R)          # <-- the defect: all 200 rows
        broken = 100.0 * wn / wd
        assert round(honest['pct'], 1) == truth
        assert broken < truth - 5.0, (fld, broken, truth)
    # The same mistake on the broad tier.
    honest = weighted(R, lambda r: r['joint_usable'] == 'yes', design_weight)
    adj = [r for r in R if r['joint_axes_adjudicable'] == 'yes']
    mixed = 100.0 * sum(design_weight(r) for r in adj if r['joint_usable'] == 'yes') \
        / sum(design_weight(r) for r in R)
    assert round(honest['pct'], 2) == 53.35 and round(mixed, 2) == 53.35, (honest, mixed)


def test_retrospective_reasoning_reconciles_at_15_of_200():
    R = audit200()
    retro = [r for r in R if r['faithfulness'] == 'retrospective']
    assert len(retro) == 15 and len(R) == 200
    assert round(100.0 * len(retro) / len(R), 1) == 7.5
    # Each one fails the strict tier: retrospective is not 'supported'.
    assert all(r['joint_usable_strict_retro'] != 'yes' for r in retro)


def test_identity_detector_reconciles_at_weighted_precision_16_9_and_recall_17_0():
    """AUDIT200: the automated quarantine vs independent adjudication, DESIGN-WEIGHTED.

    The raw figures (precision 16.3%, recall 72.2%) and the weighted ones answer different
    questions: every true positive sits in a predicted-faulty stratum of weight ~1.7-2.0,
    while the false negatives sit in predicted-clean strata of weight ~19. Reported apart.
    """
    R = audit200()
    fault = ('contradicted', 'source_conflict')
    truth = lambda r: any(v in fault for v in (r['identity_parent'], r['identity_product']))
    pred = lambda r: r['quarantine_removing'] == 'yes'
    w = design_weight
    tp = sum(w(r) for r in R if pred(r) and truth(r))
    fp = sum(w(r) for r in R if pred(r) and not truth(r))
    fn = sum(w(r) for r in R if not pred(r) and truth(r))
    assert tp + fp > 0 and tp + fn > 0, 'a zero denominator is an error, not 0%'
    assert round(100 * tp / (tp + fp), 1) == 16.9, 100 * tp / (tp + fp)
    assert round(100 * tp / (tp + fn), 1) == 17.0, 100 * tp / (tp + fn)
    raw = collections.Counter((pred(r), truth(r)) for r in R)
    assert (raw[(True, True)], raw[(True, False)], raw[(False, True)]) == (13, 67, 5), raw


def test_the_914_figure_is_the_contract_disagreement_not_an_enumeration_band():
    """STALE vs EXPORT: 914/3,021 = 30.25% is the number of pairs whose exported class
    CONTRADICTED `pair_basis`, over 86 papers. It is NOT a count of either band, and the
    690 compliant `stated_series -> systematically_enumerated` rows are not violations."""
    if not os.path.exists(os.path.join(STALE_EXPORT, 'v9_2_all_pairs.csv')):
        pytest.skip('stale export not present')
    stale = export_rows(STALE_EXPORT)
    viol = [r for r in stale
            if r['enumeration_class'] != IG.ENUMERATION_CLASS_BY_PAIR_BASIS[r['pair_basis']]]
    assert len(viol) == 914 and len({r['paper_id'] for r in viol}) == 86
    assert round(100.0 * len(viol) / len(stale), 1) == 30.3
    d = collections.Counter('%s->%s' % (r['pair_basis'], r['enumeration_class']) for r in viol)
    assert d == {'explicit->systematically_enumerated': 638,
                 'stated_series->explicitly_discussed': 193,
                 'systematic->explicitly_discussed': 83}, dict(d)
    compliant = sum(1 for r in stale if r['pair_basis'] == 'stated_series'
                    and r['enumeration_class'] == 'systematically_enumerated')
    assert compliant == 690 and len(viol) + compliant == 1604
    # The band counts are a DIFFERENT pair of numbers.
    old = collections.Counter(r['enumeration_class'] for r in stale)
    assert (old['explicitly_discussed'], old['systematically_enumerated']) == (835, 2186)
    new = collections.Counter(r['enumeration_class'] for r in export_rows())
    assert (new['explicitly_discussed'], new['systematically_enumerated']) == (1197, 1824)
    assert new['explicitly_discussed'] - old['explicitly_discussed'] == 362


def test_the_stale_and_fixed_exports_differ_in_exactly_one_OBSERVATION():
    """STALE vs EXPORT: same 3,021 pair_uids, and `enumeration_class` is the only pair-level
    cell whose OBSERVATIONS moved.

    Compared on the honest reading of each cell rather than on its raw bytes, because the F-2
    fix changes the bytes of every all-empty join cell (' || ' -> '') without touching a single
    observation. The raw-byte diff is asserted separately below, so neither is taken on trust.
    """
    if not os.path.exists(os.path.join(STALE_EXPORT, 'v9_2_all_pairs.csv')):
        pytest.skip('stale export not present')
    stale = {r['pair_uid']: r for r in export_rows(STALE_EXPORT)}
    fixed = {r['pair_uid']: r for r in export_rows()}
    assert set(stale) == set(fixed) and len(stale) == M['pairs']
    shared = [c for c in stale[next(iter(stale))] if c in fixed[next(iter(fixed))]]
    moved, collapsed = collections.Counter(), collections.Counter()
    for u in stale:
        for c in shared:
            if stale[u][c] == fixed[u][c]:
                continue
            if observations(stale[u][c]) == observations(fixed[u][c]) and fixed[u][c] == '':
                collapsed[c] += 1          # F-2: the all-empty join, now ''
            else:
                moved[c] += 1
    assert set(moved) == {'enumeration_class'}, dict(moved)
    assert moved['enumeration_class'] == 914
    assert sum(collapsed.values()) > 0, 'the F-2 collapse is not visible; re-point this guard'


def test_the_F2_collapse_moved_bytes_and_not_one_observation():
    """EXPORT vs the pre-Fix-4 reference export, cell by cell, on the 91 shared columns.

    Every differing cell is either `enumeration_class` (Fix 4, 914 rows) or an all-empty join
    that collapsed to '' -- nothing else moved, which is what makes the F-2 fix narrow.
    """
    if not os.path.exists(os.path.join(PREFIX4_EXPORT, 'v9_2_all_pairs.csv')):
        pytest.skip('pre-Fix-4 reference export not present')
    before = {r['pair_uid']: r for r in export_rows(PREFIX4_EXPORT)}
    after = {r['pair_uid']: r for r in export_rows()}
    assert set(before) == set(after) and len(before) == M['pairs']
    shared = [c for c in before[next(iter(before))]]
    assert len(shared) == 91 and set(shared) <= set(after[next(iter(after))])
    other, collapsed = [], 0
    for u in before:
        for c in shared:
            if before[u][c] == after[u][c]:
                continue
            if after[u][c] == '' and not observations(before[u][c]):
                collapsed += 1
            elif c != 'enumeration_class':
                other.append((u, c, before[u][c][:40], after[u][c][:40]))
    assert other == [], other[:5]
    # 18,432 over all 29 declared join columns; the reviewer's 23-column set reads 17,839, the
    # 593-cell difference being `objective_met_basis`, which that set does not name.
    assert collapsed == 18432, collapsed
    assert collapsed - M['empty_join_cells'] == 593
    # and the five rule-9c-bis columns the 91 do not contain are empty on this cohort
    for u in list(after)[:50]:
        for c in F1_FIVE:
            assert after[u][c] == '', (u, c, after[u][c])


# =============================== 11. THE LOADER ITSELF, ON THE REAL COHORT AND ON INJECTED FAULTS
# Sections 1-10 assert the guards. This section drives the actual pipeline stage, because a
# guard that is never called from the stage protects nothing.

def _tiny_cohort(tmp_path, names, payload=None, broken=()):
    out = tmp_path / 'workspaces' / 'run' / 'out'
    out.mkdir(parents=True)
    for n in names:
        p = out / n
        if n in broken:
            p.write_text('{"episodes": [')        # truncated JSON
        else:
            p.write_text(json.dumps(payload or {'paper_id': n.split('__')[0], 'episodes': []}))
    return str(tmp_path)


def test_load_records_reaches_all_100_papers_and_the_count_is_DECLARED():
    """COHORT: the stage is told how many papers to expect and checks it."""
    recs = EXP.load_records(COHORT, expect_papers=M['primary'])
    assert len(recs) == M['primary']
    IG.require_coverage([r['pid'] for r in sample(COHORT)], recs, 'load_records vs SAMPLE.json')


def test_INJECTED_an_unreadable_submission_is_an_ERROR_not_a_WARN(tmp_path):
    """PROOF THE GUARD FIRES: one truncated file must fail the whole load."""
    root = _tiny_cohort(tmp_path, ['doc_1__a.json', 'doc_2__a.json', 'doc_3__a.json'],
                        broken=('doc_2__a.json',))
    msg = _raises(IG.IntegrityError, EXP.load_records, root, 3)
    assert 'could not be read' in msg and 'ERROR, not a WARN' in msg


def test_INJECTED_an_empty_cohort_directory_RAISES_rather_than_exporting_nothing(tmp_path):
    root = _tiny_cohort(tmp_path, [])
    msg = _raises(IG.IntegrityError, EXP.load_records, root, 0)
    assert 'cohort submission glob' in msg and 'broken input, not a finding' in msg


def test_INJECTED_a_cohort_short_of_its_declared_paper_count_RAISES(tmp_path):
    root = _tiny_cohort(tmp_path, ['doc_1__a.json', 'doc_2__a.json'])
    msg = _raises(IG.IntegrityError, EXP.load_records, root, 3)
    assert 'produced 2 rows, expected 3' in msg


def test_FINDING_load_records_keys_on_paper_id_so_a_COLOCATED_duplicate_collapses(tmp_path):
    """D1's shape, latent inside `load_records`: `out[pid] = ...` overwrites.

    It is safe today ONLY because `collect_run_cohort.py` routes duplicate readings to a
    separate cohort directory. Put a duplicate beside its primary and two submissions become
    one -- silently, unless `expect_papers` is passed. This test pins both halves: the
    collapse happens, and the declared count catches it.
    """
    root = _tiny_cohort(tmp_path, ['doc_1__a.json', 'doc_1__x07__a.json', 'doc_2__a.json'])
    collapsed = EXP.load_records(root)              # no expect_papers -> silent
    assert len(collapsed) == 2, 'the collapse no longer reproduces; re-read this guard'
    msg = _raises(IG.IntegrityError, EXP.load_records, root, 3)
    assert 'produced 2 rows, expected 3' in msg
    # And the live cohorts are disjoint directories, which is what makes it safe.
    assert os.path.realpath(COHORT) != os.path.realpath(DUP)
    pri = {r['as'] for r in sample(COHORT)}
    assert not (pri & {r['as'] for r in sample(DUP)})
