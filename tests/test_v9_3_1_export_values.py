#!/usr/bin/env python3
"""Regression suite for FIX 4 and FIX 5 -- the exported VALUE, not merely the exported column.

TWO DEFECTS, ONE SHAPE.

FIX 4, THE RE-DERIVED ENUMERATION CLASS. `CONTRACT.md` rule 9e makes `pair_basis` the only place
the explicit-versus-enumerated distinction is recorded, gives a fixed and total mapping, and says
"Nothing downstream re-derives this from the text". `export_review_package.py` re-derived it
anyway, from `intent_pair_link`, `assignment_by_order`, `before_inferred` and `pair_source`.
MEASURED on the v9.3 run cohort, against the contract's own table:

    914 of 3,021 pairs (30.3%) across 86 of 100 papers carried a contradicting class
      638  explicit       exported as systematically_enumerated
      193  stated_series  exported as explicitly_discussed
       83  systematic     exported as explicitly_discussed

THE 914-NOT-1,604 TRAP, asserted below so nobody re-walks into it: two independent readers
reached 1,604 by counting the 690 `stated_series -> systematically_enumerated` rows as
violations. Those rows are contract-COMPLIANT. 914 + 690 = 1,604 is the wrong figure.

FIX 5, PRESENCE IS NOT AGREEMENT. The guards shipped before this patch prove a column EXISTS:

    pair_basis         had no column at all                  presence defect  (F6)
    unit_suspect       had no column at all                  presence defect  (Fix 2)
    enumeration_class  had a column, with the wrong value    VALUE defect     (Fix 4)

Nothing before Fix 5 could have caught the third. `IG.require_value_agreement` now rebuilds every
exported cell from the source record by a DECLARED transformation (`VALUE_SPEC`) and compares it
to what is on disk, so an undeclared rewrite of any column fails the export.

COVERAGE OF THE REAL CORPUS: all 120 structured records of the v9.3 run
(`data/v9_3_run/workspaces/*/out/*.json`) are covered -- 100 primary (`data/v9_3_run_cohort`) and
20 duplicate readings (`data/v9_3_run_cohort_dup`), proven here to be byte-identical copies of
the 120 originals. 3,461 pair rows, 314,951 cells, 0 disagreements.

Run:  python tests/test_v9_3_1_export_values.py
      pytest tests/test_v9_3_1_export_values.py -v
"""
from __future__ import annotations

import collections
import csv
import glob
import hashlib
import importlib.util
import json
import os
import shutil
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


IG = _load('v931_integrity_ev', os.path.join(V931, 'integrity.py'))
EXP = _load('v931_export_ev', os.path.join(V931, 'export_review_package.py'))

RUN_RAW = os.path.join(ROOT, 'data/v9_3_run')
RUN_COHORT = os.path.join(ROOT, 'data/v9_3_run_cohort')
DUP_COHORT = os.path.join(ROOT, 'data/v9_3_run_cohort_dup')
V92_COHORT = os.path.join(ROOT, 'data/v9_repr100')
RUN_KEY = os.path.join(RUN_COHORT, 'ANSWER_KEY_DO_NOT_SHIP.json')

#: Measured, and asserted below. Not a target: these are what the corpus holds today.
MEASURED = {
    'run_pairs': 3021, 'run_papers': 100, 'run_papers_with_a_pair': 97,
    'run_violations': 914, 'run_violation_papers': 86,
    'explicit_to_enumerated': 638, 'stated_series_to_explicit': 193,
    'systematic_to_explicit': 83,
    'compliant_stated_series': 690, 'the_trap': 1604,
    'dup_pairs': 440, 'dup_papers': 20,
    'v92_pairs': 2534,
    #: 96 declared columns after rule 9c-bis's five outcome fields were mapped (was 91 x 3021 =
    #: 274,911). 5,995 pairs over the three cohorts x 96 = 575,520 cells in all.
    'run_cells': 290016, 'n_columns': 96, 'all_cohort_cells': 575520,
}

#: The five columns rule 9c-bis adds, and the outcome field each one carries. The exporter's own
#: Fix 2 guard REFUSED any record carrying these fields until the map was extended, which
#: `tests/test_v9_3_1_outcomes.py::test_the_new_fields_are_blocked_by_the_exporter_until_its_map_is
#: _extended` proved rather than assumed.
NEW_OUTCOME_FIELDS = {
    'observed_direction_basis': 'observed_direction_basis',
    'direction_quote': 'outcome_direction_quote',
    'units_verbatim': 'units_verbatim',
    'value_before_normalised': 'values_before_normalised',
    'value_after_normalised': 'values_after_normalised',
}


def _raises(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except IG.IntegrityError as ex:
        return str(ex)
    except AssertionError as ex:
        return str(ex)
    raise AssertionError('expected an IntegrityError, got none')


def _pairs_of(cohort):
    """(paper_id, episode, pair) for every pair of a cohort, read-only."""
    out = []
    for f in sorted(glob.glob(os.path.join(cohort, 'workspaces/*/out/*__a.json'))):
        pid = os.path.basename(f).split('__')[0]
        rec = json.load(open(f))
        for ep in (rec.get('episodes') or []):
            for p in (ep.get('pair_changes') or []):
                out.append((pid, ep, p))
    assert out, 'no pairs under %s' % cohort
    return out


_EXPORT_CACHE = {}


def _export(cohort, expect_papers, key=None):
    """Export a cohort once per session into a temp dir and return (dir, rows)."""
    if cohort in _EXPORT_CACHE:
        return _EXPORT_CACHE[cohort]
    d = tempfile.mkdtemp(prefix='v931_export_values_')
    argv = sys.argv
    sys.argv = ['export_review_package.py', '--cohort', cohort, '--out', d,
                '--expect-papers', str(expect_papers)]
    if key:
        sys.argv += ['--answer-key', key]
    try:
        EXP.main()
    finally:
        sys.argv = argv
    with open(os.path.join(d, 'v9_2_all_pairs.csv'), newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    _EXPORT_CACHE[cohort] = (d, rows)
    return d, rows


# ===================== FIX 4: the contract's mapping, and only it ============================

def test_the_contract_mapping_is_the_one_in_the_contract():
    """CONTRACT.md rule 9e's table, verbatim. If the contract moves, this test moves with it."""
    assert IG.ENUMERATION_CLASS_BY_PAIR_BASIS == {
        'explicit': 'explicitly_discussed',
        'stated_series': 'systematically_enumerated',
        'systematic': 'systematically_enumerated',
    }
    for basis, want in IG.ENUMERATION_CLASS_BY_PAIR_BASIS.items():
        assert EXP.enumeration_class({'pair_basis': basis}) == want


def test_the_class_ignores_every_input_the_re_derivation_used():
    """A pair whose every re-derivation input points the other way still follows `pair_basis`.

    This is the defect in one assertion: the old function read `assignment_by_order`,
    `before_inferred`, `intent_pair_link` and `pair_source`. None of them may move the class.
    """
    p = {'pair_basis': 'explicit', 'assignment_by_order': True, 'before_inferred': True,
         'intent_pair_link': 'series_context', 'pair_source': 'table'}
    ep = {'intent_pair_link': 'series_context'}
    assert EXP.enumeration_class(p) == 'explicitly_discussed'
    assert EXP.legacy_derived_enumeration_class(p, ep) == 'systematically_enumerated', \
        'the legacy derivation must demonstrably disagree, or this test proves nothing'


def test_the_episode_cannot_reintroduce_the_fallback():
    """`enumeration_class` accepts an episode and must ignore it."""
    p = {'pair_basis': 'systematic'}
    assert (EXP.enumeration_class(p)
            == EXP.enumeration_class(p, {'intent_pair_link': 'explicit_reference'})
            == 'systematically_enumerated')


def test_a_cohort_without_pair_basis_is_unavailable_not_proxied():
    """v9.2 and earlier record no `pair_basis`. The honest class is 'unavailable', not a guess."""
    assert EXP.enumeration_class({}) == IG.ENUMERATION_CLASS_UNAVAILABLE
    assert EXP.enumeration_class({'pair_basis': ''}) == IG.ENUMERATION_CLASS_UNAVAILABLE
    assert EXP.enumeration_class({'pair_basis': None}) == IG.ENUMERATION_CLASS_UNAVAILABLE
    assert 'unavailable' in IG.ENUMERATION_CLASS_UNAVAILABLE


def test_the_measured_914_reproduces_from_the_run_cohort():
    """The headline, recomputed from the submissions rather than quoted."""
    trip = [(pid, p.get('pair_basis'), EXP.enumeration_class(p),
             EXP.legacy_derived_enumeration_class(p, ep)) for pid, ep, p in _pairs_of(RUN_COHORT)]
    assert len(trip) == MEASURED['run_pairs']
    # 97, not 100: three cohort papers yield episodes but no directed pair (contract rule 9e row
    # four -- a stated series with no established parent). The paper count is still 100.
    assert len({t[0] for t in trip}) == MEASURED['run_papers_with_a_pair']
    viol = [t for t in trip if t[1] and t[2] != t[3]]
    assert len(viol) == MEASURED['run_violations'], len(viol)
    assert len({t[0] for t in viol}) == MEASURED['run_violation_papers']
    d = collections.Counter('%s->%s' % (t[1], t[2]) for t in viol)
    assert d['explicit->explicitly_discussed'] == MEASURED['explicit_to_enumerated']
    assert d['stated_series->systematically_enumerated'] == MEASURED['stated_series_to_explicit']
    assert d['systematic->systematically_enumerated'] == MEASURED['systematic_to_explicit']


def test_the_1604_trap_is_not_the_violation_count():
    """690 `stated_series -> systematically_enumerated` rows are COMPLIANT. Two readers counted
    them as violations and reached 1,604. The figure is 914."""
    trip = [(p.get('pair_basis'), EXP.enumeration_class(p),
             EXP.legacy_derived_enumeration_class(p, ep)) for _, ep, p in _pairs_of(RUN_COHORT)]
    compliant_ss = [t for t in trip if t[0] == 'stated_series' and t[1] == t[2]]
    assert len(compliant_ss) == MEASURED['compliant_stated_series']
    for t in compliant_ss:
        assert t[1] == 'systematically_enumerated' == t[2]
        assert IG.ENUMERATION_CLASS_BY_PAIR_BASIS[t[0]] == t[1], 'a compliant row is not a defect'
    viol = len([t for t in trip if t[0] and t[1] != t[2]])
    assert viol + len(compliant_ss) == MEASURED['the_trap']
    assert viol == MEASURED['run_violations'] != MEASURED['the_trap']


def test_pair_basis_must_be_total_or_wholly_absent_never_mixed():
    """A partially populated required field would blend two definitions in one column."""
    assert IG.require_pair_basis_total(100, 0, 'x') == 'v9_3_pair_basis_present'
    assert IG.require_pair_basis_total(100, 100, 'x') == 'legacy_pre_pair_basis'
    msg = _raises(IG.require_pair_basis_total, 100, 1, 'x')
    assert 'REQUIRED on every pair' in msg
    assert IG.require_pair_basis_total(100, 1, 'x', max_missing=1).endswith('partial_declared')


def test_an_unknown_pair_basis_value_is_an_error_not_a_fall_through():
    """The mapping is 'fixed and total'; a new vocabulary item must stop the export, because the
    alternative is a silent fall-through to 'unclear' -- a re-derivation by another name."""
    IG.require_enumeration_mapping(['explicit', 'stated_series', 'systematic', None, ''], 'x')
    msg = _raises(IG.require_enumeration_mapping, ['explicit', 'series_context'], 'x')
    assert 'series_context' in msg and 'fixed and total' in msg
    assert EXP.enumeration_class({'pair_basis': 'series_context'}) is None, \
        'an unmapped value must be None (and so fail the value check), never a guessed class'


def test_the_v9_2_cohort_cannot_be_restratified_at_all():
    """Every v9.2 pair lacks `pair_basis`, so the 98%-applicable / 79%-firm bands computed on the
    derived field are UNAVAILABLE -- not corrected, not back-filled."""
    prs = _pairs_of(V92_COHORT)
    assert len(prs) == MEASURED['v92_pairs']
    assert all(p.get('pair_basis') is None for _, _, p in prs)
    assert IG.require_pair_basis_total(len(prs), len(prs), 'v9.2') == 'legacy_pre_pair_basis'
    assert all(EXP.enumeration_class(p) == IG.ENUMERATION_CLASS_UNAVAILABLE for _, _, p in prs)


def test_the_restratification_report_states_the_old_and_the_new():
    r = EXP.enumeration_restratification(
        {pid: json.load(open(f)) for f, pid in
         [(f, os.path.basename(f).split('__')[0])
          for f in sorted(glob.glob(os.path.join(RUN_COHORT, 'workspaces/*/out/*__a.json')))]})
    assert r['n_pairs_reclassified'] == MEASURED['run_violations']
    assert r['old_derived_class'] != r['new_contract_class'], 'old and new must be reported BOTH'
    assert r['new_contract_class']['explicitly_discussed'] == 1197
    assert r['old_derived_class']['explicitly_discussed'] == 835
    assert r['restratifiable'] is True


# ===================== FIX 5: value agreement ================================================

def test_every_exported_column_is_declared_with_its_transformation():
    """A column that is compared against nothing is an undeclared transformation."""
    IG.require_columns(list(EXP.PAIR_COLS), list(EXP.VALUE_SPEC), 'VALUE_SPEC vs PAIR_COLS')
    undeclared = sorted(set(EXP.PAIR_COLS) - set(EXP.VALUE_SPEC))
    assert not undeclared, undeclared
    for col, (src, field, tf) in EXP.VALUE_SPEC.items():
        assert src in ('pair', 'episode', 'pair_or_episode', 'record', 'key', 'meta',
                       'answer_key'), (col, src)
        assert tf in ('identity', 'tok', 'join', 'level_text', 'level_quote',
                      'enum_map') or tf.startswith('count:'), (col, tf)


def test_the_run_export_agrees_with_its_source_records_cell_by_cell():
    d, rows = _export(RUN_COHORT, MEASURED['run_papers'])
    va = json.load(open(os.path.join(d, '_value_agreement.json')))
    assert va['n_rows'] == MEASURED['run_pairs']
    assert va['n_disagreements'] == 0, va['disagreements_by_column']
    assert va['n_cells_compared'] == MEASURED['run_cells'], va['n_cells_compared']
    assert va['n_cells_compared'] == MEASURED['run_pairs'] * MEASURED['n_columns']


def test_the_duplicate_readings_are_verified_too():
    """The other 20 of the 120 structured records."""
    d, rows = _export(DUP_COHORT, MEASURED['dup_papers'], key=RUN_KEY)
    va = json.load(open(os.path.join(d, '_value_agreement.json')))
    assert va['n_rows'] == MEASURED['dup_pairs'] == len(rows)
    assert va['n_disagreements'] == 0, va['disagreements_by_column']


def test_all_120_run_records_are_covered_by_the_two_cohorts():
    """The cohorts are byte-identical copies, so verifying them verifies the originals."""
    def sha(p):
        return hashlib.sha256(open(p, 'rb').read()).hexdigest()
    orig = sorted(sha(f) for f in glob.glob(os.path.join(RUN_RAW, 'workspaces/*/out/*.json'))
                  if not f.endswith('.meta.json'))
    copies = sorted(sha(f) for d in (RUN_COHORT, DUP_COHORT)
                    for f in glob.glob(os.path.join(d, 'workspaces/*/out/*__a.json')))
    assert len(orig) == 120, len(orig)
    assert orig == copies, 'the cohort copies are not byte-identical to the run output'


def test_the_class_in_the_csv_is_the_class_the_contract_gives():
    _, rows = _export(RUN_COHORT, MEASURED['run_papers'])
    bad = [r for r in rows
           if r['enumeration_class'] != IG.ENUMERATION_CLASS_BY_PAIR_BASIS[r['pair_basis']]]
    assert not bad, bad[:3]
    assert collections.Counter(r['enumeration_class'] for r in rows) == collections.Counter(
        {'systematically_enumerated': 1824, 'explicitly_discussed': 1197})


def test_the_export_is_otherwise_byte_for_byte_what_it_was():
    """The patched exporter must reproduce the previous output EXCEPT where a fix is intended."""
    frozen = os.path.join(ROOT, 'data/v9_3_1/export_v93_run/v9_2_all_pairs.csv')
    if not os.path.exists(frozen):
        return
    _, new = _export(RUN_COHORT, MEASURED['run_papers'])
    with open(frozen, newline='', encoding='utf-8') as fh:
        rd = csv.DictReader(fh)
        header, old = list(rd.fieldnames), {r['pair_uid']: r for r in rd}
    # Rule 9c-bis ADDS five columns and changes no other column's position. Strike the five and
    # the header must be the frozen one, in order -- a column reordered or renamed still fails.
    new_header = list(new[0])
    added = sorted(NEW_OUTCOME_FIELDS.values())
    assert sorted(set(new_header) - set(header)) == added, sorted(set(new_header) - set(header))
    assert [c for c in new_header if c not in added] == header, \
        'the schema changed beyond the five added columns; only values were meant to'
    diff = collections.Counter()
    for r in new:
        o = old[r['pair_uid']]
        for c in header:
            if o[c] != r[c]:
                diff[c] += 1
    assert dict(diff) == {'enumeration_class': MEASURED['run_violations']}, dict(diff)
    # Every TOKEN of the five is empty on this cohort: no v9.3 record could carry these fields,
    # because the exporter refused such a record until now. The extension added columns; it
    # rewrote nothing. (The CELL is not '': a two-outcome pair exports ' || ', two empty tokens
    # index-aligned with its two endpoints -- which is what keeps endpoint k on column k.)
    populated = [(r['pair_uid'], c) for r in new for c in added
                 if any(t.strip() for t in r[c].split(' || '))]
    assert not populated, populated[:5]
    assert [r for r in new if r['units_verbatim'] == ' || '], \
        'the empty-token join itself must be exported, or the alignment promise is void'


def test_the_joins_are_reversible_and_index_aligned():
    d, _ = _export(RUN_COHORT, MEASURED['run_papers'])
    j = json.load(open(os.path.join(d, '_join_and_cosmetic_audit.json')))
    assert j['asserted']['source_values_containing_the_delimiter'] == 0
    assert j['asserted']['outcome_join_misalignments'] == 0
    assert j['asserted']['constraints_text_quote_misalignments'] == 0


def test_the_cosmetic_findings_are_reported_and_not_repaired():
    """Footnote letters ride in value fields as strings. They are COUNTED, never rewritten:
    repairing a transcribed value at export is the silent transformation this workstream exists
    to prevent."""
    d, _ = _export(RUN_COHORT, MEASURED['run_papers'])
    j = json.load(open(os.path.join(d, '_join_and_cosmetic_audit.json')))
    rep = j['reported_not_asserted']
    assert rep['value_tokens_with_a_trailing_footnote_letter']['values_after'] == 30
    assert rep['value_tokens_with_a_trailing_footnote_letter']['values_before'] == 2
    assert sum(rep['value_tokens_that_are_not_plain_numbers'].values()) == 3068
    assert rep['cells_with_a_repeated_identical_token']['units'] > 0, \
        'repeated tokens are legitimate (one per outcome) and must be reported, not suppressed'


def test_a_repeated_token_is_one_per_outcome_not_a_duplication_bug():
    """`nM || nM || nM` on a three-endpoint pair is correct, and the count proves it."""
    _, rows = _export(RUN_COHORT, MEASURED['run_papers'])
    checked = 0
    for r in rows:
        if r['units'] and ' || ' in r['units'] and len(set(r['units'].split(' || '))) == 1:
            assert len(r['units'].split(' || ')) == int(r['n_outcomes'])
            checked += 1
    assert checked > 100, checked


# ============ RULE 9c-bis: the five new outcome fields, and the three-field unit guard ========
#
# `units` and `units_verbatim` are DIFFERENT BY DESIGN: `units` carries the CORRECTED,
# machine-readable unit and `units_verbatim` the unit AS PRINTED. A cell where they disagree is
# CORRECT. The defect is a disagreement with no `unit_suspect: true`, and workstream B measured
# that at 0 of 5,081 outcomes on the v9.3 run ONLY because nothing could carry `units_verbatim`
# until the exporter's map was extended -- of the 556 `unit_suspect` outcomes, 387 put a whole
# sentence in `units`, 94 the damaged unit itself, and 0 a corrected machine-readable unit. A
# guard whose only evidence is a corpus that cannot exercise it is not proven, so it is exercised
# here on a SYNTHETIC record, and on an injected mutation, before real data arrives.


def _synthetic(outcomes, **pair):
    """One paper, one episode, one pair, with the outcomes given.

    No cohort on disk: `export_pairs` and `verify_value_agreement` both take records directly, so
    a synthetic record runs the REAL export path (the same row builder, the same declared
    transforms, the same CSV read back off disk) without touching a frozen cohort.
    """
    p = dict({'before': '1', 'after': '2', 'pair_basis': 'explicit', 'outcomes': outcomes}, **pair)
    return {'doc_1': {'paper_note': None,
                      'episodes': [{'episode_id': 'e0', 'pair_changes': [p]}]}}


def _export_synthetic(records):
    csvp = os.path.join(tempfile.mkdtemp(prefix='v931_synth_'), 'v9_2_all_pairs.csv')
    EXP.export_pairs(records, {}, {}, csvp)
    return csvp


def _one_row(csvp):
    with open(csvp, newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1, len(rows)
    return rows[0]


def test_the_five_new_outcome_fields_are_mapped_with_a_declared_transform():
    """Each is an outcome field, so each is the index-aligned ' || ' join over `outcomes[]` -- the
    same transform `units` and `values_before` already declare, and the reason the exported cell
    for endpoint k lines up with endpoint k of every other outcome column."""
    for field, col in NEW_OUTCOME_FIELDS.items():
        assert EXP.OUTCOME_FIELD_MAP.get(field) == col, field
        assert EXP.VALUE_SPEC[col] == ('pair', field, 'join'), (col, EXP.VALUE_SPEC.get(col))
        assert col in EXP.PAIR_COLS, col
    # The verbatim values keep THEIR transform: nothing re-pointed them at the normalised field.
    assert EXP.VALUE_SPEC['values_before'] == ('pair', 'value_before', 'join')
    assert EXP.VALUE_SPEC['values_after'] == ('pair', 'value_after', 'join')


def test_a_record_carrying_the_five_fields_now_exports_at_all():
    """The blocker itself: the exporter's Fix 2 guard refused such a record outright."""
    row = _one_row(_export_synthetic(_synthetic([
        {'endpoint': 'IC50', 'value_before': '1', 'value_after': '2', 'units': 'nM',
         'units_verbatim': 'nM', 'observed_direction': 'increase',
         'observed_direction_basis': 'measured_values', 'direction_quote': '',
         'value_before_normalised': 1, 'value_after_normalised': 2}])))
    assert row['n_outcomes'] == '1'
    assert row['observed_direction_basis'] == 'measured_values'


def test_a_corrected_unit_exports_both_forms_and_the_disagreement_is_not_a_defect():
    """units=uM vs units_verbatim=mM with unit_suspect=true is a CORRECTION. Value agreement must
    read 0 disagreements -- each column is rebuilt from its OWN source field, so nothing compares
    the corrected unit against the printed one -- and the unit audit must count it as a flagged
    correction rather than failing on it."""
    recs = _synthetic([
        {'endpoint': 'MCF7 IC50', 'value_before': '30', 'value_after': '7.07',
         'units': 'uM', 'units_verbatim': 'mM', 'unit_suspect': True,
         'observed_direction': 'decrease', 'observed_direction_basis': 'measured_values'},
        {'endpoint': 'HeLa IC50', 'value_before': '1', 'value_after': '2', 'units': 'nM',
         'observed_direction': 'increase', 'observed_direction_basis': 'author_qualitative',
         'direction_quote': 'compound 2 was markedly less potent than compound 1'},
    ])
    csvp = _export_synthetic(recs)
    row = _one_row(csvp)
    assert row['units'] == 'uM || nM', row['units']
    assert row['units_verbatim'] == 'mM || ', repr(row['units_verbatim'])
    assert row['outcome_unit_suspect'] == 'True || ', repr(row['outcome_unit_suspect'])
    assert row['observed_direction_basis'] == 'measured_values || author_qualitative'
    assert row['outcome_direction_quote'] == \
        ' || compound 2 was markedly less potent than compound 1'
    assert row['n_outcomes_unit_suspect'] == '1'
    va = EXP.verify_value_agreement(recs, {}, {}, csvp)
    assert va['n_disagreements'] == 0, va['disagreements_by_column']
    u = EXP.audit_unit_corrections(csvp)
    assert u['asserted']['outcomes_with_a_corrected_unit_and_no_flag'] == 0
    assert u['reported_not_asserted']['outcomes_with_a_flagged_unit_correction'] == 1


def test_the_normalised_values_sit_beside_the_verbatim_ones_and_repair_neither():
    """3,068 value tokens in this corpus are not plain numbers, which is exactly why a separate
    normalised field exists. The verbatim pair must come through UNTOUCHED: repairing a
    transcribed value at export is the silent transformation this workstream exists to prevent."""
    recs = _synthetic([
        {'endpoint': 'Ki', 'value_before': '6.9 +/- 0.3', 'value_after': '140.0 (98.9-198)',
         'units': 'nM', 'units_verbatim': 'nM', 'observed_direction': 'increase',
         'observed_direction_basis': 'measured_values',
         'value_before_normalised': 6.9, 'value_after_normalised': 140.0},
        {'endpoint': 'cell IC50', 'value_before': 'NSb', 'value_after': '>20',
         'units': 'uM', 'units_verbatim': 'uM', 'observed_direction': 'not_determined',
         'observed_direction_basis': 'measured_values'},
    ])
    csvp = _export_synthetic(recs)
    row = _one_row(csvp)
    assert row['values_before'] == '6.9 +/- 0.3 || NSb', row['values_before']
    assert row['values_after'] == '140.0 (98.9-198) || >20', row['values_after']
    assert row['values_before_normalised'] == '6.9 || ', repr(row['values_before_normalised'])
    assert row['values_after_normalised'] == '140.0 || ', repr(row['values_after_normalised'])
    va = EXP.verify_value_agreement(recs, {}, {}, csvp)
    assert va['n_disagreements'] == 0, va['disagreements_by_column']


def test_mutation_a_corrected_unit_without_its_flag_is_caught():
    """INJECTED MUTATION, the guard's reason for existing: the same corrected unit with
    `unit_suspect` absent. A silent correction then reaches the reviewer looking exactly like a
    faithful transcription."""
    recs = _synthetic([
        {'endpoint': 'IC50', 'value_before': '1', 'value_after': '2',
         'units': 'uM', 'units_verbatim': 'mM', 'observed_direction': 'increase',
         'observed_direction_basis': 'measured_values'}])
    csvp = _export_synthetic(recs)
    msg = _raises(EXP.audit_unit_corrections, csvp)
    assert 'unit_suspect' in msg and '9c-bis' in msg, msg
    # and the same record with the flag passes, so the guard separates the two cases
    recs['doc_1']['episodes'][0]['pair_changes'][0]['outcomes'][0]['unit_suspect'] = True
    u = EXP.audit_unit_corrections(_export_synthetic(recs))
    assert u['asserted']['outcomes_with_a_corrected_unit_and_no_flag'] == 0


def test_mutation_overwriting_the_printed_unit_with_the_corrected_one_is_caught():
    """INJECTED MUTATION, the other direction: an exporter that makes the two columns agree erases
    the evidence of WHAT was wrong, which is the whole content of `units_verbatim`. The value
    check must catch it -- it is the same shape as the rewritten cell of Fix 4."""
    recs = _synthetic([
        {'endpoint': 'IC50', 'value_before': '1', 'value_after': '2', 'units': 'uM',
         'units_verbatim': 'mM', 'unit_suspect': True, 'observed_direction': 'increase',
         'observed_direction_basis': 'measured_values'}])
    csvp = _export_synthetic(recs)
    with open(csvp, newline='', encoding='utf-8') as fh:
        rd = csv.DictReader(fh)
        header, rows = list(rd.fieldnames), list(rd)
    rows[0]['units_verbatim'] = rows[0]['units']        # the mutation
    with open(csvp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        for r in rows: w.writerow(r)
    msg = _raises(EXP.verify_value_agreement, recs, {}, {}, csvp)
    assert 'units_verbatim' in msg, msg


def test_mutation_dropping_a_new_field_from_the_map_blocks_its_record_again():
    """INJECTED MUTATION, one field at a time: remove the mapping and the exporter must refuse the
    record rather than write a CSV with the field erased. This is the guard that found
    `unit_suspect`, re-proved for each of the five."""
    for field, col in NEW_OUTCOME_FIELDS.items():
        real = dict(EXP.OUTCOME_FIELD_MAP)
        try:
            EXP.OUTCOME_FIELD_MAP.pop(field)
            recs = _synthetic([{'endpoint': 'IC50', field: 'x'}])
            out = os.path.join(tempfile.mkdtemp(prefix='v931_synth_'), 'p.csv')
            msg = _raises(EXP.export_pairs, recs, {}, {}, out)
            assert field in msg and 'extrasaction' in msg, (field, msg)
        finally:
            EXP.OUTCOME_FIELD_MAP.clear()
            EXP.OUTCOME_FIELD_MAP.update(real)
    assert len(EXP.OUTCOME_FIELD_MAP) == 29, len(EXP.OUTCOME_FIELD_MAP)


def test_the_unit_guard_reads_zero_on_the_real_cohort_and_says_why():
    """On the v9.3 run the guard necessarily reads 0: not one record carries `units_verbatim`,
    because the exporter refused such a record until now. Asserted here so the 0 is understood as
    'nothing could exercise it yet', never as 'measured clean'."""
    d, _ = _export(RUN_COHORT, MEASURED['run_papers'])
    u = json.load(open(os.path.join(d, '_unit_correction_audit.json')))
    assert u['asserted']['outcomes_with_a_corrected_unit_and_no_flag'] == 0
    assert u['reported_not_asserted']['outcomes_with_a_flagged_unit_correction'] == 0
    assert u['reported_not_asserted']['outcome_rows_read'] == 5081, \
        u['reported_not_asserted']['outcome_rows_read']
    # 556 unit_suspect outcomes, not one of them recording the printed form it corrected.
    assert u['reported_not_asserted']['outcomes_flagged_with_no_printed_form_recorded'] == 556


# ===================== MUTATIONS =============================================================

def test_mutation_restoring_the_re_derivation_is_caught():
    """Injected mutation: put the deleted re-derivation back. The export's own value check must
    fail, on the real cohort, and name `enumeration_class`."""
    recs = {os.path.basename(f).split('__')[0]: json.load(open(f))
            for f in sorted(glob.glob(os.path.join(RUN_COHORT, 'workspaces/*/out/*__a.json')))}
    d = tempfile.mkdtemp(prefix='v931_mut_rederive_')
    keyidx = EXP.answer_key(RUN_KEY)
    meta = {p: {} for p in recs}
    orig = EXP.enumeration_class
    try:
        EXP.enumeration_class = lambda p, ep=None: EXP.legacy_derived_enumeration_class(
            p, ep or {})
        csvp = os.path.join(d, 'v9_2_all_pairs.csv')
        EXP.export_pairs(recs, meta, keyidx, csvp)
    finally:
        EXP.enumeration_class = orig
    msg = _raises(EXP.verify_value_agreement, recs, meta, keyidx, csvp)
    assert 'enumeration_class' in msg, msg[:400]
    with open(csvp, newline='', encoding='utf-8') as fh:
        n = sum(1 for r in csv.DictReader(fh)
                if r['enumeration_class'] != IG.ENUMERATION_CLASS_BY_PAIR_BASIS[r['pair_basis']])
    assert n == MEASURED['run_violations'], n


def test_mutation_a_single_rewritten_cell_is_caught():
    """Injected mutation: one cell of 274,911, rewritten after the export. Presence checks see
    nothing; value agreement must fail and name the column."""
    d, _ = _export(RUN_COHORT, MEASURED['run_papers'])
    src = os.path.join(d, 'v9_2_all_pairs.csv')
    tmp = os.path.join(tempfile.mkdtemp(prefix='v931_mut_cell_'), 'v9_2_all_pairs.csv')
    with open(src, newline='', encoding='utf-8') as fh:
        rd = csv.DictReader(fh)
        header, rows = list(rd.fieldnames), list(rd)
    rows[7]['change_quote'] = (rows[7]['change_quote'] or '') + ' [REWRITTEN]'
    with open(tmp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    recs = {os.path.basename(f).split('__')[0]: json.load(open(f))
            for f in sorted(glob.glob(os.path.join(RUN_COHORT, 'workspaces/*/out/*__a.json')))}
    msg = _raises(EXP.verify_value_agreement, recs, {p: {} for p in recs},
                  EXP.answer_key(RUN_KEY), tmp)
    assert 'change_quote' in msg, msg[:400]


def test_mutation_swapping_parent_and_product_structures_is_caught():
    """Injected mutation: the answer-key lookups crossed over. Both columns stay populated and
    every presence check passes; only a value comparison keyed on the pair's own label sees it."""
    recs = {os.path.basename(f).split('__')[0]: json.load(open(f))
            for f in sorted(glob.glob(os.path.join(RUN_COHORT, 'workspaces/*/out/*__a.json')))[:12]}
    keyidx = EXP.answer_key(RUN_KEY)
    meta = {p: {} for p in recs}
    d = tempfile.mkdtemp(prefix='v931_mut_swap_')
    csvp = os.path.join(d, 'v9_2_all_pairs.csv')
    orig = EXP.smiles_for
    try:
        EXP.smiles_for = lambda k, pid, label: orig(k, pid, label)
        EXP.export_pairs(recs, meta, keyidx, csvp)
        # now rewrite the two columns, swapped, exactly as a crossed-over row builder would
        with open(csvp, newline='', encoding='utf-8') as fh:
            rd = csv.DictReader(fh)
            header, rows = list(rd.fieldnames), list(rd)
        swapped = 0
        for r in rows:
            if r['parent_smiles'] != r['product_smiles']:
                r['parent_smiles'], r['product_smiles'] = r['product_smiles'], r['parent_smiles']
                swapped += 1
        with open(csvp, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=header)
            w.writeheader()
            for r in rows:
                w.writerow(r)
    finally:
        EXP.smiles_for = orig
    assert swapped > 50, swapped
    msg = _raises(EXP.verify_value_agreement, recs, meta, keyidx, csvp)
    assert 'parent_smiles' in msg and 'product_smiles' in msg, msg[:400]


def test_mutation_an_undeclared_new_column_cannot_ship():
    """Injected mutation: a column added to the export without saying where its value comes from.
    The export must refuse it rather than ship a field nobody can trace."""
    d = tempfile.mkdtemp(prefix='v931_mut_undecl_')
    csvp = os.path.join(d, 'x.csv')
    with open(csvp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['pair_uid', 'a', 'mystery_score'])
        w.writeheader()
        w.writerow({'pair_uid': 'p/e0/p0', 'a': '1', 'mystery_score': '0.97'})
    msg = _raises(IG.require_value_agreement, csvp, {'p/e0/p0': {'a': 1}}, 'undeclared')
    assert 'mystery_score' in msg and 'compared against nothing' in msg
    # declaring it explicitly is the only way through
    assert IG.require_value_agreement(csvp, {'p/e0/p0': {'a': 1}}, 'declared',
                                      declared=['mystery_score'])['n_disagreements'] == 0


def test_mutation_a_dropped_row_is_caught_by_the_1_to_1_check():
    d = tempfile.mkdtemp(prefix='v931_mut_rows_')
    csvp = os.path.join(d, 'x.csv')
    with open(csvp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['pair_uid', 'a'])
        w.writeheader()
        w.writerow({'pair_uid': 'p/e0/p0', 'a': '1'})
    msg = _raises(IG.require_value_agreement, csvp,
                  {'p/e0/p0': {'a': 1}, 'p/e0/p1': {'a': 2}}, 'rows')
    assert 'do not correspond 1:1' in msg and 'p/e0/p1' in msg


def test_mutation_the_latent_constraints_misalignment_is_caught_if_it_ever_fires():
    """Injected mutation: a constraints item with a quote and no text.

    `lvl_text` drops an empty item (`if x`) while `lvl_quote` keeps it as an empty token
    (`x or ''`), so the text and quote columns would stop lining up -- the export's own docstring
    promises they line up. MEASURED: 246 constraint items across all three cohorts, 0 with empty
    text, so the asymmetry has never fired on real data. The alignment check makes it impossible
    for it to fire silently."""
    con = [{'text': 'keep clearance low', 'quote': 'clearance was kept low'},
           {'text': '', 'quote': 'and solubility above 100 uM'},
           {'text': 'retain potency', 'quote': 'potency was retained'}]
    txt, qt = EXP.lvl_text(con), EXP.lvl_quote(con)
    assert len(txt.split(' || ')) == 2 and len(qt.split(' || ')) == 3, (txt, qt)
    d = tempfile.mkdtemp(prefix='v931_mut_align_')
    csvp = os.path.join(d, 'v9_2_all_pairs.csv')
    with open(csvp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['pair_uid', 'n_outcomes', 'constraints_text',
                                           'constraints_quote', 'values_before', 'values_after'])
        w.writeheader()
        w.writerow({'pair_uid': 'p/e0/p0', 'n_outcomes': 0, 'constraints_text': txt,
                    'constraints_quote': qt, 'values_before': '', 'values_after': ''})
    msg = _raises(EXP.audit_join_integrity, {'p': {'episodes': []}}, csvp)
    assert 'not index-aligned' in msg and 'text_tokens=2 quote_tokens=3' in msg


def test_mutation_a_delimiter_inside_a_source_value_breaks_reversibility():
    """Injected mutation: an extractor quote that itself contains ' || '. Splitting the exported
    cell then yields more tokens than there are outcomes and every later token is attributed to
    the wrong endpoint."""
    rec = {'episodes': [{'pair_changes': [{'change_quote': 'left || right'}]}]}
    msg = _raises(EXP.audit_join_integrity, {'doc_x': rec}, os.devnull)
    assert 'contain the join delimiter' in msg and 'left || right' in msg


def test_mutation_removing_the_value_check_is_caught_by_this_suite():
    """Injected mutation: make require_value_agreement permissive. The tests above must then fail,
    so the guard is load-bearing and not decorative."""
    # NOTE the exporter imports integrity under its own module name, so the guard that has to
    # be mutated is EXP.IG's, not this module's copy.
    orig = EXP.IG.require_value_agreement
    try:
        EXP.IG.require_value_agreement = lambda *a, **kw: {'n_rows': 0, 'n_disagreements': 0}
        try:
            test_mutation_a_single_rewritten_cell_is_caught()
        except AssertionError:
            return
        raise AssertionError('MUTATION SURVIVED: a rewritten cell passed a permissive check')
    finally:
        EXP.IG.require_value_agreement = orig


def test_mutation_the_source_still_has_no_re_derivation_in_the_export_path():
    """Static guard: the row builder must not call the legacy derivation, and the legacy function
    must not be reachable from any exported column."""
    src = open(os.path.join(V931, 'export_review_package.py'), encoding='utf-8').read()
    assert "'enumeration_class': enumeration_class(p)," in src
    assert "'enumeration_class': enumeration_class(p, ep)," not in src
    body = src.split('def legacy_derived_enumeration_class')[0]
    assert 'intent_pair_link_quote' in body  # the column exists ...
    assert "link in ('explicit_reference'" not in body, \
        'the re-derivation is back above the legacy marker'
    assert 'ENUMERATION_CLASS_BY_PAIR_BASIS' in src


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
