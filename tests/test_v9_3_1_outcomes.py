#!/usr/bin/env python3
"""Regression suite for the v9.3.1 numerical axis -- `experiments/covalentformer/v9_3_1/outcome_semantics.py`.

WHAT THE AUDIT MEASURED. 200 pairs, 10 blinded auditors, every record checked against its source
PDF (`data/v9_3_audit200/AUDIT_CONSOLIDATED_200.csv`, recomputed below rather than quoted):

    numeric_direction   15 bad / 175 ok / 10 unknown   92.1% of checkable  <- the weakest axis
    numeric_units        8 bad / 141 ok / 51 unknown   94.6% of checkable
    numeric_values       1 bad / 147 ok / 52 unknown   99.3% of checkable

Values are near-perfect WHEN PRESENT, so this round is not about reading numbers better. It is
about four semantic holes the contract never covered, each found independently by several auditors.

HOW EACH FIX IS PROVEN. Every check below comes in a PAIR: a record the contract now requires,
asserted clean, and a MUTATION of that same record -- the defect as it actually appears in the
corpus -- asserted caught, by code. A check that cannot be made to fail is not a check.

THE SECOND HALF IS MEASUREMENT, NOT ASSERTION. `test_corpus_*` run the module over
`data/v9_3_run_export/v9_2_source_records.jsonl` (100 papers / 3,021 pairs / 5,081 outcomes) and
print the before/after counts. The thresholds asserted are floors taken from the measured corpus,
so a future change that quietly stops detecting something turns the suite red.

Run:  python tests/test_v9_3_1_outcomes.py
      pytest tests/test_v9_3_1_outcomes.py -v
"""
from __future__ import annotations

import collections
import copy
import csv
import importlib.util
import json
import glob
import re
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V931 = os.path.join(ROOT, 'experiments/covalentformer/v9_3_1')
SRC = os.path.join(ROOT, 'data/v9_3_run_export/v9_2_source_records.jsonl')
AUDIT = os.path.join(ROOT, 'data/v9_3_audit200/AUDIT_CONSOLIDATED_200.csv')


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


OS_ = _load('outcome_semantics', os.path.join(V931, 'outcome_semantics.py'))


def codes(findings):
    return sorted(f.code for f in findings)


def errors(findings):
    return sorted(f.code for f in findings if f.severity == 'error')


# A record that satisfies every new rule. Each mutation test starts from a copy of one of these.
CLEAN_MEASURED = {
    'endpoint': 'JNK3 inhibition IC50', 'value_before': '892', 'value_after': '614',
    'units': 'nM', 'observed_direction': 'decrease',
    'observed_direction_basis': 'measured_values',
    'desired_direction': 'decrease', 'objective_met': None, 'source': 'table',
}
CLEAN_QUALITATIVE = {
    'endpoint': 'whole-cell ELISA IC50', 'value_before': None, 'value_after': None,
    'units': None, 'observed_direction': 'unchanged',
    'observed_direction_basis': 'author_qualitative',
    'direction_quote': 'possessed potency in the same range as amide 7',
    'desired_direction': 'decrease', 'objective_met': False,
    'objective_met_basis': 'author_stated', 'source': 'prose',
}
CLEAN_NOT_DETERMINED = {
    'endpoint': 'p-ERK cellular inhibition IC50, PC-9 cells',
    'value_before': None, 'value_after': None, 'units': None,
    'observed_direction': 'not_determined', 'desired_direction': 'decrease',
    'objective_met': False, 'objective_met_basis': 'author_stated', 'source': 'prose',
    'note': "'no further benefit in p-ERK inhibition capability was observed in both 9f and 9g'; "
            "Table 1 did not survive the packet, so no value can be recorded.",
}


# =============================================================================================
# 0. The baseline the whole round rests on, recomputed from the audit table
# =============================================================================================

def test_audit_numbers_are_what_this_round_was_built_on():
    with open(AUDIT, newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 200, len(rows)
    got = {ax: collections.Counter(r[ax] for r in rows)
           for ax in ('numeric_direction', 'numeric_units', 'numeric_values')}
    assert got['numeric_direction'] == {'ok': 175, 'bad': 15, 'unknown': 10}, got
    assert got['numeric_units'] == {'ok': 141, 'unknown': 51, 'bad': 8}, got
    assert got['numeric_values'] == {'ok': 147, 'unknown': 52, 'bad': 1}, got
    print('audit: direction %d bad / %d checkable; units %d/%d; values %d/%d'
          % (got['numeric_direction']['bad'],
             got['numeric_direction']['bad'] + got['numeric_direction']['ok'],
             got['numeric_units']['bad'],
             got['numeric_units']['bad'] + got['numeric_units']['ok'],
             got['numeric_values']['bad'],
             got['numeric_values']['bad'] + got['numeric_values']['ok']))


# =============================================================================================
# 1a. "unchanged" has a tolerance, and it is stated
# =============================================================================================

def test_unchanged_within_tolerance_is_clean():
    """doc_98319/e3/p8: 0.85 -> 0.75 (1.13x) recorded `unchanged`. Inside the band; stays clean."""
    o = dict(CLEAN_MEASURED, value_before='0.85', value_after='0.75', units='uM',
             observed_direction='unchanged')
    assert errors(OS_.check_outcome(o)) == [], OS_.check_outcome(o)


def test_mutation_unchanged_outside_tolerance_is_caught():
    """THE MUTATION. doc_129493/e3/p4's real numbers, 45 -> 92 nM, recorded `unchanged`."""
    o = dict(CLEAN_MEASURED, value_before='45', value_after='92',
             observed_direction='unchanged')
    assert 'unchanged_outside_tolerance' in errors(OS_.check_outcome(o))


def test_the_two_calls_doc_13344_made_in_one_record_can_no_longer_both_pass():
    """doc_13344/e0/p4 calls 140.0 -> 125.2 `unchanged` (1.12x) and 122.3 -> 99.4 `decrease`
    (1.23x) IN THE SAME RECORD, with overlapping fiducial limits on both. Under a stated 1.20x
    tolerance exactly one of the two is clean as written, and the other is named."""
    unchanged_row = dict(CLEAN_MEASURED, units='10^-8 mol',
                         value_before='140.0 (98.9-198)', value_after='125.2 (108-145)',
                         observed_direction='unchanged')
    decrease_row = dict(CLEAN_MEASURED, units='10^-8 mol',
                        value_before='122.3 (31.3-477)', value_after='99.4 (34.7-285)',
                        observed_direction='decrease')
    assert errors(OS_.check_outcome(unchanged_row)) == [], OS_.check_outcome(unchanged_row)
    # The `decrease` row's own fiducial limits overlap, so the module says so -- as a warning,
    # because the extractor may still prefer the number, provided the bars are in the note.
    # The `decrease` row stays clean too: rule 9c makes the sign of a small-but-real move
    # defensible, so the tolerance bounds only the OPPOSITE claim. What the tolerance DOES fix is
    # that the two rows can no longer be written as a free choice -- widen the first past 1.20x
    # and it becomes an error, which is the instability a03 and a08 both reported.
    assert errors(OS_.check_outcome(decrease_row)) == [], OS_.check_outcome(decrease_row)
    widened = dict(unchanged_row, value_before='140.0 (98.9-198)', value_after='85.0 (80-90)')
    assert 'unchanged_outside_tolerance' in errors(OS_.check_outcome(widened))


def test_overlapping_error_bars_license_unchanged_outside_the_ratio_band():
    """doc_124288/e3/p1's INMAC row, 6.6 -> 6.4 with a stated sd <= 0.4, is the case the auditors
    called CORRECT. Widen it past the ratio band and the bars must still carry it."""
    o = dict(CLEAN_MEASURED, value_before='6.6 ± 0.4', value_after='4.9 ± 1.5',
             observed_direction='unchanged', units='pEC50')
    assert OS_.intervals_overlap((6.2, 7.0), (3.4, 6.4)) is True
    assert errors(OS_.check_outcome(o)) == [], OS_.check_outcome(o)


def test_mutation_non_overlapping_bars_do_not_license_unchanged():
    o = dict(CLEAN_MEASURED, value_before='6.6 ± 0.1', value_after='2.9 ± 0.1',
             observed_direction='unchanged', units='pEC50')
    assert 'unchanged_outside_tolerance' in errors(OS_.check_outcome(o))


def test_tolerance_is_a_named_constant_and_not_a_literal():
    assert OS_.UNCHANGED_RATIO_TOLERANCE == 1.2
    f = OS_.check_outcome(dict(CLEAN_MEASURED, value_before='10', value_after='100',
                               observed_direction='unchanged'))
    assert any('1.20x' in x.message for x in f), [x.message for x in f]


# =============================================================================================
# 1b. Both values censored at the same bound
# =============================================================================================

def test_both_censored_at_the_same_bound_is_not_determined():
    """doc_76467/e1/p32: '>20 -> >20 uM'. Neither compound reached the assay's range."""
    o = dict(CLEAN_MEASURED, endpoint='perforin lysis IC50', units='uM',
             value_before='>20', value_after='>20', observed_direction='not_determined')
    o.pop('observed_direction_basis')
    assert errors(OS_.check_outcome(o)) == [], OS_.check_outcome(o)


def test_mutation_both_censored_recorded_as_unchanged_is_caught():
    o = dict(CLEAN_MEASURED, endpoint='perforin lysis IC50', units='uM',
             value_before='>20', value_after='>20', observed_direction='unchanged',
             observed_direction_basis='measured_values')
    assert 'both_values_censored_same_bound' in errors(OS_.check_outcome(o))


def test_a_one_sided_bound_that_points_away_is_still_decidable():
    """doc_72897: 44 +- 8 -> >5000. The bound points away from the before-value, so the direction
    IS determined, and calling it `unchanged` is a fault rather than an unknown."""
    d, detail = OS_.numeric_direction('44 ± 8', '>5000')
    assert d == 'increase', (d, detail)
    o = dict(CLEAN_MEASURED, value_before='44 ± 8', value_after='>5000',
             observed_direction='unchanged')
    assert 'direction_contradicts_values' in errors(OS_.check_outcome(o))


def test_a_one_sided_bound_that_points_the_wrong_way_is_undecidable():
    d, detail = OS_.numeric_direction('5000', '>20')
    assert d is None and detail['reason'] == 'censored_indeterminate', (d, detail)


# =============================================================================================
# 1c. A direction may not rest on a prose hedge
# =============================================================================================

def test_an_explicit_comparative_statement_is_preserved():
    """THE ADDITIVE REQUIREMENT. doc_16342/e3/p15's 'possessed potency in the same range as amide
    7' is qualitative evidence ABOUT THE ENDPOINT and must survive."""
    assert errors(OS_.check_outcome(CLEAN_QUALITATIVE)) == [], OS_.check_outcome(CLEAN_QUALITATIVE)
    assert OS_.classify_hedge('possessed potency in the same range as amide 7') == 'comparative'


def test_mutation_a_goal_hedge_recorded_as_a_direction_is_caught():
    """THE MUTATION, and the audit's largest single group (a06: 15 records / 12 papers)."""
    for quote in ("no further benefit in p-ERK inhibition capability was observed",
                  "provided no significant increase in binding to STAT6",
                  "while retaining good or moderate inhibition against DDR1",
                  "However, the Cli was above our targeted level of <1 mL/min/g"):
        o = dict(CLEAN_QUALITATIVE, direction_quote=quote)
        assert 'goal_interpretation_as_direction' in errors(OS_.check_outcome(o)), quote
        assert OS_.classify_hedge(quote) == 'goal_interpretation', quote


def test_mutation_a_direction_with_no_evidence_at_all_is_caught():
    """doc_121876/e2/p0: two `unchanged` rows, no values, no comparative quote -- Table 1 arrived
    as an image. The honest value is not_determined; the current record claims a sign.

    THE LEAD'S SEVERITY RULING applies here and nowhere else: this one WARNS. It fires on 911
    outcomes / 741 pairs, all of them failing only because the field is new, and 849 of the 911
    have nothing to quote -- so an error would be satisfied by inventing a quote or by mass
    downgrade to `not_determined`. The reasoning is in `outcome_semantics.SEVERITY`; the cost is
    measured in `test_corpus_the_known_direction_faults_this_round_would_have_caught`."""
    o = dict(CLEAN_QUALITATIVE, direction_quote=None, note=None, observed_direction_basis=None)
    f = OS_.check_outcome(o)
    assert 'direction_basis_missing' in codes(f)
    assert [x.severity for x in f if x.code == 'direction_basis_missing'] == ['warning']


def test_the_severity_table_is_declared_once_and_covers_only_real_codes():
    """The checker holds no override of its own, at workstream D's request, so this is the single
    place a severity is decided. A code here that `CODES` does not declare is a typo with teeth."""
    assert set(OS_.SEVERITY) <= set(OS_.CODES), sorted(set(OS_.SEVERITY) - set(OS_.CODES))
    assert OS_.SEVERITY['direction_basis_missing'] == 'warning'
    CHK = _load('check_my_submission', os.path.join(V931, 'check_my_submission.py'))
    override = getattr(CHK, 'OSEM_SEVERITY', {})
    diverges = {c: v for c, v in override.items() if OS_.SEVERITY.get(c, 'error') != v}
    # THE TRIPWIRE, repointed after the lead's ruling. The checker and this module disagreeing
    # about what a rule MEANS is the exact defect class this round exists to kill, so there is now
    # no tolerated divergence in either direction: the checker must hold no override that differs
    # from SEVERITY (deleting OSEM_SEVERITY entirely is the intended end state and passes).
    #
    # It was briefly red on purpose. An earlier checker draft downgraded three unit codes to
    # warnings; the lead reversed that and they are errors by ruling (see
    # `outcome_semantics.ERRORS_BY_RULING`), so until the override was deleted the suite failed
    # rather than ratify a contradiction of a ruling.
    assert diverges == {}, (
        'the checker overrides a severity this module sets differently: %r\n'
        'There is one severity per code and it lives in outcome_semantics.SEVERITY. Delete '
        'OSEM_SEVERITY from check_my_submission.py; if a severity should change, change SEVERITY.\n'
        'The three unit codes are ERRORS BY RULING and must not be downgraded again: %r'
        % (diverges, list(OS_.ERRORS_BY_RULING[:3])))


def test_the_unit_codes_are_errors_by_ruling_and_are_not_in_the_warning_table():
    """Their ABSENCE from SEVERITY is a decision, not a gap. An earlier checker draft read it as a
    gap and downgraded them; this asserts the ruling so that cannot recur silently."""
    assert set(OS_.ERRORS_BY_RULING) <= set(OS_.CODES), sorted(
        set(OS_.ERRORS_BY_RULING) - set(OS_.CODES))
    assert not (set(OS_.ERRORS_BY_RULING) & set(OS_.SEVERITY)), sorted(
        set(OS_.ERRORS_BY_RULING) & set(OS_.SEVERITY))
    for code in OS_.ERRORS_BY_RULING:
        assert OS_.SEVERITY.get(code, 'error') == 'error', code
    # ... and each one still actually fires as an error on the record shape it was built for.
    as_stored = {'endpoint': 'MIC against S. aureus', 'units': 'mM', 'unit_suspect': True,
                 'value_before': '80', 'value_after': '>80', 'observed_direction': 'increase'}
    assert 'unit_suspect_without_correction' in errors(OS_.check_outcome(as_stored))


def test_the_v93_cohort_exemption_is_declared_with_its_denominator():
    """The lead asked for the backlog to read as a scope decision, not a quiet pass. The counts in
    the declaration are recomputed from the corpus here, so the exemption cannot drift from the
    data it exempts."""
    ex = OS_.V93_COHORT_EXEMPTION
    rows = [(u, o) for u, o in _all_corpus_outcomes() if o.get('unit_suspect') is True]
    assert len(rows) == ex['outcomes'] == 556, (len(rows), ex['outcomes'])
    assert len({u for u, _ in rows}) == ex['pairs'] == 379, len({u for u, _ in rows})
    assert len({u.split('/')[0] for u, _ in rows}) == ex['papers'] == 10
    # Every exempt code is a real code, and none of them is silently a warning instead.
    for code in ex['codes']:
        assert code in OS_.CODES, code
        assert OS_.SEVERITY.get(code, 'error') == 'error', code
    # The exemption is a declaration, NOT a pass: the rules must still fire on those rows, so a
    # reader of the cohort sees the defect rather than a clean bill.
    fired = sum(1 for _, o in rows
                if any(f.code in ex['codes'] for f in OS_.check_outcome(o)))
    print('v9.3 cohort exemption: %d outcomes / %d pairs / %d papers, all %d still reported'
          % (ex['outcomes'], ex['pairs'], ex['papers'], fired))
    assert fired == 556, fired


def test_a_measured_row_may_omit_the_basis_because_the_values_decide_it():
    """THE CONTRACT WAS NARROWED TO MATCH WHAT IS ENFORCEABLE. It first said the basis is required
    'whenever observed_direction names a sign', which nothing enforced on the numeric path and
    which would have added ~4,000 rows of ritual restatement if it had. Where both values are
    present and decide the sign, `measured_values` is true by construction and the checker reads it
    off the values; the field is demanded only where it carries information."""
    o = dict(CLEAN_MEASURED)
    o.pop('observed_direction_basis')
    assert OS_.check_outcome(o) == [], OS_.check_outcome(o)
    # ... and it is still refused where it would contradict the values.
    assert 'qualitative_basis_with_numbers' in errors(
        OS_.check_outcome(dict(o, observed_direction_basis='author_qualitative',
                               direction_quote='more potent than 7')))


def test_not_determined_needs_no_basis_and_no_quote():
    assert errors(OS_.check_outcome(CLEAN_NOT_DETERMINED)) == [], \
        OS_.check_outcome(CLEAN_NOT_DETERMINED)


def test_mutation_not_determined_may_not_hide_numbers_that_are_present():
    """not_determined is for MISSING evidence. It must not become a way to avoid reading a table."""
    o = dict(CLEAN_NOT_DETERMINED, value_before='45', value_after='92', units='nM')
    assert 'not_determined_with_decidable_numbers' in errors(OS_.check_outcome(o))


def test_mutation_qualitative_basis_may_not_override_a_measurement():
    o = dict(CLEAN_MEASURED, observed_direction_basis='author_qualitative',
             direction_quote='was more potent than 7')
    assert 'qualitative_basis_with_numbers' in errors(OS_.check_outcome(o))


def test_mutation_measured_basis_without_numbers_is_caught():
    o = dict(CLEAN_QUALITATIVE, observed_direction_basis='measured_values')
    assert 'measured_basis_without_numbers' in errors(OS_.check_outcome(o))


def test_mutation_qualitative_basis_without_a_quote_is_caught():
    o = dict(CLEAN_QUALITATIVE)
    o.pop('direction_quote')
    assert 'qualitative_direction_without_quote' in errors(OS_.check_outcome(o))


def test_mutation_an_unknown_basis_value_is_caught():
    o = dict(CLEAN_MEASURED, observed_direction_basis='author_stated')
    assert 'direction_basis_not_in_vocabulary' in errors(OS_.check_outcome(o))


def test_mutation_an_unknown_direction_value_is_caught():
    o = dict(CLEAN_MEASURED, observed_direction='improved')
    assert errors(OS_.check_outcome(o)) == ['direction_not_in_vocabulary']


# =============================================================================================
# 1d. The endpoint must name something that has a number
# =============================================================================================

def test_mutation_a_quality_word_endpoint_is_caught():
    """doc_57816/e15/p0 stores endpoint='hERG channel inhibition', value_after='63' uM,
    direction='decrease'. An IC50 rising from ~2 to 63 uM is an INCREASE; the extractor anchored
    to 'hERG potency'. Naming the metric makes the fault impossible to write."""
    bad = dict(CLEAN_MEASURED, endpoint='hERG channel inhibition')
    assert 'endpoint_names_no_measured_quantity' in errors(OS_.check_outcome(bad))
    good = dict(CLEAN_MEASURED, endpoint='hERG IC50')
    assert 'endpoint_names_no_measured_quantity' not in errors(OS_.check_outcome(good))


def test_quality_word_rule_exempts_endpoints_that_declare_themselves_qualitative():
    for ep in ('inhibition of heat-induced HSP70 expression (Jurkat cells, Western blot; '
               'semi-quantitative rating)',
               'Emax, maximal degree of inhibition of the electrically evoked twitch',
               'Inhibition of carrageenan-induced paw oedema at 3 h, % inhibition'):
        assert not OS_.endpoint_is_quality_word_only(ep), ep


def test_mutation_one_row_standing_for_two_endpoints_is_caught():
    """doc_45103/e1/p0 records `decrease` for a pair whose enzyme Ki ROSE 0.013 -> 0.042 uM while
    the cellular column FELL 0.12 -> 0.018. Two opposite observations, one sign."""
    o = dict(CLEAN_MEASURED, endpoint='MDCK permeability / rat oral bioavailability')
    assert 'endpoint_collapses_endpoints' in codes(OS_.check_outcome(o))


def test_opposite_signed_outcomes_on_one_pair_are_not_a_fault():
    """The honest shape of a multi-endpoint pair. 353 of 3,021 corpus pairs already do this and
    none of them may start failing."""
    pair = {'outcomes': [
        dict(CLEAN_MEASURED, endpoint='SOS1 Ki', value_before='0.013', value_after='0.042',
             units='uM', observed_direction='increase'),
        dict(CLEAN_MEASURED, endpoint='cellular pERK IC50', value_before='0.12',
             value_after='0.018', units='uM', observed_direction='decrease'),
    ]}
    assert errors(OS_.check_pair(pair)) == [], OS_.check_pair(pair)


def test_selectivity_ratios_and_tool_lists_are_not_collapsed_endpoints():
    for ep in ('selectivity ratio, MMP-1 IC50 / MMP-3 IC50',
               'Clog P (calculated, ADMETlab 2.0 / admetSAR 2.0)'):
        assert not OS_.endpoint_collapses_endpoints(ep), ep


# =============================================================================================
# 3. Units: the corrected unit goes in the machine-readable field
# =============================================================================================

def test_a_corrected_unit_with_its_flag_is_clean():
    """doc_98319: the packet prints 'IC50 (mM)' and the true reading is uM."""
    o = dict(CLEAN_MEASURED, endpoint='A375P antiproliferative IC50', units='uM',
             units_verbatim='mM', unit_suspect=True, value_before='30', value_after='7.07',
             observed_direction='decrease')
    assert errors(OS_.check_outcome(o)) == [], OS_.check_outcome(o)


def test_mutation_the_shape_rule_9c_bis_currently_asks_for_is_caught():
    """THE MUTATION, and it is the real stored record. In BOTH confirmed 1000x cases the extractor
    diagnosed the defect correctly in prose and the machine-readable field still said mM."""
    as_stored_73823 = dict(CLEAN_MEASURED, endpoint='MIC against S. aureus', units='mM',
                           unit_suspect=True, value_before='80', value_after='>80',
                           observed_direction='increase',
                           note="Rule 9c-bis: Table 2's footnote says MIC was measured in mM; "
                                "millimolar MICs for a curcumin conjugate are not credible.")
    assert 'unit_suspect_without_correction' in errors(OS_.check_outcome(as_stored_73823))

    as_stored_98319 = dict(CLEAN_MEASURED, endpoint='A375P antiproliferative IC50',
                           units='mM as printed; see the note', unit_suspect=True,
                           value_before='30', value_after='7.07', observed_direction='decrease')
    assert 'units_field_carries_prose' in errors(OS_.check_outcome(as_stored_98319))


def test_mutation_a_corrected_unit_without_its_flag_is_caught():
    """The check the lead asked for by name: a record carrying a corrected unit must carry the
    flag, or the uncertainty stops propagating to the exporter and the scorer."""
    o = dict(CLEAN_MEASURED, units='uM', units_verbatim='mM')
    assert 'corrected_unit_without_flag' in errors(OS_.check_outcome(o))
    assert 'corrected_unit_without_flag' not in errors(
        OS_.check_outcome(dict(o, unit_suspect=True)))


def test_mutation_a_damaged_unit_left_in_the_units_field_is_caught():
    """54 corpus rows store 'Mg/mL' and 40 store a bare 'u'."""
    for u in ('Mg/mL', 'µ', 'u'):
        o = dict(CLEAN_MEASURED, units=u, unit_suspect=True, units_verbatim=u)
        c = errors(OS_.check_outcome(o))
        assert 'units_field_is_damaged' in c or 'unit_suspect_without_correction' in c, (u, c)


def test_mutation_mixed_units_across_the_two_values_demand_a_normalised_pair():
    """doc_126343/e1/p8 keeps '0.892 uM' -> '864.1 nM' with `units` empty, each value carrying its
    own printed unit. It is CORRECT as a transcription and a 1000x error as a machine record."""
    as_stored = {'endpoint': 'JNK3 inhibition IC50', 'value_before': '0.892 ± 0.051 μM',
                 'value_after': '864.1 nM', 'units': None, 'observed_direction': 'decrease',
                 'observed_direction_basis': 'measured_values'}
    assert 'mixed_units_not_normalised' in errors(OS_.check_outcome(as_stored))
    fixed = dict(as_stored, units='nM', value_before_normalised=892.0,
                 value_after_normalised=864.1)
    assert 'mixed_units_not_normalised' not in errors(OS_.check_outcome(fixed))


def test_mixed_units_never_decide_a_direction_from_the_bare_numbers():
    d, detail = OS_.numeric_direction('0.892 ± 0.051 μM', '864.1 nM')
    assert d is None and detail['reason'] == 'unit_mismatch', (d, detail)


def test_mutation_normalised_values_that_contradict_the_direction_are_caught():
    o = dict(CLEAN_MEASURED, value_before_normalised=892.0, value_after_normalised=1200.0)
    assert 'normalised_values_contradict_direction' in errors(OS_.check_outcome(o))


def test_mutation_a_normalised_value_that_is_a_string_is_caught():
    o = dict(CLEAN_MEASURED, value_before_normalised='about 892')
    assert 'normalised_value_not_numeric' in errors(OS_.check_outcome(o))


def test_a_value_with_no_unit_at_all_is_a_warning_not_an_error():
    """doc_52902/e2/p0 stores 0.083 (uM) -> 12 (nM) with `units` EMPTY and the mixed units named
    only in prose. NOTHING in a bare pair of numbers can reveal that, so the module cannot call it
    an error -- it names the class (a value with no unit) and leaves the diagnosis to a reader.
    This test exists to record the limit, not to claim the case is caught."""
    o = {'endpoint': 'Hsp90 affinity (ITC Kd)', 'value_before': '0.083', 'value_after': '12',
         'units': None, 'observed_direction': 'increase',
         'observed_direction_basis': 'measured_values'}
    f = OS_.check_outcome(o)
    assert 'units_missing_with_values' in codes(f)
    assert [x.severity for x in f if x.code == 'units_missing_with_values'] == ['warning']
    assert 'mixed_units_not_normalised' not in codes(f)
    # BUT IT IS STILL CAUGHT, by a route this workstream did not plan for: as stored the record
    # says `decrease` while the bare numbers rise 0.083 -> 12, so the direction check fires. The
    # unit defect surfaces through the sign, which is the one place a 1000x error cannot hide.
    as_stored = dict(o, observed_direction='decrease')
    assert 'direction_contradicts_values' in errors(OS_.check_outcome(as_stored))


# =============================================================================================
# 4. Value parsing -- the layer every check above rests on
# =============================================================================================

def test_parse_value_shapes_seen_in_the_corpus():
    p = OS_.parse_value
    assert p('140.0 (98.9-198)').interval == (98.9, 198.0)
    assert p('44 ± 8').interval == (36.0, 52.0)
    assert p('>5000*').censor == '>' and p('>5000*').point == 5000.0
    assert p('≥·1 μM').censor == '>='
    assert p('864.1 nM').inline_unit == 'nM'
    assert p('0.892 ± 0.051 μM').inline_unit == 'uM'
    assert p(None).present is False and p('').present is False and p('nd').present is False


def test_an_activity_at_a_dose_is_not_a_concentration():
    """3 of the 50 corpus rows whose `unchanged` values differ are '99.8 -> 5% inhibition at
    10 uM'. A naive ratio check invents a 20x fault out of a category error."""
    m = OS_.parse_value('5% inhibition at 10 uM')
    assert m.different_quantity is True
    d, detail = OS_.numeric_direction('99.8', '5% inhibition at 10 uM')
    assert d is None and detail['reason'] == 'incommensurable', (d, detail)
    o = dict(CLEAN_MEASURED, endpoint='MAO-A inhibition IC50', value_before='99.8',
             value_after='5% inhibition at 10 uM', observed_direction='unchanged',
             observed_direction_basis='measured_values')
    assert 'unchanged_outside_tolerance' not in errors(OS_.check_outcome(o))


#: The corpora `n/m` cells live in. The v9.3 run export carries ONE; the count-fraction class is
#: concentrated in the duplicate cohort and the v9.2 representative hundred, which is why a sweep
#: of the headline corpus alone would have reported the class as a single oddity.
_FRACTION_CORPORA = {
    'v9_3_run_export': 'data/v9_3_run_export/v9_2_source_records.jsonl',
    'export_v93_run_dup_fix45': 'data/v9_3_1/export_v93_run_dup_fix45/v9_2_source_records.jsonl',
    'export_v92_repr100': 'data/v9_3_1/export_v92_repr100/v9_2_source_records.jsonl',
}


def _outcomes_of(path):
    rows = []
    with open(os.path.join(ROOT, path), encoding='utf-8') as fh:
        for line in fh:
            d = json.loads(line)
            for ei, ep in enumerate(d['record'].get('episodes') or []):
                for pj, p in enumerate(ep.get('pair_changes') or []):
                    for oi, o in enumerate(p.get('outcomes') or []):
                        rows.append(('%s/e%d/p%d/o%d' % (d['paper_id'], ei, pj, oi), o))
    return rows


def test_a_count_out_of_a_total_is_a_proportion_not_a_scalar():
    """THE REAL RECORD: doc_14594/e1/p6/o2, long-term cures 5/5 -> 4/4 tumour-free mice, recorded
    `unchanged`. Both values are 100% cures and the extractor is right. Read as the scalars 5 and
    4 it is a 1.25x change and took a HARD ERROR on a correct record -- the one thing a severity
    rule must never do, because it teaches an extractor that a correct record is rejected and the
    available workaround is to misreport the value."""
    rows = dict(_outcomes_of(_FRACTION_CORPORA['export_v93_run_dup_fix45']))
    o = rows['doc_14594/e1/p6/o2']
    assert (o['value_before'], o['value_after']) == ('5/5', '4/4'), o
    assert o['observed_direction'] == 'unchanged'
    assert OS_.parse_value('5/5').count == (5, 5)
    assert OS_.parse_value('5/5').point == 1.0
    assert OS_.parse_value('4/4').point == 1.0
    d, detail = OS_.numeric_direction(o['value_before'], o['value_after'])
    assert d == 'unchanged' and detail['scale'] == 'count', (d, detail)
    assert errors(OS_.check_outcome(o)) == [], OS_.check_outcome(o)


def test_mutation_the_scalar_reading_of_a_count_is_demonstrably_broken():
    """The defect, reproduced: the old behaviour is what `float(head)` gives, and it inverts or
    invents a direction on this class in both directions."""
    scalar = lambda v: float(str(v).split('/')[0])
    assert scalar('5/5') == 5.0 and scalar('4/4') == 4.0          # 100% -> 100% reads as a fall
    assert OS_.parse_value('5/5').point == OS_.parse_value('4/4').point == 1.0
    # 1/3 -> 0/5 is a fall from 33% to 0%; the scalar reading makes it 1 -> 0, right by luck.
    # 5/5 -> 4/4 is the case where the denominators differ and the luck runs out.
    assert OS_.numeric_direction('5/5', '4/4')[0] == 'unchanged'
    assert OS_.numeric_direction('1/3', '0/5')[0] == 'decrease'


def test_a_count_can_still_contradict_a_recorded_sign():
    """The valuable half of the rule survives: only the TOLERANCE is suspended on a count, not the
    sign check. Cures falling 5/5 -> 1/5 recorded as an increase is still an error."""
    o = {'endpoint': 'long-term cures (LTC): tumour-free mice', 'value_before': '5/5',
         'value_after': '1/5', 'units': 'mice', 'observed_direction': 'increase',
         'observed_direction_basis': 'measured_values', 'objective_met': None}
    assert 'direction_contradicts_values' in errors(OS_.check_outcome(o))
    # ... and `unchanged` on a count is never a tolerance error, at any separation.
    for before, after in (('5/5', '1/5'), ('4/5', '0/5'), ('5/5', '4/4')):
        f = errors(OS_.check_outcome(dict(o, value_before=before, value_after=after,
                                          observed_direction='unchanged')))
        assert 'unchanged_outside_tolerance' not in f, (before, after, f)


def test_a_fraction_annotated_beside_a_real_value_still_parses_as_the_value():
    """doc_10342/e2/p0/o1 is `260 (2/6)` -> `320 (3/6)`: a real T/C percentage with a survivor
    count annotated beside it. The count rule must not swallow these -- the anchors and the
    absence of a space are what separate them."""
    rows = dict(_outcomes_of(_FRACTION_CORPORA['export_v92_repr100']))
    o = rows['doc_10342/e2/p0/o1']
    assert (o['value_before'], o['value_after']) == ('260 (2/6)', '320 (3/6)'), o
    assert OS_.parse_value('260 (2/6)').point == 260.0
    assert OS_.parse_value('260 (2/6)').count is None
    assert OS_.numeric_direction(o['value_before'], o['value_after'])[0] == 'increase'
    assert o['observed_direction'] == 'increase'


def test_a_fraction_whose_numerator_exceeds_its_total_is_refused_not_guessed():
    """doc_116311/e7/p0/o0 stores `9/4` under units 'nM, total/free'. That is not a count: it is
    ambiguous between a fold-ratio and two separate measurements printed together, and guessing
    either way invents a number. It is refused, so it can never decide a direction."""
    rows = dict(_outcomes_of(_FRACTION_CORPORA['v9_3_run_export']))
    o = rows['doc_116311/e7/p0/o0']
    assert o['value_after'] == '9/4', o
    assert OS_.parse_value('9/4').different_quantity is True
    assert OS_.numeric_direction('12/4', '9/4')[1]['reason'] == 'incommensurable'


def test_corpus_the_n_over_m_class_swept_across_every_export():
    """THE SWEEP THE LEAD ASKED FOR: how many outcomes carry an `n/m` value corpus-wide, and do any
    of them reach a direction judgement today. Reported as counts, per corpus, because the class is
    NOT where the headline corpus is -- 1 cell there against 27 in the duplicate cohort."""
    frac = re.compile(r'(?<![\w.])\d{1,4}\s*/\s*\d{1,4}(?![\w./])')
    total = decided = contradicted = 0
    for name, path in sorted(_FRACTION_CORPORA.items()):
        rows = _outcomes_of(path)
        hits = [(u, o) for u, o in rows
                if any(frac.search(str(o.get(k) or ''))
                       for k in ('value_before', 'value_after'))]
        counts = [(u, o) for u, o in hits
                  if OS_.parse_value(o.get('value_before')).count
                  or OS_.parse_value(o.get('value_after')).count]
        tol = [u for u, o in rows
               if any(f.code == 'unchanged_outside_tolerance' for f in OS_.check_outcome(o))]
        bad = []
        for u, o in counts:
            nd, _ = OS_.numeric_direction(o.get('value_before'), o.get('value_after'),
                                          units=o.get('units'), endpoint=o.get('endpoint'))
            if nd is not None and nd != o.get('observed_direction') and nd != 'unchanged':
                bad.append(u)
        total += len(hits); decided += len(counts); contradicted += len(bad)
        print('  %-26s %5d outcomes | %2d n/m cells | %2d true counts | %d contradicted | '
              'tolerance errors: %d %s'
              % (name, len(rows), len(hits), len(counts), len(bad), len(tol), tol or ''))
    print('  TOTAL across the three corpora: %d n/m cells, %d of them counts, %d contradicting '
          'their recorded direction' % (total, decided, contradicted))
    assert total == 33, total
    assert decided == 30, decided
    # Every count row now agrees with its recorded direction, or is undecidable. None contradicts.
    assert contradicted == 0, contradicted
    # The headline corpus has exactly one, and it is the refused 9/4 -- not a count.
    v93 = _outcomes_of(_FRACTION_CORPORA['v9_3_run_export'])
    assert sum(1 for _, o in v93
               if OS_.parse_value(o.get('value_before')).count
               or OS_.parse_value(o.get('value_after')).count) == 0


def test_a_parenthetical_dispersion_keeps_its_sign_and_loses_its_tolerance():
    """THE REAL RECORDS: all 123 corpus occurrences of `number(number)` are in doc_17246, and that
    paper's own note prints `3.5(2.7) (N=28)` -- a decimal in the parentheses, which rules out the
    standard-uncertainty convention, and N given separately, which rules out a replicate count. It
    is a dispersion statistic we cannot identify without the PDF.

    So we keep the point value, which is unambiguous, and suspend the TOLERANCE. An earlier draft
    refused the whole cell: that cost 44 cells their direction to avoid one uncertain hard error,
    and this test pins the count so the trade cannot be made silently again."""
    rows = dict(_outcomes_of(_FRACTION_CORPORA['export_v92_repr100']))
    o = rows['doc_17246/e2/p1/o3']
    assert (o['value_before'], o['value_after']) == ('4.9', '6(1)'), o
    assert OS_.parse_value('6(1)').point == 6.0
    assert OS_.parse_value('6(1)').tolerance_na is True
    assert OS_.parse_value('6(1)').different_quantity is False
    # The sign survives; the tolerance does not, so a marginal 1.22x cannot hard-error.
    d, detail = OS_.numeric_direction('4.9', '6(1)')
    assert d == 'increase' and detail['scale'] == 'no_tolerance', (d, detail)
    assert 'unchanged_outside_tolerance' not in errors(OS_.check_outcome(o))
    # The decimal form from the paper's own note parses the same way.
    assert OS_.parse_value('3.5(2.7)').point == 3.5
    assert OS_.parse_value('3.5(2.7)').tolerance_na is True
    # A real interval keeps its interval: space and dash separate the two notations.
    assert OS_.parse_value('140.0 (98.9-198)').interval == (98.9, 198.0)
    assert OS_.parse_value('140.0 (98.9-198)').tolerance_na is False

    corpus = _outcomes_of(_FRACTION_CORPORA['v9_3_run_export'])
    hit = [(u, k) for u, oc in corpus for k in ('value_before', 'value_after')
           if OS_._DISPERSION_IN_PARENS.match(str(oc.get(k) or '').strip())]
    n, papers = len(hit), {u.split('/')[0] for u, _k in hit}
    print('parenthetical-dispersion cells: %d, in papers %s' % (n, sorted(papers)))
    # 123 cells, all in ONE paper. The first draft of the pattern required an INTEGER in the
    # parentheses and so matched only 44 of them -- it was reading `4.9(4)` and `3.5(2.7)` by two
    # different rules inside a single table, which is its own defect and is why the count is
    # pinned here.
    assert n == 123 and papers == {'doc_17246'}, (n, papers)


def test_an_ordinary_comparative_is_evidence_and_a_goal_hedge_is_still_not():
    """Workstream D measured the first draft of `classify_hedge` against every outcome-level quote
    in the 120-submission run: of the 27 sitting on rows where the numbers do not decide the sign,
    21 (78%) classified as None and each raised `direction_without_evidence`, a HARD ERROR, on an
    honest record. The class recognised fold-changes and equivalence phrasings only, which is not
    how the literature writes. Same defect class as the `5/5` parse: a check firing on correct
    records teaches the extractor that candour is punished.

    The widening must not swallow goal interpretations, which is the distinction the whole axis
    rests on, so both directions are pinned here."""
    comparative = [
        'Compound 3 is slightly more potent than 2 as a cardioprotectant.',
        'However, H1k showed much stronger fluorescence than H1l',
        'Replacement of the ester with an amide led to a reduction in cardioprotective potency.',
        'causes attenuation of antiischemic potency',
        'isoxazole analog 29 shows diminished potency relative to the parent ester 6.',
        'the homologous sulfone 21 is less potent than 6.',
        'The carboxylic acid analog 9 is devoid of antiischemic activity.',
        'Both the oxazole (27) and imidazole (28) analogs retain the cardioprotective potency of 6.',
        'possessed potency in the same range as amide 7',
        '12 was 10-fold more active than 7',
        'showed improved potency relative to 7',
    ]
    for q in comparative:
        assert OS_.classify_hedge(q) == 'comparative', (q, OS_.classify_hedge(q))

    # GOAL_INTERPRETATION is tested first and still wins. The two classes are separated by the
    # COMPARATOR, not the verb: "retains the potency of 6" compares an endpoint against a named
    # compound; "retaining good activity" judges a quality against the programme's goal.
    goal = [
        'no further benefit in p-ERK inhibition capability was observed',
        'provided no significant increase in binding to STAT6',
        'while retaining good or moderate inhibition against DDR1',
        'Chain-extended esters 10 and 11 offer no further improvement in the potency of 6.',
        'maintains significant antiischemic activity',
        'did not improve the cellular potency',
    ]
    for q in goal:
        assert OS_.classify_hedge(q) == 'goal_interpretation', (q, OS_.classify_hedge(q))

    # MUTATION / the check keeps its force: a quote that is not a statement about the endpoint is
    # still not evidence, which is what makes `direction_without_evidence` worth having.
    for q in ('see the note on 60', 'Same list as the 39 pair',
              'Table 1, compd/R columns: 43, R = H',
              'prepared according to the method outlined in Scheme 4',
              'improves the interaction with the aspartate dyad residues Asp32 and Asp228'):
        assert OS_.classify_hedge(q) is None, (q, OS_.classify_hedge(q))
    o = dict(CLEAN_QUALITATIVE, direction_quote='see the note on 60')
    assert 'direction_without_evidence' in errors(OS_.check_outcome(o))


def test_corpus_outcome_quotes_are_no_longer_rejected_wholesale():
    """The measurement that justified the widening, recomputed on the run rather than quoted."""
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, 'data/v9_3_run/workspaces/*/out/*.json'))):
        if path.endswith('.meta.json'):
            continue
        with open(path, encoding='utf-8') as fh:
            d = json.load(fh)
        for ep in (d.get('episodes') or []):
            for p in (ep.get('pair_changes') or []):
                rows.extend(p.get('outcomes') or [])
    quoted = [o for o in rows if (o.get('quote') or '').strip()]
    undecided = [o for o in quoted
                 if OS_.numeric_direction(o.get('value_before'), o.get('value_after'),
                                          units=o.get('units'),
                                          endpoint=o.get('endpoint'))[0] is None]
    kinds = collections.Counter(OS_.classify_hedge(o.get('quote')) for o in undecided)
    print('%d outcomes, %d with a quote, %d of those undecided by the numbers -> %r'
          % (len(rows), len(quoted), len(undecided), dict(kinds)))
    assert len(rows) == 5822, len(rows)
    assert len(undecided) == 27, len(undecided)
    # Was 21 of 27 unclassified and hard-erroring; now at most one, and that one is a mechanism
    # claim about residue contacts rather than a statement about a measured endpoint.
    assert kinds[None] <= 1, dict(kinds)
    assert kinds['comparative'] >= 20, dict(kinds)


def test_ligatures_from_the_pdf_do_not_silently_disable_the_hedge_rules():
    """THE WORST SHAPE IN THIS FAMILY, because it fails SILENTLY IN BOTH DIRECTIONS.

    PDF extraction leaves typographic ligatures in the prose, and every pattern in the module is
    ASCII, so an unfolded ligature makes a sentence invisible. 52 notes in the 120-submission run
    carry one. Folding changes `classify_hedge` on 6 outcomes:

      - `None -> comparative` is a hard error on an honest record (the family we already know).
      - `None -> goal_interpretation` is WORSE: a goal hedge recorded as a direction was PASSING,
        because a spelling accident hid it from the rule built to catch it. And the sentence it hid
        is one of the brief's own examples -- doc_97455's "provided no significant increase in
        binding to STAT6", printed with U+FB01.
    """
    assert OS_.classify_hedge('led to a substantial decrease in aﬃnity') == 'comparative'
    assert OS_.classify_hedge('a slight decrease in aﬃnity') == 'comparative'
    assert OS_.classify_hedge(
        'provided no signiﬁcant increase in binding to STAT6') == 'goal_interpretation'
    # MUTATION: without the fold these are exactly the silent failures described above.
    assert OS_.GOAL_INTERPRETATION.search('provided no signiﬁcant increase in binding') is None
    assert OS_.COMPARATIVE_STATEMENT.search('a slight decrease in aﬃnity') is None

    # Endpoint names are read for their words and never parsed as numbers, so they take the full
    # fold: `IC50` and `Ki` survive subscripting. 0 corpus endpoints use those forms today, so this
    # half is prophylactic and is not claimed as a measured gain.
    assert OS_.endpoint_names_measured_quantity('aﬃnity (Ki)') is True
    assert OS_.endpoint_names_measured_quantity('IC₅₀') is True
    # `units` and `value_*` must NOT be NFKC-folded: it rewrites superscript digits, and a real
    # compound unit depends on them.
    assert OS_._unligature('× 10−6 cm s−1') == '× 10−6 cm s−1'
    assert OS_.units_field_is_prose('× 10−6 cm s−1') is False

    corpus = _outcomes_of(_FRACTION_CORPORA['v9_3_run_export'])
    lig = sum(1 for _u, o in corpus for k in ('quote', 'note')
              if any(ch in str(o.get(k) or '') for ch in OS_._LIGATURES))
    print('outcomes whose quote or note carries a ligature: %d' % lig)
    assert lig >= 40, lig


def test_the_comparative_class_was_swept_for_blind_spots_not_just_patched():
    """THE SWEEP THE LEAD ASKED FOR, as a regression. An independent over-inclusive detector was
    run over every free-text field in the run and its disagreements with the production pattern
    triaged by hand. It found six real gaps beyond the reported ones, all of them forms the
    literature uses constantly:"""
    for q in ('Affinity fell slightly',                                  # motion verb
              'displayed comparable inhibitory effects to 13a-h',        # words before `to`
              'demonstrated similar potencies to 14',                    # plural property
              'around 2-fold better',                                    # better/worse fold
              'markedly more effective',                                 # `effective`
              'the potency of analogue 19 was reduced',                  # endpoint before verb
              'The solubility of all compounds was substantially improved'):
        assert OS_.classify_hedge(q) == 'comparative', (q, OS_.classify_hedge(q))

    # THE OTHER SIDE OF THE SWEEP, which is what keeps the widening honest. These are real corpus
    # notes that contain a direction WORD and state no result; they must stay unclassified, or
    # `direction_without_evidence` stops meaning anything. An unanchored `fell|rose|dropped` was
    # tried and removed because it matched the first of them.
    for q in ("the repair detected and dropped the stray ') '",
              'its first numeric column lost its header',
              'INCOMPLETE, and recorded only so the gap is visible',
              'higher concentrations could not be tested for precipitation in the culture medium',
              'maximally tolerated doses of 80 and 100 mg/kg respectively',
              'Table 1 records no degradation value for the inhibitor 4'):
        assert OS_.classify_hedge(q) is None, (q, OS_.classify_hedge(q))


def test_every_finding_code_is_declared():
    """A code the module can emit but CODES does not declare is a rule nobody wrote down."""
    seen = set()
    for o in _all_corpus_outcomes():
        for f in OS_.check_outcome(o[1]):
            seen.add(f.code)
    for mut in _MUTATION_RECORDS:
        for f in OS_.check_outcome(mut):
            seen.add(f.code)
    assert seen <= set(OS_.CODES), sorted(seen - set(OS_.CODES))
    print('codes exercised: %d of %d declared' % (len(seen), len(OS_.CODES)))


_MUTATION_RECORDS = [
    dict(CLEAN_MEASURED, observed_direction='improved'),
    dict(CLEAN_MEASURED, observed_direction_basis='author_stated'),
    dict(CLEAN_MEASURED, value_before_normalised='about 892'),
    dict(CLEAN_MEASURED, value_before_normalised=892.0, value_after_normalised=1200.0),
    dict(CLEAN_MEASURED, units='uM', units_verbatim='mM'),
    dict(CLEAN_MEASURED, units='Mg/mL', unit_suspect=True, units_verbatim='Mg/mL'),
    dict(CLEAN_MEASURED, endpoint='hERG channel inhibition'),
    dict(CLEAN_MEASURED, endpoint='MDCK permeability / rat oral bioavailability'),
    dict(CLEAN_MEASURED, value_before='45', value_after='92', observed_direction='unchanged'),
    dict(CLEAN_MEASURED, value_before='>20', value_after='>20', observed_direction='unchanged'),
    dict(CLEAN_QUALITATIVE, direction_quote='no further benefit was observed'),
    dict(CLEAN_QUALITATIVE, observed_direction_basis=None, direction_quote=None, note=None),
    dict(CLEAN_QUALITATIVE, observed_direction_basis='measured_values'),
    dict(CLEAN_NOT_DETERMINED, value_before='45', value_after='92', units='nM'),
    dict(CLEAN_MEASURED, observed_direction_basis='author_qualitative',
         direction_quote='was more potent than 7'),
    {'endpoint': 'JNK3 IC50', 'value_before': '0.892 μM', 'value_after': '864.1 nM',
     'units': None, 'observed_direction': 'decrease'},
]


# =============================================================================================
# 5. The real corpus -- measured, not asserted
# =============================================================================================

_CORPUS = None


def _all_corpus_outcomes():
    global _CORPUS
    if _CORPUS is None:
        rows = []
        with open(SRC, encoding='utf-8') as fh:
            for line in fh:
                d = json.loads(line)
                pid = d['paper_id']
                for ei, ep in enumerate(d['record'].get('episodes') or []):
                    for pj, p in enumerate(ep.get('pair_changes') or []):
                        uid = '%s/e%d/p%d' % (pid, ei, pj)
                        for o in (p.get('outcomes') or []):
                            rows.append((uid, o))
        _CORPUS = rows
    return _CORPUS


def test_corpus_shape_is_the_one_this_round_was_measured_on():
    rows = _all_corpus_outcomes()
    assert len(rows) == 5081, len(rows)
    assert len({u for u, _ in rows}) == 2850, len({u for u, _ in rows})
    d = collections.Counter(o.get('observed_direction') for _, o in rows)
    assert d == {'decrease': 2596, 'increase': 2094, 'unchanged': 391}, d


def test_corpus_direction_findings():
    """BEFORE/AFTER, as counts. Nothing here is asserted true of the papers; it is asserted true
    of the records, which is what the contract can change."""
    counts, hits = OS_.summarise(_all_corpus_outcomes())
    for code in sorted(counts):
        print('  %-42s %5d outcomes / %4d pairs' % (code, counts[code], len(hits[code])))
    # Floors, from the measured corpus. A regression that stops detecting one of these fails here.
    assert counts['both_values_censored_same_bound'] == 49, counts
    assert counts['direction_contradicts_values'] == 7, counts
    assert counts['goal_interpretation_as_direction'] >= 15, counts
    assert counts['endpoint_names_no_measured_quantity'] >= 215, counts
    assert counts['units_field_carries_prose'] >= 395, counts
    assert counts['units_field_is_damaged'] >= 94, counts
    assert counts['unit_suspect_without_correction'] == 556, counts
    assert counts['mixed_units_not_normalised'] >= 8, counts
    # A CORRECTION TO THIS SUITE'S OWN FIRST DRAFT, kept rather than quietly removed. The draft
    # asserted >= 7 `unchanged_outside_tolerance` from a naive ratio over the 391 unchanged rows.
    # Once censoring ('44 +- 8 -> >5000*'), incommensurable cells ('5% inhibition at 10 uM'),
    # prose bounds ('6 or above') and the log scale are parsed correctly, the true count is ZERO:
    # no v9.3 record calls a commensurable, uncensored, >1.20x change `unchanged`. The tolerance
    # rule therefore catches NOTHING retrospectively. It is kept because it is what makes
    # doc_13344's two conflicting calls decidable, and because an unstated tolerance is the hole
    # the next 3,000 papers fall into -- but it must not be sold as a measured gain.
    assert counts['unchanged_outside_tolerance'] == 0, counts
    # Nothing in v9.3 can carry the new fields yet, so these two must be exactly zero: a non-zero
    # count would mean the detector fires on data that cannot contain the defect.
    assert counts['corrected_unit_without_flag'] == 0, counts
    assert counts['normalised_values_contradict_direction'] == 0, counts
    assert counts['not_determined_with_decidable_numbers'] == 0, counts


def test_corpus_no_v93_record_carries_a_corrected_machine_readable_unit():
    """THE MEASURED CASE FOR FIX 3. 556 outcomes flag unit_suspect; the number that record the
    corrected unit in the machine-readable field is zero."""
    rows = [(u, o) for u, o in _all_corpus_outcomes() if o.get('unit_suspect') is True]
    assert len(rows) == 556, len(rows)
    with_verbatim = [o for _, o in rows if (o.get('units_verbatim') or '').strip()]
    assert with_verbatim == []
    prose = [o for _, o in rows if OS_.units_field_is_prose(o.get('units'))]
    damaged = [o for _, o in rows if OS_.unit_is_damaged(o.get('units'))]
    print('unit_suspect=556: %d store prose in `units`, %d store the damaged unit, '
          '%d store a corrected one' % (len(prose), len(damaged), 0))
    assert len(prose) == 387, len(prose)
    assert len(damaged) == 94, len(damaged)


def test_corpus_unchanged_rows_split_into_three_evidentiary_classes():
    """Fix 2's denominators, recomputed. The split is what makes the fix ADDITIVE: only the third
    class changes value, and it changes to not_determined, not to deleted."""
    rows = [(u, o) for u, o in _all_corpus_outcomes()
            if o.get('observed_direction') == 'unchanged']
    assert len(rows) == 391, len(rows)
    numeric, qualitative, neither = [], [], []
    for u, o in rows:
        d, _ = OS_.numeric_direction(o.get('value_before'), o.get('value_after'),
                                     units=o.get('units'), endpoint=o.get('endpoint'))
        if d is not None:
            numeric.append(u)
        elif OS_.classify_hedge(' '.join(str(o.get(k) or '')
                                         for k in ('quote', 'note'))) is not None:
            qualitative.append(u)
        else:
            neither.append(u)
    both_strings = [u for u, o in rows
                    if (o.get('value_before') or '') and (o.get('value_after') or '')]
    any_text = [u for u, o in rows if (o.get('note') or o.get('quote'))]
    print('unchanged 391: %d have both value STRINGS, %d of those yield a usable numeric '
          'comparison, %d of the rest carry a qualitative statement, %d carry neither; %d carry '
          'some free text' % (len(both_strings), len(numeric), len(qualitative), len(neither),
                              len(any_text)))
    assert len(numeric) + len(qualitative) + len(neither) == 391
    # RECONCILIATION WITH THE BRIEF, which gave 193 / 129 / 69. 193 is the count of rows with both
    # value STRINGS present (reproduced here as `both_strings`); only 102 of those strings are
    # commensurable, uncensored numbers, so 'has both values' and 'the values decide a direction'
    # are different questions and the second is the one the contract can act on.
    #
    # The qualitative class was 39 while `classify_hedge` recognised only fold-changes and
    # equivalence phrasings. Widening it to the comparatives the literature actually writes
    # ("slightly more potent than 2", "led to a reduction in potency", "retains the potency of 6")
    # moves 76 rows out of `neither` and into it: **115 qualitative, 174 neither**. That is the
    # measurement that matters most for fix 2, because it is the direct count of how much of the
    # `unchanged` population the first draft would have condemned for want of a pattern rather
    # than for want of evidence -- 76 rows, every one of them carrying a stated comparison.
    # The brief's conclusion is strengthened, not changed: most `unchanged` rows are not
    # fabricated, and the fix must relabel, not delete.
    assert len(both_strings) == 193, len(both_strings)
    assert len(numeric) == 102, len(numeric)
    assert len(qualitative) == 115, len(qualitative)
    assert len(neither) == 174, len(neither)


def test_corpus_the_known_direction_faults_this_round_would_have_caught():
    """THE QUESTION THE LEAD ASKED, answered by name. Which of the 15 adjudicated direction faults
    does the new contract make unwritable? A fault is 'caught' when the module raises an ERROR on
    the record AS STORED."""
    with open(AUDIT, newline='', encoding='utf-8') as fh:
        bad = [r['pair_uid'] for r in csv.DictReader(fh) if r['numeric_direction'] == 'bad']
    assert len(bad) == 15, bad
    by_uid = collections.defaultdict(list)
    for u, o in _all_corpus_outcomes():
        by_uid[u].append(o)
    caught, flagged_only, missed = {}, {}, []
    for uid in sorted(bad):
        err, warn = set(), set()
        for o in by_uid.get(uid, []):
            for f in OS_.check_outcome(o):
                (err if f.severity == 'error' else warn).add(f.code)
        if err:
            caught[uid] = sorted(err)
        elif warn:
            flagged_only[uid] = sorted(warn)
        else:
            missed.append(uid)
    print('\n%d of 15 adjudicated direction faults BLOCK the submission (error) as stored, '
          '%d more are FLAGGED (warning only), %d are missed:'
          % (len(caught), len(flagged_only), len(missed)))
    for uid, cs in sorted(caught.items()):
        print('   BLOCKED %-20s %s' % (uid, ', '.join(cs)))
    for uid, cs in sorted(flagged_only.items()):
        print('   FLAGGED %-20s %s' % (uid, ', '.join(cs)))
    for uid in missed:
        print('   MISSED  %s' % uid)
    # THE MEASURED COST OF THE LEAD'S SEVERITY RULING, asserted so it cannot drift unnoticed.
    # All 15 are detected. Making `direction_basis_missing` a warning moves 5 of them from
    # blocking to flagging: doc_121876/e2/p0, doc_13917/e5/p1, doc_16342/e3/p15, doc_60171/e4/p6
    # and doc_72701/e2/p9 are each caught by that rule alone. That is the trade -- 911
    # migration-artifact errors avoided against 5 of 15 faults no longer hard-blocked -- and it is
    # to be revisited on the confirmation cohort, not quietly.
    #
    # IT WAS 6 OF 15 UNTIL THE LIGATURE FOLD LANDED. doc_97455/e3/p0 is the brief's own example of
    # a hedge recorded as a direction -- "provided no significant increase in binding to STAT6" --
    # and it reached only a warning because the packet prints `significant` with U+FB01, which hid
    # it from `goal_interpretation_as_direction`. Folding the prose promotes it to a hard block. A
    # known fault was escaping the rule written to catch it over a spelling accident: the strongest
    # argument in this round for sweeping a class rather than patching the reported instance.
    assert len(caught) + len(flagged_only) == 15, (caught, flagged_only, missed)
    assert len(missed) == 0, missed
    assert len(caught) == 10, sorted(caught)
    assert 'doc_97455/e3/p0' in caught, sorted(caught)
    assert sorted(flagged_only) == ['doc_121876/e2/p0', 'doc_13917/e5/p1', 'doc_16342/e3/p15',
                                    'doc_60171/e4/p6', 'doc_72701/e2/p9'], sorted(flagged_only)
    # The direction-specific codes must do the work; a unit finding on the same row is not a
    # direction fix and must not be allowed to count.
    DIRECTION_CODES = {'direction_contradicts_values', 'unchanged_outside_tolerance',
                       'both_values_censored_same_bound', 'direction_basis_missing',
                       'goal_interpretation_as_direction', 'direction_without_evidence',
                       'qualitative_direction_without_quote', 'measured_basis_without_numbers',
                       'endpoint_names_no_measured_quantity', 'not_determined_with_decidable_numbers'}
    detected = dict(caught); detected.update(flagged_only)
    by_direction = {u: c for u, c in detected.items() if set(c) & DIRECTION_CODES}
    print('%d of 15 on a DIRECTION code specifically' % len(by_direction))
    assert len(by_direction) >= 13, sorted(set(detected) - set(by_direction))


def test_corpus_clean_records_are_not_condemned_wholesale():
    """The rules must not fire on the 175 direction-OK audited pairs any harder than on the 15.
    Measured as the per-pair error rate on each group; the ratio is reported, not asserted tight."""
    with open(AUDIT, newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    ok = {r['pair_uid'] for r in rows if r['numeric_direction'] == 'ok'}
    bad = {r['pair_uid'] for r in rows if r['numeric_direction'] == 'bad'}
    DIRECTION_CODES = {'direction_contradicts_values', 'unchanged_outside_tolerance',
                       'both_values_censored_same_bound', 'direction_basis_missing',
                       'goal_interpretation_as_direction', 'direction_without_evidence',
                       'qualitative_direction_without_quote', 'measured_basis_without_numbers',
                       'endpoint_names_no_measured_quantity'}
    by_uid = collections.defaultdict(list)
    for u, o in _all_corpus_outcomes():
        by_uid[u].append(o)

    def rate(group):
        seen = [u for u in group if u in by_uid]
        hit = [u for u in seen
               if any(f.code in DIRECTION_CODES
                      for o in by_uid[u] for f in OS_.check_outcome(o))]
        return len(hit), len(seen)

    hb, nb = rate(bad)
    ho, no = rate(ok)
    print('direction rules fire on %d/%d adjudicated-BAD pairs and %d/%d adjudicated-OK pairs '
          '(%.0f%% vs %.0f%%)' % (hb, nb, ho, no, 100.0 * hb / max(nb, 1), 100.0 * ho / max(no, 1)))
    assert nb >= 14 and no >= 150, (nb, no)
    assert hb / max(nb, 1) > ho / max(no, 1), (hb, nb, ho, no)


# =============================================================================================
# 6. Regression: the uncertainty propagation another agent built must keep working
# =============================================================================================

def test_the_new_fields_are_blocked_by_the_exporter_until_its_map_is_extended():
    """A BLOCKER, PROVEN, NOT ASSERTED. `export_review_package.export_pairs` checks every populated
    outcome key against OUTCOME_FIELD_MAP and refuses anything unmapped -- that guard is how
    `unit_suspect` was found. The five new outcome fields are therefore a HARD dependency on the
    exporter, which this workstream does not own. This test records exactly which fields and will
    go green on its own once the map is extended."""
    EXP = _load('export_review_package', os.path.join(V931, 'export_review_package.py'))
    new_fields = ('observed_direction_basis', 'direction_quote', 'units_verbatim',
                  'value_before_normalised', 'value_after_normalised')
    missing = [f for f in new_fields if f not in EXP.OUTCOME_FIELD_MAP]
    print('outcome fields still unmapped in export_review_package.OUTCOME_FIELD_MAP: %s'
          % (missing or 'none -- dependency satisfied'))
    for f in missing:
        try:
            EXP.IG.require_fields_exported([f], EXP.OUTCOME_FIELD_MAP.keys(), 'probe')
        except Exception:
            continue
        raise AssertionError('%s is unmapped but the guard let it through' % f)
    assert set(new_fields) - set(missing) or missing, 'probe did nothing'


def test_unit_suspect_still_propagates_per_outcome_after_the_unit_changes():
    """The per-outcome propagation is NOT rebuilt here; it is only re-proved against a record in
    the new shape, so the unit changes cannot quietly undo it."""
    EXP = _load('export_review_package', os.path.join(V931, 'export_review_package.py'))
    outs = [
        {'endpoint': 'A IC50', 'units': 'uM', 'units_verbatim': 'mM', 'unit_suspect': True,
         'value_before': '30', 'value_after': '7.07', 'observed_direction': 'decrease'},
        {'endpoint': 'B IC50', 'units': 'nM', 'unit_suspect': False,
         'value_before': '30', 'value_after': '7', 'observed_direction': 'decrease'},
    ]
    flat = EXP.outcomes_flat(outs)
    assert flat['outcome_unit_suspect'] == 'True || False', flat['outcome_unit_suspect']
    assert flat['n_outcomes_unit_suspect'] == 1
    assert flat['n_outcomes_clean'] == 1
    assert flat['pair_has_a_clean_outcome'] is True


def test_a_corrected_unit_always_carries_its_flag():
    """The check the lead asked this workstream to add, stated once, at module level."""
    assert 'corrected_unit_without_flag' in OS_.CODES
    o = {'endpoint': 'IC50', 'units': 'uM', 'units_verbatim': 'mM', 'value_before': '1',
         'value_after': '2', 'observed_direction': 'increase',
         'observed_direction_basis': 'measured_values'}
    assert 'corrected_unit_without_flag' in errors(OS_.check_outcome(o))
    assert errors(OS_.check_outcome(dict(o, unit_suspect=True))) == []


# =============================================================================================
# 7. Contract <-> module agreement
# =============================================================================================

def test_contract_declares_exactly_the_module_vocabulary():
    """CONTRACT.md Appendix A and this module must not drift. Same test shape as the v9.3 enum
    test, which exists because 9g once added a value the checker rejected."""
    with open(os.path.join(V931, 'CONTRACT.md'), encoding='utf-8') as fh:
        text = fh.read()
    block = text.split('<!-- ENUMS:BEGIN -->')[1].split('<!-- ENUMS:END -->')[0]
    got = {}
    for line in block.splitlines():
        if ':' in line and not line.strip().startswith('```'):
            k, v = line.split(':', 1)
            got[k.strip()] = tuple(x.strip() for x in v.split('|') if x.strip())
    assert got.get('observed_direction') == OS_.OBSERVED_DIRECTIONS, got.get('observed_direction')
    assert got.get('observed_direction_basis') == OS_.OBSERVED_DIRECTION_BASIS, \
        got.get('observed_direction_basis')
    assert got.get('desired_direction') == OS_.DESIRED_DIRECTIONS, got.get('desired_direction')


def test_contract_states_the_tolerance_as_a_number():
    with open(os.path.join(V931, 'CONTRACT.md'), encoding='utf-8') as fh:
        text = fh.read()
    assert '1.20x' in text or '1.2x' in text, 'the tolerance must be a stated number, not a mood'
    assert 'not_determined' in text
    assert 'units_verbatim' in text


# =============================================================================================

def _main():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith('test_') and callable(f)]
    bad = 0
    for n, f in fns:
        try:
            f()
            print('PASS %s' % n)
        except AssertionError as e:
            bad += 1
            print('FAIL %s\n     %s' % (n, e))
        except Exception as e:  # pragma: no cover
            bad += 1
            print('ERROR %s\n     %r' % (n, e))
    print('\n%d/%d passed' % (len(fns) - bad, len(fns)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(_main())
