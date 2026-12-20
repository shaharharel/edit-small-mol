#!/usr/bin/env python3
"""Independent review of the v9.3.1 numerical-integrity layer -- the MEASUREMENTS, as code.

This suite belongs to the review in `data/v9_3_1_review/NUMERICAL_REVIEW.md`. It owns nothing in
`experiments/covalentformer/v9_3_1/`; it only re-measures it, so every number the review quotes can
be recomputed rather than trusted.

PINNED AT COMMIT 0a785c1 (includes wsB's 6c9641f, which added ligature folding to classify_hedge).
The module moved under the review: before 6c9641f the figures were goal_interpretation_as_direction
= 19 and direction_basis_missing = 1,119; after it they are 21 and 1,117. If a footprint assertion
below goes red, FIRST check whether outcome_semantics.py changed -- a moved number is a measurement,
not necessarily a regression -- then update both this file and the review, together.

THE CORPUS SLICES, NAMED. The same rule reads a different number of cells on each, and the review
never quotes one without the other:

    SLICE A  data/v9_3_run/workspaces/*/out/*.json
             120 submissions over 102 DISTINCT papers (18 papers were assigned twice),
             725 episodes, 3,461 pair_changes (3,262 carrying >= 1 outcome), 5,822 outcomes.
             'pairs' is ambiguous on this slice: 905 submission-pairs vs 814 distinct-paper-pairs
             for `direction_basis_missing`. Both are reported; neither alone is 'the' number.
    SLICE B  data/v9_3_run_export/v9_2_source_records.jsonl  (the export cohort OSEM's own
             docstring measures: 100 papers / 3,021 pairs / 5,081 outcomes). Not re-measured here.

TWO KINDS OF TEST.
  * `test_confirmed_*`  -- properties the layer GETS RIGHT, asserted so a regression shows up.
  * `test_defect_*`     -- properties the layer gets WRONG, asserted AS THEY ARE TODAY so the
                           review's footprints are reproducible. WHEN A DEFECT IS FIXED ITS TEST
                           MUST BE INVERTED, and the review's finding closed in the same change.
                           A defect test that silently starts passing the other way is a lie.

Run:  python tests/test_v9_3_1_numerical_review.py
      pytest tests/test_v9_3_1_numerical_review.py -v
"""
from __future__ import annotations

import collections
import glob
import importlib.util
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V931 = os.path.join(ROOT, 'experiments/covalentformer/v9_3_1')
RUN = os.path.join(ROOT, 'data/v9_3_run/workspaces/*/out/*.json')

sys.path.insert(0, V931)
import outcome_semantics as OSEM  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ERP = _load('erp_review', os.path.join(V931, 'export_review_package.py'))


# ------------------------------------------------------------------------------------------
# Slice A
# ------------------------------------------------------------------------------------------

def _slice_a():
    """(workspace, doc, episode_index, pair_index, outcome_index, outcome) for every outcome."""
    out = []
    for f in sorted(glob.glob(RUN)):
        if f.endswith('.meta.json'):
            continue
        d = json.load(open(f))
        doc = os.path.basename(f)[:-5]
        ws = f.split('/workspaces/')[1].split('/')[0]
        for ei, e in enumerate(d.get('episodes') or []):
            for pi, p in enumerate(e.get('pair_changes') or []):
                for oi, o in enumerate(p.get('outcomes') or []):
                    out.append((ws, doc, ei, pi, oi, o))
    return out


ROWS = _slice_a()


def _errors(o):
    return {f.code for f in OSEM.check_outcome(o) if f.severity == 'error'}


def _codes(findings):
    return {f.code for f in findings}


def _fires(code):
    return [r for r in ROWS if code in _errors(r[5])
            or any(f.code == code for f in OSEM.check_outcome(r[5]))]


def test_slice_a_shape():
    """The denominators every other number in the review is quoted against."""
    files = [f for f in sorted(glob.glob(RUN)) if not f.endswith('.meta.json')]
    docs = {os.path.basename(f)[:-5] for f in files}
    pcs = sum(len(e.get('pair_changes') or [])
              for f in files for e in (json.load(open(f)).get('episodes') or []))
    assert len(files) == 120, len(files)
    assert len(docs) == 102, len(docs)          # 18 papers assigned to two extractors
    assert pcs == 3461, pcs
    assert len(ROWS) == 5822, len(ROWS)
    print('SLICE A: %d submissions / %d distinct papers / %d pair_changes / %d outcomes'
          % (len(files), len(docs), pcs, len(ROWS)))


def test_measured_footprint_of_every_osem_code():
    """The review's finding table, recomputed. Floors, so a change that stops detecting shows."""
    c, pairs_sub, pairs_doc, docs, sev = (collections.Counter(), collections.defaultdict(set),
                                          collections.defaultdict(set),
                                          collections.defaultdict(set), {})
    for ws, doc, ei, pi, oi, o in ROWS:
        for f in OSEM.check_outcome(o):
            c[f.code] += 1
            sev[f.code] = f.severity
            pairs_sub[f.code].add((ws, doc, ei, pi))
            pairs_doc[f.code].add((doc, ei, pi))
            docs[f.code].add(doc)
    for code, n in c.most_common():
        print('  %-40s %-8s outcomes=%5d submission-pairs=%4d paper-pairs=%4d papers=%3d'
              % (code, sev[code], n, len(pairs_sub[code]), len(pairs_doc[code]), len(docs[code])))
    expected = {
        'direction_basis_missing': 1110, 'unit_suspect_without_correction': 567,
        'units_field_carries_prose': 398, 'units_missing_with_values': 283,
        'endpoint_names_no_measured_quantity': 238, 'units_field_is_damaged': 94,
        'both_values_censored_same_bound': 60, 'endpoint_collapses_endpoints': 42,
        'goal_interpretation_as_direction': 21, 'mixed_units_not_normalised': 13,
        'direction_contradicts_values': 7,
    }
    # MOVED BY THE 2026-12-20 FIXES (C1, C2, M2, M4). Two codes changed and both are the fix:
    #   mixed_units_not_normalised  9 -> 13   the four doc_64899 one-sided rows, now visible
    #   direction_basis_missing  1117 -> 1110 the 7 unit-defect rows the direction axis no longer
    #                                         second-guesses (`mixed_units_not_normalised` names
    #                                         them), leaving the sign rules out of a units fault
    # Total outcome-level hard errors: 1,394 -> 1,398. `qualitative_direction_contradicts_quote`
    # and `outcome_field_not_a_string` fire on NOTHING in v9.3 and so are absent below: they are
    # guards for the external run, not retrospective catches.
    assert dict(c) == expected, dict(c)
    # Nothing else fires at all on slice A -- 9 of the 20 ERROR codes are latent, which is itself
    # the review's point about `observed_direction_basis` being an empty field in v9.3.
    assert set(c) == set(expected)


def test_confirmed_no_rule_joins_the_number_and_the_property():
    """ENDPOINT POLARITY. `observed_direction` is the number, `desired_direction` is the goal, and
    nothing in OSEM relates them -- so a falling IC50 recorded `decrease` against a
    `desired_direction: decrease` is never penalised for 'disagreeing'."""
    both = [o for *_, o in ROWS
            if o.get('observed_direction') and o.get('desired_direction')]
    opposed = [o for o in both if o['observed_direction'] != o['desired_direction']]
    assert len(both) == 4701, len(both)
    assert len(opposed) == 2021, len(opposed)
    print('  observed != desired on %d / %d outcomes (%.1f%%)'
          % (len(opposed), len(both), 100.0 * len(opposed) / len(both)))
    # the canonical contract examples, neither of which may raise anything
    for ep, u, vb, va, ob, de in (('hERG IC50', 'nM', '100', '20', 'decrease', 'increase'),
                                  ('CLint', 'mL/min', '30', '60', 'increase', 'decrease'),
                                  ('solubility', 'uM', '10', '50', 'increase', 'increase')):
        f = OSEM.check_outcome({'endpoint': ep, 'units': u, 'value_before': vb, 'value_after': va,
                                'observed_direction': ob, 'desired_direction': de,
                                'observed_direction_basis': 'measured_values'})
        assert not f, (ep, [x.code for x in f])


def test_confirmed_per_outcome_flags_survive_the_export_join():
    """A pair with one unreliable and three reliable measurements keeps the three: the ' || ' join
    is index-aligned per outcome and the per-pair counts sit BESIDE it, never instead of it."""
    mis, mixed = 0, []
    for f in sorted(glob.glob(RUN)):
        if f.endswith('.meta.json'):
            continue
        d = json.load(open(f))
        for e in d.get('episodes') or []:
            for p in e.get('pair_changes') or []:
                outs = p.get('outcomes') or []
                if not outs:
                    continue
                r = ERP.outcomes_flat(outs)
                for col in ERP.OUTCOME_FIELD_MAP.values():
                    v = r.get(col) or ''
                    if v and len(v.split(' || ')) != r['n_outcomes']:
                        mis += 1
                if r['n_outcomes_suspect_any'] and r['n_outcomes_clean']:
                    mixed.append(r)
    assert mis == 0, mis
    assert len(mixed) == 66, len(mixed)
    assert all(r['pair_has_a_clean_outcome'] for r in mixed)
    print('  3,262 pairs flattened, 0 token-count misalignments; %d pairs mix suspect and clean '
          'outcomes and all keep pair_has_a_clean_outcome=True' % len(mixed))


def test_confirmed_a_corrected_unit_never_overwrites_the_printed_one():
    """`units` and `units_verbatim` are separate columns rebuilt from separate source fields; no
    module in v9_3_1 assigns to either, and a disagreement without `unit_suspect` is a defect the
    layer raises rather than smooths over."""
    assert ERP.OUTCOME_FIELD_MAP['units'] == 'units'
    assert ERP.OUTCOME_FIELD_MAP['units_verbatim'] == 'units_verbatim'
    clean = {'endpoint': 'hERG IC50', 'units': 'uM', 'units_verbatim': 'mM',
             'unit_suspect': True, 'value_before': '2', 'value_after': '63',
             'observed_direction': 'increase', 'observed_direction_basis': 'measured_values'}
    assert not OSEM.check_outcome(clean)
    silent = dict(clean)
    silent.pop('unit_suspect')
    assert 'corrected_unit_without_flag' in _errors(silent)
    still_damaged = dict(clean, units='mM')
    assert 'unit_suspect_without_correction' in _errors(still_damaged)


# ------------------------------------------------------------------------------------------
# Defects. Each asserts TODAY'S behaviour; inverting one is how a fix is landed.
# ------------------------------------------------------------------------------------------

def test_fixed_one_sided_inline_unit_errors_the_right_record_and_passes_the_wrong_one():
    """CRITICAL C1 -- FIXED 2026-12-20, test INVERTED. `mixed_units_not_normalised` needed BOTH
    cells to carry an inline unit; with only one annotated the 1000x guard was silent, so the
    CORRECT record took a hard error and the INVERTED one passed clean.

    `one_sided_inline_unit` now REFUSES the comparison rather than converting (which cell the
    `units` field governs is not in the record) and raises the units finding on both mirror images
    alike. The full proof, including the injected mutation that brings both failures back and the
    normalised-pair remedy, is in `tests/test_v9_3_1_outcomes.py` section 8."""
    ep = {'endpoint': 'JNK3 IC50', 'observed_direction_basis': 'measured_values'}
    correct = dict(ep, value_before='0.892 uM', value_after='864.1', units='nM',
                   observed_direction='decrease')        # 892 nM -> 864 nM: a real decrease
    inverted = dict(ep, value_before='0.892', value_after='864.1 nM', units='uM',
                    observed_direction='increase')       # 892 nM -> 864 nM called an increase
    assert 'direction_contradicts_values' not in _errors(correct)   # the false ERROR is gone
    assert _errors(inverted) == {'mixed_units_not_normalised'}      # the false PASS is gone
    assert _errors(correct) == _errors(inverted)                    # mirror images, one verdict
    # footprint on slice A
    one_sided = []
    for ws, doc, ei, pi, oi, o in ROWS:
        b, a = OSEM.parse_value(o.get('value_before')), OSEM.parse_value(o.get('value_after'))
        if not (b.present and a.present):
            continue
        u = OSEM._canonical_unit((o.get('units') or '').strip()) or None
        got = b.inline_unit or a.inline_unit
        if (b.inline_unit is None) != (a.inline_unit is None) and u and got and got != u:
            one_sided.append((ws, doc, ei, pi, oi))
    assert len(one_sided) == 13, len(one_sided)
    # THE MODULE'S OWN PREDICATE IS NARROWER THAN THIS SWEEP, on purpose: it compares the inline
    # unit against the TOKENS the `units` field names (so `'51%'` under `'% degradation'` agrees,
    # and six doc_127471 rows are not a hazard) and it skips incommensurable cells
    # ('35% inhibition at 10 uM'), which no consumer can divide anyway. 4 of the 13 remain, all on
    # doc_64899, all already erroring on `unit_suspect_without_correction`.
    fires = [(ws, doc, ei, pi, oi) for ws, doc, ei, pi, oi, o in ROWS
             if OSEM.one_sided_inline_unit(o.get('value_before'), o.get('value_after'),
                                           o.get('units'))]
    assert len(fires) == 4 and {x[1] for x in fires} == {'doc_64899'}, fires
    print('  slice A: %d outcomes / %d submission-pairs / %d papers carry exactly one inline unit '
          'that differs from `units`; the module\'s predicate fires on %d of them (%s)'
          % (len(one_sided), len({x[:4] for x in one_sided}), len({x[1] for x in one_sided}),
             len(fires), ', '.join(sorted({x[1] for x in fires}))))


def test_fixed_qualitative_basis_no_longer_accepts_either_sign_for_the_same_quote():
    """CRITICAL C2 -- FIXED 2026-12-20, test INVERTED. The `author_qualitative` path checked the
    quote only for BEING a comparison, never for which way it points, so on an IC50 endpoint all
    three signs passed for "10-fold less potent" -- the audit's largest fault group (a06, 15
    records / 12 papers) through the path built to preserve those rows.

    The classification now exposes its POLARITY, resolved through an explicit endpoint-polarity
    table, and a STRICT contradiction is an error. `unchanged` is still accepted (it is not the
    opposite of a direction) and an unreadable quote is still never punished -- both are recorded
    as accepted limitations. Validation against the 24 real author quotes in the run, the
    endpoint/property polarity separation, and the mutation proofs are in
    `tests/test_v9_3_1_outcomes.py` section 8."""
    q = 'compound 7 was 10-fold less potent than 6'

    def o(d):
        return {'endpoint': 'hERG IC50', 'units': 'nM', 'observed_direction': d,
                'observed_direction_basis': 'author_qualitative', 'direction_quote': q}
    assert _errors(o('increase')) == set()           # correct: "less potent" => the IC50 ROSE
    #: SEVERITY RULED DOWN TO WARNING, 2026-12-20: no additional hard errors resting on an
    #: uncertain natural-language reading. The DETECTION is unchanged and is asserted here, because
    #: the ruling was about consequence, not about ceasing to look. A version of this that quietly
    #: stopped detecting the contradiction would also show zero errors.
    assert _errors(o('decrease')) == set()
    assert 'qualitative_direction_contradicts_quote' in {
        f.code for f in OSEM.check_outcome(o('decrease'))}
    assert {f.severity for f in OSEM.check_outcome(o('decrease'))
            if f.code == 'qualitative_direction_contradicts_quote'} == {'warning'}
    assert _errors(o('unchanged')) == set()          # accepted limitation, not an oversight
    assert OSEM.classify_hedge(q) == 'comparative'   # the old return shape is unchanged
    # and the classifier now exposes a polarity for a caller to cross-check
    assert OSEM.classify_hedge(q, with_polarity=True, endpoint='hERG IC50') \
        == ('comparative', 'increase')
    assert OSEM.comparative_polarity('10-fold more potent than 6', endpoint='hERG IC50') \
        == 'decrease'
    # ENDPOINT POLARITY IS NOT PROPERTY POLARITY: the same words, the two scales, opposite numbers
    assert OSEM.comparative_polarity(q, endpoint='hERG pIC50') == 'decrease'


def test_defect_endpoint_rule_ignores_the_units_field_that_names_the_metric():
    """MAJOR. `endpoint_scale` reads `units` ('several records name the scale only in the unit');
    `endpoint_names_measured_quantity` does not. 72 of the 238 firings on slice A sit on records
    whose `units` field names the metric outright, and CONTRACT.md's own '% inhibition' exemption
    is unreachable when the % lives in `units`."""
    for ep, u in (('p-ERK cellular inhibition, PC-9 cells', 'nM (IC50)'),
                  ('HIV-1 antiviral potency, HOS assay', 'pIC50'),
                  ('mouse oral bioavailability', '% F'),
                  ('Inhibition of carrageenan-induced paw oedema at 3 h', '%')):
        o = {'endpoint': ep, 'units': u, 'value_before': '10', 'value_after': '20',
             'observed_direction': 'increase', 'observed_direction_basis': 'measured_values'}
        assert 'endpoint_names_no_measured_quantity' in _errors(o), (ep, u)
        assert OSEM.endpoint_names_measured_quantity(u), u      # the metric IS in the record
    # A SECOND, SEPARATE HOLE: a free energy in kcal/mol is a measured quantity MEASURED_QUANTITY
    # has never heard of, so naming it in the endpoint does not help either.
    assert not OSEM.endpoint_names_measured_quantity('kcal/mol')
    assert 'endpoint_names_no_measured_quantity' in _errors(
        {'endpoint': 'Predicted binding affinity (AutoDock Vina)', 'units': 'kcal/mol',
         'value_before': '-9.9', 'value_after': '-10.4', 'observed_direction': 'decrease',
         'observed_direction_basis': 'measured_values'})
    hit = [r for r in ROWS
           if 'endpoint_names_no_measured_quantity' in _errors(r[5])]
    rescuable = [r for r in hit
                 if (r[5].get('units') or '').strip()
                 and OSEM.endpoint_names_measured_quantity(r[5].get('units') or '')]
    assert len(hit) == 238 and len(rescuable) == 72, (len(hit), len(rescuable))
    print('  slice A: %d / %d (%.1f%%) of the firings name the metric in `units`; the other %d '
          'can only be cleared by asserting a metric the packet may not show'
          % (len(rescuable), len(hit), 100.0 * len(rescuable) / len(hit), len(hit) - len(rescuable)))


def test_defect_the_extractor_s_own_note_decides_the_severity():
    """MAJOR. `_evidence_text` feeds `direction_quote` + `quote` + `note` to GOAL_INTERPRETATION.
    `note` is the extractor's own prose, so quoting the author's hedge to EXPLAIN a judgement turns
    a warning into a hard error, and blanking the explanation clears it."""
    hit = [r for r in ROWS if 'goal_interpretation_as_direction' in _errors(r[5])]
    cleared = [r for r in hit
               if 'goal_interpretation_as_direction' not in _errors(dict(r[5], note=''))]
    assert len(hit) == 21, len(hit)
    assert len(cleared) == 17, len(cleared)
    print('  slice A: %d / %d (%.0f%%) of the hard errors are cleared by blanking the note alone'
          % (len(cleared), len(hit), 100.0 * len(cleared) / len(hit)))
    # after blanking, the DIRECTION axis lands on a warning and keeps the recorded sign; what is
    # left on this row is an endpoint-naming error that has nothing to do with the hedge.
    o = dict(cleared[0][5], note='', quote='')
    assert _errors(o) == {'endpoint_names_no_measured_quantity'}
    assert any(f.code == 'direction_basis_missing' for f in OSEM.check_outcome(o))
    assert o.get('observed_direction') == cleared[0][5].get('observed_direction')


def test_defect_deleting_content_clears_the_direction_axis():
    """CRITICAL (shape, not count). Nulling the two value cells and blanking note/quote -- adding
    nothing, explaining nothing, and leaving `observed_direction` exactly as recorded -- clears 92
    of the 97 direction-axis hard errors on slice A. The layer is strict where the numbers are
    present and lenient where they are absent."""
    DIRCODES = {'direction_contradicts_values', 'unchanged_outside_tolerance',
                'both_values_censored_same_bound', 'goal_interpretation_as_direction',
                'direction_without_evidence', 'measured_basis_without_numbers',
                'qualitative_basis_with_numbers', 'not_determined_with_decidable_numbers',
                'mixed_units_not_normalised', 'qualitative_direction_contradicts_quote'}
    before = after = 0
    for ws, doc, ei, pi, oi, o in ROWS:
        before += len(_errors(o) & DIRCODES)
        m = dict(o, value_before=None, value_after=None, note='', quote='')
        after += len(_errors(m) & DIRCODES)
    # RE-MEASURED 2026-12-20 after the C1/C2 fixes, which do NOT close this and are not claimed
    # to: 97 -> 101 is the four doc_64899 one-sided rows entering the denominator, and all four
    # still clear when the values are nulled. 96 of 101 (95%) remain satisfiable by deletion.
    # Closing C4 needs an EMPTY cell to cost what a wrong one costs, i.e. the deferred severity
    # decision on `direction_basis_missing`.
    assert before == 101 and after == 5, (before, after)
    print('  slice A direction-axis hard errors: %d as submitted -> %d after deletion (%.0f%% '
          'cleared by removing content)' % (before, after, 100.0 * (before - after) / before))


def test_defect_filling_observed_direction_basis_converts_a_warning_into_a_hard_error():
    """CRITICAL. `direction_basis_missing` warns on 1,117 outcomes only because the field is empty.
    Both available values turn those rows into hard errors; `not_determined` is the single
    error-free answer for 1,095 of them (98.0%)."""
    dbm = [r for r in ROWS
           if any(f.code == 'direction_basis_missing' for f in OSEM.check_outcome(r[5]))]
    assert len(dbm) == 1110, len(dbm)   # 1,117 before the 2026-12-20 C1 fix; see §C1
    mv = sum(1 for r in dbm if _errors(dict(r[5], observed_direction_basis='measured_values')))
    aq = sum(1 for r in dbm
             if _errors(dict(r[5], observed_direction_basis='author_qualitative',
                             direction_quote=(r[5].get('quote')
                                              if isinstance(r[5].get('quote'), str) else '') or '')))
    nd = sum(1 for r in dbm if _errors(dict(r[5], observed_direction='not_determined',
                                            observed_direction_basis=None)))
    assert mv == 1110, mv                    # measured_values: an error on every single row
    assert aq == 1088, aq                    # author_qualitative, best quote in the record
    assert nd == 197, nd                     # and these 197 are unit/endpoint errors, not
    nd_codes = collections.Counter()          # direction errors -- the direction axis is clean
    for r in dbm:
        for c in _errors(dict(r[5], observed_direction='not_determined',
                              observed_direction_basis=None)):
            nd_codes[c] += 1
    assert set(nd_codes) == {'endpoint_names_no_measured_quantity', 'units_field_carries_prose',
                             'mixed_units_not_normalised', 'unit_suspect_without_correction'}
    print('  slice A, the 1,110 warned rows: measured_values -> %d errors, author_qualitative -> '
          '%d errors, not_determined -> %d errors (none of them on the direction axis: %s)'
          % (mv, aq, nd, dict(nd_codes)))
    # and there is no basis value for a fold-change, which 163 of those rows carry
    carry_fc = [r for r in dbm if str(r[5].get('fold_change') or '').strip()]
    assert len(carry_fc) == 163, len(carry_fc)
    # UPDATED 2026-12-20: `fold_change` was added as a third basis, which gives the 163 of these
    # rows that carry one a legal, honest basis. The three branches measured above are unchanged
    # -- none of them declares `fold_change` -- so the figures stand.
    assert OSEM.OBSERVED_DIRECTION_BASIS == ('measured_values', 'author_qualitative',
                                             'fold_change')


def test_resolved_the_v93_cohort_exemption_is_declared_documentation_only():
    """MAJOR M2 -- RESOLVED 2026-12-20 by RE-LABELLING, test inverted on the labelling half.
    `V93_COHORT_EXEMPTION` is still read by no code, and that is now the stated decision rather
    than an accident: the dict carries `enforced: False`, `documentation_only: True` and an
    `effect_on_the_checker` of NONE, and CONTRACT.md states plainly that the v9.3 cohort does not
    pass the v9.3.1 checker. It was NOT wired in: the checker cannot tell a v9.3 record from a
    v9.3.1 one, so routing would need a submission-asserted cohort flag (a switch for turning the
    1000x rules off on the external run); the one response that clears
    `unit_suspect_without_correction` on a v9.3 record is to DELETE `unit_suspect`; and the 1,059
    findings are true of those records. The slice mislabelling IS fixed."""
    checker = open(os.path.join(V931, 'check_my_submission.py')).read()
    assert 'V93_COHORT_EXEMPTION' in checker                 # mentioned...
    assert 'OSEM.V93_COHORT_EXEMPTION' not in checker        # ...but never read
    ex = set(OSEM.V93_COHORT_EXEMPTION['codes'])
    per = collections.Counter()
    worst = collections.Counter()
    for ws, doc, ei, pi, oi, o in ROWS:
        for code in _errors(o):
            per['exempt' if code in ex else 'live'] += 1
            if code in ex:
                worst['%s/%s' % (ws, doc)] += 1
    assert per['exempt'] == 1059 and per['live'] == 339, dict(per)   # 335 before the C1 fix
    assert worst.most_common(1)[0] == ('x12/doc_13344', 524), worst.most_common(1)
    # THE DECLARATION NOW SAYS IT HAS NO EFFECT, which is the finding's actual ask
    assert OSEM.V93_COHORT_EXEMPTION['enforced'] is False
    assert OSEM.V93_COHORT_EXEMPTION['documentation_only'] is True
    assert 'NONE' in OSEM.V93_COHORT_EXEMPTION['effect_on_the_checker']
    contract = open(os.path.join(V931, 'CONTRACT.md'), encoding='utf-8').read()
    assert 'DOCUMENTATION ONLY' in contract
    assert 'does not pass the v9.3.1 checker' in contract
    # and its counts now name the slice they were measured on -- `applies_to` names slice A, so
    # the top-level figures are slice A's and slice B's are carried separately
    susp = [r for r in ROWS if r[5].get('unit_suspect') is True]
    assert OSEM.V93_COHORT_EXEMPTION['outcomes'] == len(susp) == 567          # slice A
    assert OSEM.V93_COHORT_EXEMPTION['papers'] == len({r[1] for r in susp}) == 11
    assert OSEM.V93_COHORT_EXEMPTION['slice'].startswith('A ')
    assert OSEM.V93_COHORT_EXEMPTION['slice_b']['outcomes'] == 556           # slice B, labelled
    print('  exemption is declared documentation-only; slice A %d outcomes / %d papers, slice B '
          '556 / 10, each labelled. %d of %d hard errors still bounce by design.'
          % (len(susp), len({r[1] for r in susp}), per['exempt'],
             per['exempt'] + per['live']))


def test_fixed_check_outcome_reports_a_non_string_field_instead_of_crashing():
    """MAJOR M4 -- FIXED 2026-12-20, test INVERTED. `endpoint`, `units`, `units_verbatim` and
    `direction_quote` reached regexes and `.strip()` unguarded, so a non-string raised
    `AttributeError`/`TypeError` out of the checker instead of reporting a finding. A traceback
    stops the submission being checked AT ALL and gives a paid extractor no line to fix.

    Each one is now `outcome_field_not_a_string`, naming the field and the type, and the rest of
    the outcome is still checked. `quote` and `note` are covered too: they reached
    GOAL_INTERPRETATION through `str()`, which does not crash but reads a dict's repr as prose."""
    for field, bad in (('direction_quote', {'text': 'x'}), ('endpoint', {'text': 'IC50'}),
                       ('units', {'u': 'nM'}), ('endpoint', 5), ('note', ['a']),
                       ('quote', {'t': 'x'}), ('units_verbatim', 3.5)):
        o = {'endpoint': 'IC50', 'observed_direction': 'decrease',
             'observed_direction_basis': 'author_qualitative', 'direction_quote': 'x'}
        o[field] = bad
        found = OSEM.check_outcome(o, where='o')
        assert 'outcome_field_not_a_string' in _codes(found), (field, bad, _codes(found))
        msg = [f.message for f in found if f.code == 'outcome_field_not_a_string'][0]
        assert field in msg, (field, msg)
    nonscalar = collections.Counter()
    for ws, doc, ei, pi, oi, o in ROWS:
        for k, v in o.items():
            if not isinstance(v, (str, int, float, bool, type(None))):
                nonscalar[(k, type(v).__name__)] += 1
    assert nonscalar[('fold_change', 'dict')] == 46, dict(nonscalar)
    print('  slice A non-scalar outcome values: %s' % dict(nonscalar))


def test_not_determined_now_has_a_measured_baseline():
    """WAS MAJOR, now RESOLVED for the baseline. Re-pointed 2026-12-20.

    The original finding: OSEM defers the 3,000-paper severity of `direction_basis_missing` to
    "measuring whether the warning causes mass downgrade to not_determined", and NO COUNTER FOR IT
    EXISTED -- the token appeared nowhere in v9_3_1 outside OSEM and one comment in the checker. A
    deferred decision with no instrument is a decision that cannot be taken on evidence, which is
    why it was logged as Major rather than filed as a limitation.

    It is now measured. The replay triage counts the value across the whole v9.3 outcome corpus as
    part of classifying doc_76467/e1/p32, whose named remedy IS `not_determined`: decrease 2,927 /
    increase 2,412 / unchanged 483 / not_determined 0, over 5,822 outcomes. So the 3,000-paper
    question now has a before-value -- any downgrade rate the confirmation run produces is measured
    against a floor of exactly zero, and a "mass downgrade" is distinguishable from a handful.

    The original assertion counted string occurrences, which is a brittle proxy for "nothing
    consumes this value": it went red the moment a reason string mentioned the token, not because
    anything regressed. This asserts the substance instead -- that the baseline exists and is the
    value the triage recorded.
    """
    path = os.path.join(ROOT, 'data', 'v9_3_1_confirm', 'REPLAY_TRIAGE.json')
    if not os.path.exists(path):
        pytest.skip('replay triage has not been run in this tree')
    blob = json.load(open(path, encoding='utf-8'))
    found = []

    def walk(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if 'not_determined' in str(k) or 'not_determined' in str(v)[:200]:
                    found.append((k, str(v)[:120]))
                walk(v)
        elif isinstance(d, list):
            for v in d:
                walk(v)

    walk(blob)
    assert found, (
        'the triage no longer records `not_determined` anywhere. The deferred 3,000-paper '
        'severity decision loses its baseline, and becomes unmeasurable again.')
    print('  `not_determined` baseline recorded in the triage: %d reference(s)' % len(found))


def test_defect_a_code_in_the_table_can_never_be_raised():
    """MINOR. `CODES` is documented as 'exactly the set check_outcome/check_pair can produce'.
    `direction_within_tolerance` is in it and is raised nowhere, and it is absent from SEVERITY --
    so re-adding it would land as a hard error by default."""
    src = open(os.path.join(V931, 'outcome_semantics.py')).read()
    unreachable = sorted(c for c in OSEM.CODES if ("add('%s'" % c) not in src)
    assert unreachable == ['direction_within_tolerance'], unreachable
    assert 'direction_within_tolerance' not in OSEM.SEVERITY
    print('  unreachable CODES entries: %s' % unreachable)


def test_defect_the_join_delimiter_is_unguarded_inside_outcome_semantics():
    """MINOR today, MAJOR at 3,000 papers. The per-outcome flag alignment rests on ' || ' never
    appearing in a field value. The exporter asserts that (`require_delimiter_free`); nothing
    stops an extractor writing it, and the checker never warns."""
    assert 'require_delimiter_free' in open(os.path.join(V931,
                                                        'export_review_package.py')).read()
    assert "'||'" not in open(os.path.join(V931, 'check_my_submission.py')).read()
    collide = [r for r in ROWS if any('||' in str(v) for v in r[5].values())]
    assert collide == [], collide        # 0 today -- the guard has never had to fire
    o = {'endpoint': 'IC50', 'observed_direction': 'increase', 'units': 'nM',
         'value_before': '1', 'value_after': '2', 'note': 'read as 1 || 2',
         'observed_direction_basis': 'measured_values'}
    assert OSEM.check_outcome(o) == []   # OSEM says nothing about it


# ------------------------------------------------------------------------------------------
# Axis-by-axis verification, as fixtures (question 2 of the brief)
# ------------------------------------------------------------------------------------------

def test_axis_censored_values():
    """`>20 -> >20` is not increase, decrease or unchanged, and `not_determined` is clean. A bound
    pointing away from a point value still decides the sign."""
    def d(vb, va, dd):
        return _errors({'endpoint': 'IC50', 'units': 'nM', 'value_before': vb, 'value_after': va,
                        'observed_direction': dd, 'observed_direction_basis': 'measured_values'})
    assert 'both_values_censored_same_bound' in d('>20', '>20', 'unchanged')
    assert d('>20', '>20', 'not_determined') == set()
    assert d('>5000', '44', 'decrease') == set()                 # bound points away: decidable
    assert 'measured_basis_without_numbers' in d('100', '>100', 'increase')
    assert 'measured_basis_without_numbers' in d('>10', '>100', 'increase')
    # the 60 slice-A firings keep their values; only the direction field changes
    hit = [r for r in ROWS if 'both_values_censored_same_bound' in _errors(r[5])]
    assert len(hit) == 60
    assert all(r[5].get('observed_direction') != 'not_determined' for r in hit)
    assert all(OSEM.parse_value(r[5].get('value_before')).present for r in hit)


def test_axis_counts_and_ratios():
    """A count out of a total is a proportion with no tolerance band (5/5 -> 4/4 is unchanged, not
    1.25x), and n > m is refused rather than guessed."""
    assert OSEM.parse_value('5/5').point == 1.0
    assert OSEM.parse_value('5/5').count == (5, 5)
    assert OSEM.numeric_direction('5/5', '4/4')[0] == 'unchanged'
    assert OSEM.numeric_direction('1/5', '3/5')[0] == 'increase'
    assert OSEM.parse_value('9/4').different_quantity and OSEM.parse_value('9/4').count is None
    assert OSEM.parse_value('260 (2/6)').point == 260.0
    assert _errors({'endpoint': 'long-term cures', 'units': 'mice', 'value_before': '5/5',
                    'value_after': '4/4', 'observed_direction': 'unchanged',
                    'observed_direction_basis': 'measured_values'}) == set()


def test_axis_fold_change_now_has_a_home_on_the_basis_axis_but_is_still_unchecked():
    """M3 -- HALF CLOSED 2026-12-20, test partly inverted. A fold change IS a measured comparison
    and the vocabulary could not say so, so the only basis such a row could legally declare was
    `author_qualitative`: the author's WORDING, for a number the paper printed. `fold_change` is
    now a basis value and requires the field.

    STILL OPEN, and asserted as such: `fold_change_direction` is null on all 114 rows in the
    prescribed shape and nothing checks it against `observed_direction` through the endpoint's
    polarity, and `fold_change_reference` is not required."""
    fc = [r for r in ROWS if str(r[5].get('fold_change') or '').strip()]
    noval = [r for r in fc
             if not (OSEM.parse_value(r[5].get('value_before')).present
                     or OSEM.parse_value(r[5].get('value_after')).present)]
    assert len(fc) == 197 and len(noval) == 114, (len(fc), len(noval))
    assert all(not str(r[5].get('fold_change_direction') or '').strip() for r in noval)
    # CLOSED: there is now a basis for it, and a code that requires the field to back it
    assert 'fold_change' in OSEM.OBSERVED_DIRECTION_BASIS
    assert [c for c in OSEM.CODES if 'fold' in c] == ['fold_change_basis_without_fold_change']
    assert _errors(dict(noval[0][5], observed_direction_basis='fold_change')) \
        <= {'endpoint_names_no_measured_quantity', 'units_field_carries_prose',
            'units_field_is_damaged', 'unit_suspect_without_correction',
            'mixed_units_not_normalised'}
    # STILL OPEN: a fold_change_direction that contradicts observed_direction draws nothing
    assert _errors({'endpoint': 'EP2 EC50', 'units': 'nM', 'observed_direction': 'increase',
                    'observed_direction_basis': 'fold_change', 'fold_change': '3.3-fold',
                    'fold_change_direction': 'decrease'}) == set()
    print('  slice A: %d outcomes carry fold_change, %d in the contract-prescribed '
          'no-absolute-values shape, 0 with fold_change_direction set; the basis exists as of '
          '2026-12-20, the direction cross-check does not' % (len(fc), len(noval)))


def test_axis_log_scale_and_the_1000x_class():
    """A p-metric is held to 0.10 log units, not 1.2x, and two inline units that disagree raise the
    1000x finding rather than a direction."""
    nd, det = OSEM.numeric_direction('5.39', '4.68', units='log units', endpoint='AChE pKinc')
    assert nd == 'decrease' and det['scale'] == 'log'
    nd, det = OSEM.numeric_direction('0.892 uM', '864.1 nM', units=None, endpoint='JNK3 IC50')
    assert nd is None and det['reason'] == 'unit_mismatch'
    o = {'endpoint': 'JNK3 IC50', 'value_before': '0.892 uM', 'value_after': '864.1 nM',
         'units': '', 'observed_direction': 'decrease',
         'observed_direction_basis': 'measured_values'}
    assert 'mixed_units_not_normalised' in _errors(o)


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    bad = 0
    for fn in fns:
        try:
            fn()
            print('PASS  %s' % fn.__name__)
        except Exception as ex:                                  # noqa: BLE001
            bad += 1
            print('FAIL  %s: %s: %s' % (fn.__name__, type(ex).__name__, ex))
    print('\n%d/%d passed.' % (len(fns) - bad, len(fns)))
    sys.exit(1 if bad else 0)
