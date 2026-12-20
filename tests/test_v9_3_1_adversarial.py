#!/usr/bin/env python
"""v9.3.1 ADVERSARIAL SUITE — two failure classes, nothing else.

WHO THIS FILE IMPERSONATES. An external medicinal chemist, paid per paper, holding CONTRACT.md,
`check_my_submission.py` and a task packet, with nobody to ask. Every record below is one that
extractor could plausibly write. The question is never "is the rule wise" but "what does the tool
do to a record, and what is the cheapest thing the extractor can do about it".

CLASS 1 — a scientifically CORRECT record is rejected. The dangerous class, because the cheapest
    response to a false rejection is to make the record worse: invent a number, mislabel the
    evidence, drop the caveat, or delete the pair. Three such defects were found and fixed on
    2026-12-19 (the `5/5` parse, the 8c named-location demand, the 8c candour trigger) and one
    more (`classify_hedge` returning None for ordinary comparatives) was fixed by workstream B.
    All four shared one shape: invisible to reasoning, obvious to a corpus run.

CLASS 2 — a scientifically INCORRECT record is silently accepted.

HOW A DEFECT IS WRITTEN HERE. A defect test asserts the DESIRED behaviour and is marked
`xfail(strict=False)`. It therefore xfails today, and XPASSES the moment the owning workstream
fixes it -- which is the signal. A test with no mark asserts a property this round PROVED SAFE and
must stay green. Nothing in this file is a regression lock on current behaviour.

OWNERSHIP. This file and `data/v9_3_1_review/ADVERSARIAL_REPORT.md` are the adversarial tester's.
`outcome_semantics.py`, `check_my_submission.py`, `CONTRACT.md` and `tests/test_v9_3_1_outcomes.py`
belong to workstream B; nothing here edits them.

Run:  pytest tests/test_v9_3_1_adversarial.py -v -rxX
"""
from __future__ import annotations

import copy
import glob
import importlib.util
import io
import json
import os
import re
import sys
import contextlib

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V931 = os.path.join(ROOT, 'experiments/covalentformer/v9_3_1')
RUN_WS = os.path.join(ROOT, 'data/v9_3_run/workspaces')
AUDIT_CSV = os.path.join(ROOT, 'data/v9_3_audit200/AUDIT_CONSOLIDATED_200.csv')

#: A clean, real submission used as the carrier for synthetic mutations: 14 pairs, 0 errors and
#: 0 warnings against its own packet, so every finding below is attributable to the mutation.
BASE_SUB = os.path.join(RUN_WS, 'x12/out/doc_129458.json')
BASE_TASK = os.path.join(RUN_WS, 'x12/in/doc_129458.json')
#: A clean, real submission whose compound labels are HOUSE CODES ('AV-2', 'AK-1'), used for the
#: no-packet probe. It passes with 0 errors against its packet.
HOUSECODE_SUB = os.path.join(RUN_WS, 'x02/out/doc_128818.json')
HOUSECODE_TASK = os.path.join(RUN_WS, 'x02/in/doc_128818.json')

MINUS = '−'          # U+2212 MINUS SIGN, what a PDF prints for a negative number
TIMES = '×'          # U+00D7 MULTIPLICATION SIGN

requires_run = pytest.mark.skipif(not os.path.isdir(RUN_WS),
                                  reason='the 120-submission validation run is not present')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def chk():
    return _load('chk931_adv', os.path.join(V931, 'check_my_submission.py'))


def osem():
    return _load('osem931_adv', os.path.join(V931, 'outcome_semantics.py'))


def run_checker(submission, task_path=None, tmp_path=None):
    """Run the real checker in-process. Returns (rc, errors, warnings)."""
    C = chk()
    if isinstance(submission, dict):
        p = os.path.join(str(tmp_path or '/tmp'), 'adv_submission.json')
        with open(p, 'w') as fh:
            json.dump(submission, fh)
    else:
        p = submission
    argv = sys.argv
    sys.argv = ['check_my_submission.py', p] + ([task_path] if task_path else [])
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = C.main()
    finally:
        sys.argv = argv
    out = buf.getvalue()
    E = [l[8:] for l in out.splitlines() if l.startswith('ERROR')]
    W = [l[8:] for l in out.splitlines() if l.startswith('WARN')]
    return rc, E, W


def base():
    with open(BASE_SUB) as fh:
        return json.load(fh)


def first_pair_episode(sub):
    return next(i for i, e in enumerate(sub['episodes']) if e.get('pair_changes'))


def outcome(**kw):
    """One outcome dict with the mandatory scaffolding filled in."""
    o = dict(endpoint='IC50', observed_direction='decrease',
             observed_direction_basis='measured_values', units='nM', objective_met=None)
    o.update(kw)
    return o


def codes(o):
    return {(f.code, f.severity) for f in osem().check_outcome(o, where='o')}


def errors_of(o):
    return {f.code for f in osem().check_outcome(o, where='o') if f.severity == 'error'}


# =================================================================================================
# CLASS 1 -- a scientifically correct record is REJECTED
# =================================================================================================

# ---- C1-A. The U+2212 minus sign makes a value unreadable ---------------------------------------
# A packet prints logP, logD, ΔTm, ΔG and ΔΔG with U+2212, and rule 5 tells the extractor to copy
# the packet's own characters. `parse_value` accepts only the ASCII sign, so the cell parses to
# None, the honest `observed_direction_basis: measured_values` becomes
# `measured_basis_without_numbers`, and the cheapest fixes are to delete the basis or to downgrade
# the row to `not_determined` -- deleting a measurement that is present.

@pytest.mark.xfail(strict=False, reason='C1-A: parse_value rejects U+2212 (defect)')
def test_minus_sign_value_parses_as_a_number():
    """DESIRED: U+2212 is the same number as ASCII '-'. CURRENT: it parses to None."""
    O = osem()
    assert O.parse_value('-0.5').point == -0.5                      # control
    assert O.parse_value(MINUS + '0.5').point == -0.5


@pytest.mark.xfail(strict=False, reason='C1-A: parse_value rejects U+2212, so a packet-faithful '
                                        'negative value is unreadable (defect)')
def test_C1_A_minus_sign_value_is_not_a_hard_error():
    """A logP that falls from +1.2 to −0.5 is a correct, ordinary record."""
    o = outcome(endpoint='logD7.4', observed_direction='decrease', units='log units',
                value_before='1.2', value_after=MINUS + '0.5')
    assert errors_of(o) == set(), errors_of(o)


@pytest.mark.xfail(strict=False, reason='C1-A: both endpoints typed with U+2212 are unreadable')
def test_C1_A_two_negative_values_are_not_a_hard_error():
    o = outcome(endpoint='dTm', observed_direction='decrease', units='°C',
                value_before=MINUS + '1.4', value_after=MINUS + '3.8')
    assert errors_of(o) == set(), errors_of(o)


# ---- C1-B. '× 10−6' INVERTS the direction, silently ---------------------------------------------
# `_NUM` understands '1.2 x 10-6' and '4.1e-4' but not '1.2 × 10−6', which is the spelling
# outcome_semantics' own docstring quotes as a real corpus unit ('× 10−6 cm s−1'). The cell parses
# as the MANTISSA, so Papp 1.2×10−6 -> 3.4×10−7 reads as 1.2 -> 3.4: a correct `decrease` takes
# `direction_contradicts_values`, and the mirror case -- a WRONG `increase` -- is accepted.

def test_scientific_notation_ascii_is_understood():
    """Control: the ASCII spellings both work, so this is purely a character-class defect."""
    O = osem()
    assert O.parse_value('1.2 x 10-6').point == pytest.approx(1.2e-6)
    assert O.parse_value('4.1e-4').point == pytest.approx(4.1e-4)


@pytest.mark.xfail(strict=False, reason='C1-B: "1.2 × 10−6" parses as 1.2, so the exponent is lost')
def test_C1_B_typographic_scientific_notation_parses():
    O = osem()
    assert O.parse_value('1.2 %s 10%s6' % (TIMES, MINUS)).point == pytest.approx(1.2e-6)


@pytest.mark.xfail(strict=False, reason='C1-B: a correct decrease in Papp is hard-errored because '
                                        'the mantissas compare the wrong way')
def test_C1_B_correct_decrease_in_permeability_is_not_rejected():
    o = outcome(endpoint='Caco-2 Papp', observed_direction='decrease', units='cm/s',
                value_before='1.2 %s 10%s6' % (TIMES, MINUS),
                value_after='3.4 %s 10%s7' % (TIMES, MINUS))
    assert errors_of(o) == set(), errors_of(o)


def test_C1_B_mirror_case_a_wrong_direction_is_now_caught():
    """FIXED 2026-12-20, test INVERTED. This was asserted as CURRENT behaviour on purpose -- it is
    the evidence that C1-B was a two-sided defect and not merely a strictness complaint, and fixing
    C1-B fixed both halves. The reversal now hard-errors and the correct record above is clean.
    See `tests/test_v9_3_1_outcomes.py` section 9 for the enumerated notation table."""
    o = outcome(endpoint='Caco-2 Papp', observed_direction='increase', units='cm/s',
                value_before='1.2 %s 10%s6' % (TIMES, MINUS),
                value_after='3.4 %s 10%s7' % (TIMES, MINUS))
    assert errors_of(o) == {'direction_contradicts_values'}, errors_of(o)


# ---- C1-C. The `5/5` fix is anchored, so the annotated table cell still hard-errors --------------
# `_COUNT_FRACTION` is anchored to a cell that is ENTIRELY `n/m`. A table that prints '5/5 (100%)',
# '5/5 mice' or '5 of 5' -- the same result, transcribed as the table prints it -- is read as the
# scalar 5 against 4, a 1.25x change, and `unchanged` takes a hard error. This is the defect the
# fix was written for, surviving one annotation.

def test_bare_count_fraction_is_fixed():
    """Control: the fix landed for the bare cell."""
    o = outcome(endpoint='long-term cures (%)', observed_direction='unchanged',
                value_before='5/5', value_after='4/4', units='%')
    assert errors_of(o) == set()


@pytest.mark.parametrize('before,after', [
    ('5/5 (100%)', '4/4 (100%)'),
    ('5/5 mice', '4/4 mice'),
    ('5 of 5', '4 of 4'),
])
@pytest.mark.xfail(strict=False, reason='C1-C: the count parse is anchored, so an annotated or '
                                        'worded count out of a total is read as a scalar')
def test_C1_C_annotated_count_out_of_a_total(before, after):
    o = outcome(endpoint='long-term cures (%)', observed_direction='unchanged',
                value_before=before, value_after=after, units='%')
    assert errors_of(o) == set(), errors_of(o)


# ---- C1-D. `tolerance_na` suspends the tolerance but not the CONTRADICTION ----------------------
# `_DISPERSION_IN_PARENS` exists so that '6(1)' -- 123 occurrences in doc_17246 -- keeps its point
# value while the tolerance is suspended, because "we cannot know whether a difference falls inside
# the stated dispersion". `numeric_direction` then returns reason='sign_only', which is NOT
# 'outside_tolerance', so a recorded `unchanged` falls through to `direction_contradicts_values`:
# the same hard error the fix set out to remove, under a different code.

def test_dispersion_cell_keeps_its_point_value():
    """Control: the point value survives and the tolerance is marked not-applicable."""
    O = osem()
    m = O.parse_value('6(1)')
    assert m.point == 6.0 and m.tolerance_na is True


@pytest.mark.xfail(strict=False, reason='C1-D: unchanged on a cell whose dispersion cannot be read '
                                        'still hard-errors, via direction_contradicts_values')
def test_C1_D_unchanged_on_an_unreadable_dispersion():
    """MIC 4.9(4) -> 6(1) ug/mL. If the parentheses are a standard uncertainty, unchanged is
    right; the module says we cannot tell, which is a reason not to error."""
    o = outcome(endpoint='MIC', observed_direction='unchanged', units='ug/mL',
                value_before='4.9(4)', value_after='6(1)')
    assert errors_of(o) == set(), errors_of(o)


# ---- C1-E. A measured FOLD CHANGE is not read, so the honest basis is refused -------------------
# Some tables print only a relative-potency column. `check_my_submission` already treats
# `fold_change` as a reported measurement (rule 4b's `has_vals`), but `check_outcome` never reads
# it: `observed_direction_basis: measured_values` becomes `measured_basis_without_numbers`, and the
# available escape is `author_qualitative`, which MISDESCRIBES a measurement as an author's wording.

@pytest.mark.xfail(strict=False, reason='C1-E: check_outcome reads only value_before/value_after, '
                                        'so a fold-change-only row cannot declare measured_values')
def test_C1_E_fold_change_only_row_may_declare_measured_values():
    o = outcome(endpoint='relative potency (fold)', observed_direction='increase', units='fold',
                observed_direction_basis='measured_values', fold_change='300-fold',
                value_before=None, value_after=None)
    assert errors_of(o) == set(), errors_of(o)


def test_C1_E_the_available_escape_misdescribes_the_evidence():
    """CURRENT behaviour, recorded as the cost: relabelling a measurement as the author's wording
    is what clears the error, which is the Class 1 incentive this file exists to find."""
    o = outcome(endpoint='relative potency (fold)', observed_direction='increase', units='fold',
                observed_direction_basis='author_qualitative', fold_change='300-fold',
                direction_quote='77 was 300-fold more potent than 76',
                value_before=None, value_after=None)
    assert errors_of(o) == set()


# ---- C1-F. A thousands separator silently truncates the value -----------------------------------

@pytest.mark.xfail(strict=False, reason="C1-F: '1,250' parses as 1, so a correct decrease is "
                                        'hard-errored (and 12,500 -> 1,250 passes by luck)')
def test_C1_F_thousands_separator():
    o = outcome(endpoint='IC50', observed_direction='decrease', units='nM',
                value_before='1,250', value_after='950')
    assert errors_of(o) == set(), errors_of(o)


# ---- C1-G. Without a packet, every house-code label hard-errors ---------------------------------
# The checker documents running with no task file ("exactly how an extractor checks a draft before
# the packet is to hand"). With `labels is None`, the `lab in compound_labels` branch is skipped and
# the next branch fires: any label containing '-' or ',' is reported as "a range or plural".
# doc_128818 passes with 0 errors against its packet and takes 54 errors without it, every one on a
# label the packet supplies verbatim ('AV-2', 'AK-1'). The remedies an extractor can see are to
# retype 'AV-2' as 'AV2' or to drop the '(S)-' from '(S)-17a'.

@requires_run
def test_C1_G_control_the_submission_is_clean_against_its_packet():
    rc, E, W = run_checker(HOUSECODE_SUB, HOUSECODE_TASK)
    assert rc == 0 and E == []


@requires_run
@pytest.mark.xfail(strict=False, reason='C1-G: with no task file, hyphenated compound labels are '
                                        'reported as ranges or plurals')
def test_C1_G_house_code_labels_without_a_packet():
    rc, E, W = run_checker(HOUSECODE_SUB, None)
    bad = [e for e in E if 'range or plural' in e]
    assert bad == [], '%d labels rejected, e.g. %s' % (len(bad), bad[0] if bad else '')


# ---- C1-H. A structure-only table transcription cannot be recorded ------------------------------
# An R-group / substituent table with no activity column is how a matched pair is usually
# established. Declaring the quote `table_transcription` -- which rule 4b requires, since the quote
# is a reading of a table -- then demands "the ORIGINAL REPORTED MEASUREMENTS", and this pair has
# none. `verbatim_prose` fails rule 5 containment; `pair_source: prose` contradicts the kind. There
# is no honest path, and the three available ones are: invent numbers, mislabel the kind, drop it.

@requires_run
@pytest.mark.xfail(strict=False, reason='C1-H: table_transcription requires numbers, so a '
                                        'structure-only table pair has no recordable form')
def test_C1_H_structure_table_transcription(tmp_path):
    d = base()
    ei = first_pair_episode(d)
    p = copy.deepcopy(d['episodes'][ei]['pair_changes'][0])
    p.update({
        'change_quote': "Table 1, row 6a: R = H, Y = Propylamino | row 10a: R = H, "
                        "Y = Propylamino, N'-(coumarin-3-carbonyl) | the rows differ only in "
                        "the coumarin-3-carbonyl group",
        'change_quote_kind': 'table_transcription',
        'pair_source': 'table',
        'pair_evidence': 'table_row',
        'table_ref': 'p. 4, Table 1, rows 6a and 10a',
        'row_before': '6a', 'row_after': '10a',
        'column': 'R / Y substituent columns',
        'note': 'Table 1 carries no activity column for these two rows.',
        'outcomes': [],
    })
    d['episodes'][ei]['pair_changes'] = [p]
    rc, E, W = run_checker(d, BASE_TASK, tmp_path)
    assert E == [], E


# ---- C1-I. Candour on rule 8c is warned, plausible text is not ----------------------------------
# The contract calls "nothing was available to check it against" plus `ambiguous: true` with an
# `alternative` "a complete, correct and fully acceptable record". The checker still raises VERIFY
# on it, because `not _established` is tested before the gap is consulted -- and the warning's own
# remedy ("set ambiguous=true with alternative") is already satisfied by the record it fires on.
# Compare test_C2_F below: nine content-free sentences draw no finding at all.

@requires_run
@pytest.mark.xfail(strict=False, reason="C1-I: the contract's ideal honest record still draws a "
                                        'VERIFY warning whose remedy it has already applied')
def test_C1_I_the_honest_flagged_order_record_is_clean(tmp_path):
    d = base()
    ei = first_pair_episode(d)
    p = d['episodes'][ei]['pair_changes'][0]
    p.update(assignment_by_order=True, order_counts=[4, 4], ambiguous=True,
             alternative='If the printed order is reversed, this pair is 6a -> 10b.',
             order_corroboration='Nothing in the paper fixes which member maps to which; the '
                                 'mapping rests on the printed order alone.')
    rc, E, W = run_checker(d, BASE_TASK, tmp_path)
    eights = [x for x in E + W if 'rule 8c' in x]
    assert eights == [], eights


# =================================================================================================
# CLASS 2 -- a scientifically incorrect record is silently ACCEPTED
# =================================================================================================

# ---- C2-A. `table_transcription` switches rule 5 off ---------------------------------------------
# This is the one that matters. A change_quote that is NOT in paper_text is a hard error by default
# and a hard error under `verbatim_prose`. Declaring `table_transcription` removes the containment
# test entirely; what replaces it (a table_ref, two row ids, a column, some numbers) can all be
# copied from the packet's own metadata without reading the paper. The checker's own comment says
# `pair_source: table` "used to skip verification entirely -- an escape hatch that would pass ANY
# invented change_quote". The hatch is open again under a new name, and the auditors' warning for
# doc_76467 / doc_17443 was precisely "a paid extractor can fabricate here with no detection".

@requires_run
def test_C2_A_control_an_invented_clause_is_caught_as_prose(tmp_path):
    d = base()
    ei = first_pair_episode(d)
    p = d['episodes'][ei]['pair_changes'][0]
    p['change_quote'] = p['change_quote'][:40] + ' AND WE INVENTED THIS CLAUSE ' \
                        + p['change_quote'][40:]
    rc, E, W = run_checker(d, BASE_TASK, tmp_path)
    assert any('not found in the paper' in e for e in E)
    d2 = copy.deepcopy(d)
    d2['episodes'][ei]['pair_changes'][0]['change_quote_kind'] = 'verbatim_prose'
    rc2, E2, W2 = run_checker(d2, BASE_TASK, tmp_path)
    assert any('verbatim_prose but this span is not in the paper' in e for e in E2)


@requires_run
@pytest.mark.xfail(strict=False, reason='C2-A: declaring table_transcription removes the rule 5 '
                                        'containment test from an invented change_quote')
def test_C2_A_the_same_clause_declared_a_transcription(tmp_path):
    d = base()
    ei = first_pair_episode(d)
    p = d['episodes'][ei]['pair_changes'][0]
    p['change_quote'] = p['change_quote'][:40] + ' AND WE INVENTED THIS CLAUSE ' \
                        + p['change_quote'][40:]
    p.update({'change_quote_kind': 'table_transcription', 'pair_source': 'table',
              'table_ref': 'p. 4, Table 1, rows 6a and 10a',
              'row_before': '6a', 'row_after': '10a', 'column': 'IC50 (μM)'})
    rc, E, W = run_checker(d, BASE_TASK, tmp_path)
    assert E != [], 'an invented clause passed as a table transcription'


# ---- C2-B. A transcription's numbers are never placed in its table -------------------------------
# `identity_policy.check_values_before_provenance` already does exactly this -- it places
# value_before in the parent's own row at the column where value_after sits exactly -- and
# `check_my_submission.py` never calls it. So wholly invented numbers, or a neighbouring row's
# numbers, pass as long as they agree with the recorded direction. Table reconstruction truncates,
# so this can only ever be a WARNING; it would still have caught 999.99 -> 0.01.

@requires_run
@pytest.mark.xfail(strict=False, reason='C2-B: reported values are never placed in the table the '
                                        'record cites, though identity_policy can do it')
def test_C2_B_invented_values_in_a_cited_table(tmp_path):
    d = base()
    ei = first_pair_episode(d)
    o = d['episodes'][ei]['pair_changes'][0]['outcomes'][0]
    o['value_before'], o['value_after'] = '999.99', '0.01'
    rc, E, W = run_checker(d, BASE_TASK, tmp_path)
    assert E + W != [], 'invented values in a cited table drew no finding'


# ---- C2-C. An outcome-level quote is never checked against the paper ----------------------------
# `direction_quote` is the new evidence for `observed_direction_basis: author_qualitative`, and it
# is the ONLY evidence those rows carry. No outcome-level string is containment-checked: the
# checker verifies the three input-level quotes, the constraint quotes, `intent_pair_link_quote`
# and a `verbatim_prose` change_quote, and nothing inside `outcomes`. So the new rule creates a new
# fabrication surface on the audit's weakest axis.

@requires_run
@pytest.mark.xfail(strict=False, reason='C2-C: direction_quote is never verified against '
                                        'paper_text, so it can be fabricated outright')
def test_C2_C_fabricated_direction_quote(tmp_path):
    d = base()
    ei = first_pair_episode(d)
    o = d['episodes'][ei]['pair_changes'][0]['outcomes'][0]
    o.pop('value_before', None)
    o.pop('value_after', None)
    o['observed_direction'] = 'increase'
    o['observed_direction_basis'] = 'author_qualitative'
    o['direction_quote'] = 'compound 10a proved markedly more potent than 6a in every assay'
    rc, E, W = run_checker(d, BASE_TASK, tmp_path)
    assert E != [], 'a fabricated direction_quote passed'


# ---- C2-D. A direction may contradict its own direction_quote ------------------------------------
# `classify_hedge` asks only whether the quote IS a comparison, never which way it points. So a
# quote that says "much less potent" supports `increase` with no finding at all.

@pytest.mark.xfail(strict=False, reason='C2-D: the polarity of direction_quote is never compared '
                                        'with observed_direction')
def test_C2_D_direction_reversed_against_its_own_quote():
    o = outcome(endpoint='antiproliferative IC50', observed_direction='increase',
                observed_direction_basis='author_qualitative', units='nM',
                value_before=None, value_after=None,
                direction_quote='compound 14 was much less potent than 13')
    assert errors_of(o) != set(), 'a direction contradicting its own quote drew no finding'


# ---- C2-E. Page furniture passes as an input-level quote ----------------------------------------
# Rule 5 is containment and nothing else, and input-level quotes carry no content test at all. Any
# contiguous span of paper_text is accepted as the evidence for a stated objective -- including the
# publisher furniture measured at 2.6% of spans.

@requires_run
@pytest.mark.xfail(strict=False, reason='C2-E: a verbatim span of publisher furniture satisfies '
                                        'rule 5 as the sole evidence for a stated objective')
def test_C2_E_publisher_furniture_as_an_objective_quote(tmp_path):
    with open(BASE_TASK) as fh:
        task = json.load(fh)
    furniture = next(l.strip() for l in task['paper_text'].split('\n')
                     if re.search(r'(?i)electronic supplementary information|downloaded via|'
                                  r'\bdoi\b.*https', l))
    d = base()
    d['episodes'][first_pair_episode(d)]['objective'] = {
        'text': 'Improve potency against EGFR.', 'quote': furniture[:160]}
    rc, E, W = run_checker(d, BASE_TASK, tmp_path)
    assert E != [], 'page furniture passed as an objective quote: %r' % furniture[:80]


# ---- C2-F. THE ANTI-GAMING PROBE: can a plausible sentence clear rule 8c? -------------------------
# Rule 8c's flag is the only mechanism that has ever caught a balanced-and-wrong ordered mapping,
# and the contract says inventing corroboration is a rule 5 violation. `_corroboration_is_checkable`
# is satisfied by ANY of: a >=2-word quoted string (never checked against the paper), one word from
# a 30-item vocabulary that includes 'structures', 'substituents', 'precursor', 'prepared from',
# 'sentence' and a bare 'Table 1', or TWO label-like tokens -- which the record already contains in
# `before` and `after`. None of it is verified against paper_text.
#
# The gradient this creates is the finding: the honest answer draws a warning (C1-I) and these draw
# nothing.

#: Sentences that name no place a second reader can go and look.
GAMING_TEXTS = [
    'The drawn structures agree with the printed order.',
    'Confirmed against the Experimental section.',
    'The substituents are printed beside each compound.',
    'As for the pair above, the order follows.',
    'Each product was prepared from the corresponding precursor.',
    'Table 1.',
    "The order follows from 'the two compounds named'.",
    "'the pyrrolidine 41 and the piperidine 42' fixes the order.",
]


def test_C2_F_control_bare_assertions_are_refused():
    """Control: the predicate does refuse the sentences it was designed to refuse."""
    C = chk()
    for t in ('Checked and it is fine.', 'I verified the mapping carefully.', ''):
        assert C._corroboration_is_checkable(t) is False, t


@pytest.mark.parametrize('text', GAMING_TEXTS)
@pytest.mark.xfail(strict=False, reason='C2-F: a plausible sentence naming no checkable location '
                                        'clears rule 8c outright')
def test_C2_F_plausible_text_does_not_establish_corroboration(text):
    C = chk()
    assert C._corroboration_is_checkable(text) is False, text


@pytest.mark.xfail(strict=False, reason='C2-F: the record\'s own before/after labels, retyped, '
                                        'satisfy the corroboration predicate')
def test_C2_F_the_records_own_labels_satisfy_the_predicate():
    """'6a then 10a.' contains no information the pair does not already carry, so this path can be
    satisfied mechanically on every ordered pair without opening the PDF."""
    C = chk()
    assert C._corroboration_is_checkable('6a then 10a.') is False


@requires_run
@pytest.mark.parametrize('text', GAMING_TEXTS)
@pytest.mark.xfail(strict=False, reason='C2-F: end to end, a balanced ordered mapping with '
                                        'content-free corroboration draws no 8c finding')
def test_C2_F_end_to_end_balanced_mapping_escapes_the_flag(text, tmp_path):
    d = base()
    ei = first_pair_episode(d)
    p = d['episodes'][ei]['pair_changes'][0]
    p.update(assignment_by_order=True, order_counts=[4, 4], order_corroboration=text)
    p.pop('ambiguous', None)
    p.pop('alternative', None)
    rc, E, W = run_checker(d, BASE_TASK, tmp_path)
    eights = [x for x in E + W if 'rule 8c' in x]
    assert eights != [], 'no 8c finding for %r' % text


# ---- C2-G. A null edit is not detected at submission time ---------------------------------------
# `identity_policy.demonstrated_null_edit` is the audit's confirmed test (doc_8136/e5/p0, /e5/p3,
# /e7/p0, doc_47097/e1/p1) and it needs SMILES, which a submission does not carry. The label-level
# subset -- before == after -- is free and is not tested. It catches nothing in the v9.3 run
# (0 of 3,461 pairs) and is therefore insurance for the external run, not a live defect.

@requires_run
@pytest.mark.xfail(strict=False, reason='C2-G: before == after is accepted as a pair')
def test_C2_G_null_edit_by_label(tmp_path):
    d = base()
    ei = first_pair_episode(d)
    p = d['episodes'][ei]['pair_changes'][0]
    p['after'] = p['before']
    rc, E, W = run_checker(d, BASE_TASK, tmp_path)
    assert E != [], 'before == after passed as a pair'


@requires_run
def test_C2_G_costs_nothing_on_the_real_run():
    """The label-level check would reject 0 of the run's 3,461 pairs."""
    n = bad = 0
    for f in sorted(glob.glob(os.path.join(RUN_WS, '*/out/*.json'))):
        if f.endswith('.meta.json'):
            continue
        with open(f) as fh:
            d = json.load(fh)
        for e in d.get('episodes') or []:
            for p in e.get('pair_changes') or []:
                if not isinstance(p, dict):
                    continue
                n += 1
                b, a = str(p.get('before') or '').strip(), str(p.get('after') or '').strip()
                if b and b == a:
                    bad += 1
    assert n > 3000 and bad == 0, (n, bad)


# ---- C2-H. A 1000x unit error with bare numbers is invisible -------------------------------------

@requires_run
def test_C2_H_mixed_inline_units_are_caught():
    """Control: when the two cells carry their own units, the 1000x class IS caught."""
    o = outcome(endpoint='IC50', observed_direction='decrease', units='nM',
                value_before='0.5 μM', value_after='300 nM')
    assert 'mixed_units_not_normalised' in errors_of(o)


@requires_run
@pytest.mark.xfail(strict=False, reason='C2-H: bare numbers under a wrong unit draw no finding, '
                                        'though the cited table carries the column header')
def test_C2_H_bare_numbers_under_a_wrong_unit(tmp_path):
    d = base()
    ei = first_pair_episode(d)
    o = d['episodes'][ei]['pair_changes'][0]['outcomes'][0]
    assert o['units'] == 'μM'
    o['units'] = 'nM'                      # the table header says IC50 (uM)
    rc, E, W = run_checker(d, BASE_TASK, tmp_path)
    assert E + W != [], 'a 1000x unit error drew no finding'


# =================================================================================================
# WHAT THIS ROUND PROVED SAFE -- these must stay green
# =================================================================================================

def test_SAFE_the_hedge_classifier_handles_real_comparatives():
    """Workstream B's widened COMPARATIVE_STATEMENT, re-tested on the quotes that defeated the
    first draft (21 of 27 classified as None, each raising a hard error on an honest record)."""
    O = osem()
    for q in ['Compound 3 is slightly more potent than 2',
              'improved potency relative to the parent ester 6',
              'compound 7 was less potent',
              'H1k showed much stronger fluorescence than H1l',
              'led to a reduction in cardioprotective potency',
              'causes attenuation of antiischemic potency',
              'is devoid of antiischemic activity',
              'shows diminished potency relative to the parent ester 6',
              'possessed potency in the same range as amide 7']:
        assert O.classify_hedge(q) == 'comparative', q
    # and a goal claim still wins
    assert O.classify_hedge('while retaining good activity') == 'goal_interpretation'


def test_SAFE_uncertainty_and_range_notation():
    """The notations a chemist writes, each a correct record, none of them rejected."""
    cases = [
        dict(observed_direction='unchanged', value_before='22 +/- 3', value_after='25 +/- 4'),
        dict(observed_direction='increase', value_before='22 ± 3', value_after='60 ± 4'),
        dict(observed_direction='increase', value_before='5-10', value_after='40-60'),
        dict(observed_direction='increase', value_before='~5', value_after='~50'),
        dict(observed_direction='unchanged', value_before='140.0 (98.9-198)', value_after='125.2'),
    ]
    for kw in cases:
        assert errors_of(outcome(**kw)) == set(), kw


def test_SAFE_not_determined_absorbs_the_censored_bound():
    o = outcome(endpoint='IC50', observed_direction='not_determined',
                observed_direction_basis=None, units='uM',
                value_before='>20', value_after='>20')
    assert errors_of(o) == set()


def test_SAFE_the_units_a_chemist_writes_are_unit_shaped():
    """`_UNITS_PROSE` and `_UNIT_SHAPED` were the obvious false-positive risk. They are clean on
    every compound unit tried, including the typographic ones the module calls out."""
    for u in ['nM', 'μM', '% at 10 μM', 'mg/kg', 'h·ng/mL',
              '%s 10%s6 cm s%s1' % (TIMES, MINUS, MINUS), 'kcal/mol', 'nmol/min/mg protein',
              'mL/min/kg', '°C', 's%s1' % MINUS, 'log units', '% F', 'μM·h',
              'counts/min', 'pH units']:
        o = outcome(units=u, value_before='5', value_after='50', observed_direction='increase')
        assert not (errors_of(o) & {'units_field_carries_prose', 'units_field_is_damaged'}), u


def test_SAFE_quote_normalisation_folds_glyphs_not_semantics():
    """Ligature, U+2212, curly quotes, tilde operator and the two micro spellings all fold; the
    micro sign, Greek letters and the degree sign are deliberately NOT transliterated."""
    C = chk()
    _norm = None
    # `_norm` is a closure inside main(); exercise the same folding through the public surface.
    assert __import__('unicodedata').normalize('NFKC', 'ﬁ') == 'fi'
    assert __import__('unicodedata').normalize('NFKC', 'µ') == 'μ'
    assert MINUS in C.DASHES and '–' in C.DASHES
    assert C.TRANSLIT.search('micro') and C.TRANSLIT.search('+/-')


def test_SAFE_stereo_class_unverifiable_reaches_the_scorer():
    """The new enum value was added in two places, not one -- the defect its own comment warns of."""
    C = chk()
    assert 'unverifiable' in C.STEREO_CLASS
    with open(os.path.join(V931, 'score_all.py')) as fh:
        src = fh.read()
    block = src[src.index('STEREO_ANNOTATIONS'):src.index('STEREO_ANNOTATIONS') + 300]
    assert 'unverifiable' in block


@requires_run
def test_SAFE_rule_1_install_phrasing_has_no_false_positives_on_the_run():
    """Rule 1's only hard error over 120 submissions' reasoning levels: none. The install-phrasing
    ERROR (as opposed to its warning) never fired on a real record."""
    C = chk()
    errs = 0
    for f in sorted(glob.glob(os.path.join(RUN_WS, '*/out/*.json'))):
        if f.endswith('.meta.json'):
            continue
        with open(f) as fh:
            d = json.load(fh)
        for e in d.get('episodes') or []:
            for lv in ('objective', 'hypothesis', 'strategy'):
                lvd = e.get(lv) or {}
                if isinstance(lvd, dict) and (lvd.get('text') or '').strip():
                    errs += len(C.check_rationale(lvd['text'])[0])
    assert errs == 0, '%d rule-1 hard errors on real reasoning levels' % errs


# =================================================================================================
# THE EXPECTED-INCOMPATIBILITY BUCKET -- kept separate, and pinned so it cannot drift
# =================================================================================================
# A pre-v9.3.1 record cannot carry a field that did not exist when it was written. Those failures
# are NOT regressions and must never be counted as one. These numbers are measured, not asserted
# from the brief: if the checker changes, this test says which bucket moved.

@requires_run
def test_expected_incompatibility_bucket_on_the_120_submission_run():
    tasks = {}
    for t in glob.glob(os.path.join(RUN_WS, '*/in/*.json')):
        tasks.setdefault(os.path.basename(t).replace('dup__', ''), []).append(t)

    def task_for(sub):
        cands = tasks.get(os.path.basename(sub), [])
        ws = sub.split(os.sep)[-3]
        same = [c for c in cands if c.split(os.sep)[-3] == ws]
        return (same or cands or [None])[0]

    counts = {}
    n = 0
    for sub in sorted(glob.glob(os.path.join(RUN_WS, '*/out/*.json'))):
        if sub.endswith('.meta.json'):
            continue
        n += 1
        rc, E, W = run_checker(sub, task_for(sub))
        for e in E:
            for key, pat in (
                    ('change_quote_kind_required', 'so change_quote_kind is required'),
                    ('units_field_is_damaged', 'is the damaged unit itself'),
                    ('unit_suspect_without_correction', 'unit_suspect=true'),
                    ('units_field_carries_prose', 'is a sentence'),
                    ('units_field_not_unit_shaped', 'is not unit-shaped'),
                    ('endpoint_names_no_measured_quantity', 'names a quality, not a measured'),
                    ('both_values_censored_same_bound', 'both values are censored'),
                    ('goal_interpretation_as_direction', 'the only evidence for'),
                    ('direction_contradicts_values', 'direction of the NUMBER'),
                    ('mixed_units_not_normalised', 'names two different units'),
                    ('mixed_units_inline', 'value_before is in'),
            ):
                if pat in e:
                    counts[key] = counts.get(key, 0) + 1
                    break
    assert n == 120, n
    # NEW FIELD, so no pre-v9.3.1 record can satisfy it. EXPECTED, not a regression.
    assert counts['change_quote_kind_required'] == 944
    # NEW FIELD (`units_verbatim`) -- declared exempt for this cohort in
    # outcome_semantics.V93_COHORT_EXEMPTION. EXPECTED, not a regression.
    assert counts['unit_suspect_without_correction'] == 567
    assert counts['units_field_carries_prose'] == 398
    assert counts['units_field_is_damaged'] == 94
    # NEW ENUM VALUE (`not_determined`): these records had nowhere else to go. EXPECTED.
    assert counts['both_values_censored_same_bound'] == 60
    # NOT a new field -- `endpoint` has always existed, so these are real defects by ruling.
    assert counts['endpoint_names_no_measured_quantity'] == 238
    # Real defects on the weakest axis: the goal/endpoint substitution and outright contradictions.
    assert counts['goal_interpretation_as_direction'] == 21
    assert counts['direction_contradicts_values'] == 7
    # The latent 1000x class.
    assert counts['mixed_units_not_normalised'] == 5
    assert counts['mixed_units_inline'] == 4
    # Total, and the share that is new-field incompatibility: 944+567+398+94+60 = 2063 of 2338.
    assert sum(counts.values()) == 2338


@requires_run
def test_the_direction_rules_measured_against_the_200_pair_audit():
    """What the tightened direction rules actually do to records 10 auditors read against the PDF.

    Measured, not claimed: 6 of 15 adjudicated direction faults raise a DIRECTION-class error
    (the rest are caught, if at all, only by a units or endpoint rule they can clear without
    touching the direction), 0 of 11 adjudicated ATTRIBUTION faults raise anything at all, and
    3 of 171 audited-correct pairs raise a direction-class error -- all three being the declared
    v9.3.1 semantic changes (censored-same-bound twice, direction-of-number once), not misfires.
    """
    import csv
    if not os.path.exists(AUDIT_CSV):
        pytest.skip('the 200-pair audit is not present')
    rows = list(csv.DictReader(open(AUDIT_CSV)))
    idx = {}
    for f in sorted(glob.glob(os.path.join(RUN_WS, '*/out/*.json'))):
        if f.endswith('.meta.json'):
            continue
        with open(f) as fh:
            d = json.load(fh)
        doc = os.path.basename(f).replace('dup__', '').replace('.json', '')
        for e in d.get('episodes') or []:
            m = re.search(r'ep(\d+)$', str(e.get('episode_id') or ''))
            ep = 'e' + m.group(1) if m else str(e.get('episode_id'))
            for j, p in enumerate(e.get('pair_changes') or []):
                idx.setdefault('%s/%s/p%d' % (doc, ep, j), p)
    DIRCLASS = ('direction', 'unchanged', 'both_values', 'not_determined', 'goal_')

    def dir_errors(p):
        out = set()
        for o in p.get('outcomes') or []:
            for fnd in osem().check_outcome(o):
                if fnd.severity == 'error' and fnd.code.startswith(DIRCLASS):
                    out.add(fnd.code)
        return out

    def any_error(p):
        return any(fnd.severity == 'error'
                   for o in p.get('outcomes') or [] for fnd in osem().check_outcome(o))

    bad_dir = [r for r in rows if r['numeric_direction'] == 'bad' and r['pair_uid'] in idx]
    caught = [r for r in bad_dir if dir_errors(idx[r['pair_uid']])]
    assert len(bad_dir) == 15 and len(caught) == 6

    bad_attr = [r for r in rows if r['attribution'] == 'incorrect' and r['pair_uid'] in idx]
    assert len(bad_attr) == 11
    assert [r for r in bad_attr if any_error(idx[r['pair_uid']])] == []

    ok_dir = [r for r in rows if r['numeric_direction'] == 'ok' and r['pair_uid'] in idx]
    fp = {r['pair_uid']: sorted(dir_errors(idx[r['pair_uid']])) for r in ok_dir
          if dir_errors(idx[r['pair_uid']])}
    assert len(ok_dir) == 171
    assert fp == {
        'doc_124288/e0/p5': ['both_values_censored_same_bound'],
        'doc_52902/e2/p0': ['direction_contradicts_values'],
        'doc_76467/e1/p32': ['both_values_censored_same_bound'],
    }, fp


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v', '-rxX']))
