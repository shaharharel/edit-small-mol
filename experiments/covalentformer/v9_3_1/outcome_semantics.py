#!/usr/bin/env python3
"""Outcome semantics for v9.3.1 -- the numerical axis (direction, units, values).

WHY THIS MODULE EXISTS. The blinded 200-pair audit (10 auditors, every record checked against its
source PDF) measured the numerical axis as the weakest part of the dataset:

    direction   15 wrong of 190 checkable   92.1% raw / 89.0% population-weighted  <- weakest axis
    units        8 wrong of 149 checkable   94.6% raw / 92.2% weighted             <- the 1000x class
    values       1 wrong of 148 checkable   99.3% raw / 98.9% weighted

Values are near-perfect WHEN PRESENT. The faults are SEMANTIC: the contract never said what
`observed_direction` means when the numbers are absent, when they are censored at the same bound,
when the endpoints of one pair move in opposite directions, or when the printed unit is known to be
wrong. Extractors filled those holes individually, and the machine-readable fields disagree with the
prose notes that diagnose them.

This module is the one place where those semantics live. `check_my_submission.py` imports it so the
checker, the contract and the tests cannot drift apart (the same failure mode Appendix A's enum test
was built for). It computes; it never edits a record.

WHAT IT ADDS TO THE SCHEMA (all additive -- no existing field changes meaning except `units`):

    observed_direction        += not_determined        missing evidence, distinguishable from
                                                      an author's explicit qualitative statement
    observed_direction_basis   measured_values | author_qualitative
    direction_quote            the comparative sentence, required for author_qualitative
    units                      the CORRECTED, machine-readable unit (was: the damaged one)
    units_verbatim             exactly what the packet printed
    value_before_normalised    numeric, in `units`
    value_after_normalised     numeric, in `units`

THE BINDING DISTINCTION, from the lead: *a numerical increase from 45 to 73 nM is an increase in the
measured endpoint; "no further benefit" is a qualitative interpretation of that outcome.* Both are
recordable. Only the first belongs in `observed_direction`; the second belongs in `objective_met`
(+ `objective_met_basis: author_stated`) and the note, which already exist.

MEASURED ON THE REAL CORPUS (data/v9_3_run_export/v9_2_source_records.jsonl, 100 papers,
3,021 pairs, 5,081 outcomes) -- see tests/test_v9_3_1_outcomes.py, which recomputes every number:

    unit_suspect = true                                       556 outcomes
      ... whose `units` field holds PROSE, not a unit         387  ("10-8 mol as printed; see the note")
      ... whose `units` field holds the DAMAGED unit           66  ("mM" where the PDF meant uM)
      ... carrying a corrected machine-readable unit             0  <- the defect, exactly
    units empty while at least one value is present           313
      ... before/after carrying DIFFERENT inline units           3  <- latent 1000x
    observed_direction = unchanged                            391
      ... with two commensurable numbers                       160
      ... outside the 1.2x tolerance                             7
      ... with no usable numeric comparison                    231
    both values censored at the SAME bound (">20" -> ">20")     49  -- all recorded `unchanged`
    endpoint naming no measured quantity at all               207
    pairs whose outcomes already disagree in SIGN             353  (11.7%) -- the schema supports it

HOW THE CHECKER WIRES THIS IN (workstream D owns check_my_submission.py; this is the whole change):

    import outcome_semantics as OSEM
    DIRS = set(OSEM.OBSERVED_DIRECTIONS)                       # adds `not_determined`
    ENUMS['observed_direction_basis'] = set(OSEM.OBSERVED_DIRECTION_BASIS)   # new key
    ...
    for oi, o in enumerate(p.get('outcomes') or []):
        for f in OSEM.check_outcome(o, where='%s outcome %d' % (w, oi)):
            (E if f.severity == 'error' else W).append(f.message)

The exporter needs five new keys in OUTCOME_FIELD_MAP (`observed_direction_basis`,
`direction_quote`, `units_verbatim`, `value_before_normalised`, `value_after_normalised`); until
then its own integrity guard refuses any record that carries them, which
`tests/test_v9_3_1_outcomes.py::test_the_new_fields_are_blocked_by_the_exporter_until_its_map_is_extended`
proves rather than assumes.
"""
from __future__ import annotations

import re
import unicodedata

# --------------------------------------------------------------------------------------------
# Vocabulary. The checker's ENUMS and CONTRACT.md Appendix A both take these from here.
# --------------------------------------------------------------------------------------------

#: `not_determined` is the addition. It is NOT a quality judgement and NOT a reason to drop the row:
#: it says the evidence for a sign is not in the record. The audit's single largest direction-fault
#: group (a06: 15 records over 12 papers) is a sign inferred from a prose hedge -- "retaining good
#: activity", "no significant increase" -- where the paper's numbers show a change. Those records
#: are not fabrications; they are rows whose direction had nowhere honest to go.
OBSERVED_DIRECTIONS = ('increase', 'decrease', 'unchanged', 'not_determined')

#: What the recorded sign rests on. Required whenever `observed_direction` names a sign.
#: `author_qualitative` preserves the 129 explicitly-supported qualitative rows the lead's brief
#: requires be kept; it demands a comparative quote, and it is refused when numbers are available.
OBSERVED_DIRECTION_BASIS = ('measured_values', 'author_qualitative')

DESIRED_DIRECTIONS = ('increase', 'decrease', 'unchanged')

#: Two values on a RATIO scale count as `unchanged` when the larger is at most this many times the
#: smaller. WHY A NUMBER AT ALL: doc_13344/e0/p4 calls 140.0 -> 125.2 "unchanged" (1.12x) and
#: 122.3 -> 99.4 "decrease" (1.23x) IN THE SAME RECORD, and a08 found the same instability at -15%
#: vs -19%. Any fixed cut is arbitrary; an UNSTATED one is arbitrary AND invisible. 1.2 sits above
#: the assay-noise band the corpus shows (the 90th percentile of `unchanged`-with-two-numbers is
#: 1.13x) and below every reversal the auditors called a fault (the smallest was 2.0x).
#: Overlapping stated error bars override the ratio (see `intervals_overlap`).
UNCHANGED_RATIO_TOLERANCE = 1.2

#: The same band on a LOG scale: 10**0.1 = 1.26, so a pIC50 and an IC50 are held to the same
#: physical tolerance. WHY THIS EXISTS AS A SEPARATE CONSTANT: a ratio tolerance on a p-metric is
#: not conservative, it is WRONG. AChE pKinc 5.39 -> 4.68 (doc_16110/e1/p0) is a 1.15x ratio and a
#: 5.1-FOLD loss of affinity; a ratio rule would license calling it unchanged. 162 corpus outcomes
#: sit on p-metrics or log-metrics inside a 1.2x ratio band, so this is not a hypothetical.
UNCHANGED_LOG_TOLERANCE = 0.1

#: Endpoints whose number is already a logarithm. Matched on the endpoint AND on `units`, because
#: several records name the scale only in the unit ("pKi (log units)", "pIC50 (log units)").
LOG_SCALE = re.compile(r'(?i)(?:\bp(?:IC|EC|GI|LC|CC)\s?\d{1,3}\b|\bpK\s?[idmabsBw]\w*\b|\bpA2\b'
                       r'|\bpD2\b|\bpKa\b|\blog\s?[PDSE]\b|\bclogP\b|\blogBB\b|\bLE\b'
                       r'|\bLLE\b|\blog\s*units?\b|\bpotency\s+ratio\s*\(log)')


def endpoint_scale(endpoint, units=None):
    """'log' when the recorded number is itself a logarithm, else 'ratio'.

    Default `ratio`: concentrations, times, rates, clearances, solubilities, percentages and
    dimensionless ratios all behave multiplicatively, and they are the overwhelming majority.
    """
    text = _unligature('%s %s' % (endpoint or '', units or ''))
    return 'log' if LOG_SCALE.search(text) else 'ratio'

# --------------------------------------------------------------------------------------------
# Value parsing
# --------------------------------------------------------------------------------------------

# Rule 9c-ter: `4.6e9.7` is the damaged RANGE 4.6-9.7, not a number, and `121e123` is 121-123.
# Scientific notation is therefore recognised ONLY when the exponent carries an explicit sign --
# `4.1e-4` is 4.1x10^-4 and `4.6e9.7` is not a number at all. doc_9720 stores six outcomes as
# `4.1e-4 -> 6.2e-6` with units M; dropping the exponent inverts every one of their directions.
_NUM = r'[-+]?\d*\.?\d+(?:[eE][-+]\d+)?(?:\s*[x×]\s*10\s*-?\^?\s*-?\d+)?'
_BARE_RANGE = re.compile(r'^\s*(?P<lo>\d*\.?\d+)\s*[-–—]\s*(?P<hi>\d*\.?\d+)\s*$')
#: A `units` field that names more than one unit is not a unit. doc_76255 stores "nM for an IC50,
#: % for a displacement" and doc_98458 "nM for Rac-2 and uM for 6, as printed": the two values are
#: on different scales and the bare numbers cannot be compared.
#: Counted, not pattern-matched: a word-boundary alternation cannot see '%', which is exactly the
#: unit doc_76255 pairs with nM. Two DISTINCT canonical units in one field is the test.
_UNIT_TOKEN = re.compile(r'(?i)(?<![A-Za-z])(nM|[uµμ]M|mM|pM|nmol/L|mol/L|µg/mL|ug/mL|mg/mL|'
                         r'mg/kg|ng/mL|mL/min|M)(?![A-Za-z])|%')


#: An assay CONDITION is not a second unit. '% scavenging at 100 uM' names one unit (%) and the
#: dose it was read at; 12 corpus rows were flagged before this was stripped.
_AT_A_DOSE = re.compile(r'(?i)\bat\s+\d+\.?\d*\s*(?:nM|[uµμ]M|mM|pM|mg/kg|µg/mL|ug/mL|M)\b')


def units_field_names_two_units(units):
    """True when one `units` field names two different units, so the two values are on different
    scales and their bare numbers cannot be compared."""
    text = _AT_A_DOSE.sub(' ', _unligature(str(units or '')))
    toks = {_canonical_unit(m.group(0)) for m in _UNIT_TOKEN.finditer(text)}
    return len(toks) > 1


_CENSOR = re.compile(r'^\s*(>=|<=|≥|≤|>|<|~|ca\.?)\s*')
#: A bound written in words. doc_124288/e1/p6-p9 store '6 or above' against a pEC50 of 6.2: read as
#: a point value that is a 0.2-log DECREASE, read as the bound it is it decides nothing at all.
_PROSE_CENSOR = [
    (re.compile(r'(?i)\b(?:or\s+(?:above|greater|higher|more)|and\s+above|at\s+least)\b'), '>='),
    (re.compile(r'(?i)\b(?:or\s+(?:below|less|lower|fewer)|and\s+below|at\s+most|up\s+to)\b'), '<='),
]
_PLAIN = re.compile(r'^[-+]?\d*\.?\d+$')
_PM = re.compile(r'(?P<v>[-+]?\d*\.?\d+)\s*(?:±|\+/-|\+-)\s*(?P<e>\d*\.?\d+)')
_PAREN_RANGE = re.compile(r'\(\s*(?P<lo>\d*\.?\d+)\s*[-–—]\s*(?P<hi>\d*\.?\d+)\s*\)')
_INLINE_UNIT = re.compile(
    r'(?<=[\d\s])(nM|[uµμ]M|mM|pM|nmol/L|mol/L|µg/mL|ug/mL|mg/mL|mg/kg|mL/min|min|hours?|%|kcal)'
    r'(?![A-Za-z])')
#: A string that reports a DIFFERENT quantity from the endpoint it sits under -- "5% inhibition at
#: 10 uM" under an IC50 endpoint. Comparing its leading number with an IC50 is a category error, and
#: a naive ratio check would invent faults out of it (3 of the 50 corpus rows where an `unchanged`
#: row's two numbers differ are exactly this shape).
_ACTIVITY_AT_DOSE = re.compile(r'(?i)\d\s*%?\s*(?:inhibition|activity|effect|reduction|displacement)'
                               r'\b.*\bat\b')
_NOT_A_NUMBER = ('na', 'n/a', 'nd', 'n.d.', 'none', '-', '--', 'ne', 'nt')
#: A cell that is ENTIRELY `n/m` -- a count out of a total, not a quotient. Long-term cures,
#: responders, tumour-free animals, crystallographic occupancy. Reading `5/5` as the scalar 5 is
#: wrong in every direction: it reads `4/4` as 4 and then calls 100% cures -> 100% cures a 1.25x
#: DECREASE. The trailing group allows a footnote marker; the anchors are what keep `260 (2/6)`
#: -- a real T/C percentage with a survivor count annotated beside it -- parsing as 260.
_COUNT_FRACTION = re.compile(r'^\s*\(?\s*(?P<n>\d{1,4})\s*/\s*(?P<m>\d{1,4})\s*\)?\s*[*\u2020\u2021a-d]?\s*$')
#: SECOND INSTANCE OF THE SAME CLASS, found by sweeping for it rather than for the one record.
#: A number with an ADJACENT parenthetical number -- `6(1)`, `4.9(4)`, `7.5(10)`, `3.5(2.7)`.
#:
#: WHAT IT IS: unresolved. All 123 corpus occurrences are in ONE paper (doc_17246), and that paper's
#: own note prints `3.5(2.7) (N=28)`, which rules out the standard-uncertainty convention (that puts
#: integer digits on the last decimal place and would never write `(2.7)`), and rules out a
#: replicate count (N is given separately). It is a dispersion statistic -- an SD, an SEM, a range
#: half-width or a second central tendency -- and which one cannot be settled without the PDF.
#:
#: WHAT WE DO: keep the point value, which is unambiguous (4.9, 6, 7.5), and suspend the TOLERANCE,
#: because we cannot know whether a difference falls inside the stated dispersion. The sign still
#: works. An earlier draft of this fix refused the whole cell as incommensurable; that cost 44 cells
#: their direction to avoid one uncertain hard error, which is the wrong trade in the other
#: direction, and because that draft required an INTEGER in the parentheses it matched only 44 of
#: the 123, reading `4.9(4)` and `3.5(2.7)` by two different rules inside a single table. This is the same treatment counts get, for the same reason:
#: a tolerance has no meaning on a quantity whose spread we cannot read.
_DISPERSION_IN_PARENS = re.compile(r'^\s*(?P<v>\d*\.?\d+)\((?P<d>\d*\.?\d+)\)\s*$')
_NOT_A_NUMBER = ('na', 'n/a', 'nd', 'n.d.', 'none', '-', '--', 'ne', 'nt')
#: A cell that is ENTIRELY `n/m` -- a count out of a total, not a quotient. Long-term cures,
#: responders, tumour-free animals, crystallographic occupancy. Reading `5/5` as the scalar 5 is
#: wrong in every direction: it reads `4/4` as 4 and then calls 100% cures -> 100% cures a 1.25x
#: DECREASE. The trailing group allows a footnote marker; the anchors are what keep `260 (2/6)`
#: -- a real T/C percentage with a survivor count annotated beside it -- parsing as 260.
_COUNT_FRACTION = re.compile(r'^\s*\(?\s*(?P<n>\d{1,4})\s*/\s*(?P<m>\d{1,4})\s*\)?\s*[*\u2020\u2021a-d]?\s*$')
#: SECOND INSTANCE OF THE SAME CLASS, found by sweeping for it rather than for the one record.
#: `6(1)` (doc_17246/e2/p1/o3, ug/mL, note "n=10") is read as the bare scalar 6, and 4.9 -> 6 is
#: 1.22x -- just outside the tolerance, so it took a hard error. But `6(1)` is ambiguous between
#: the standard-uncertainty convention (6 +- 1, which would make `unchanged` correct), a footnote
#: marker, and a replicate count. We cannot tell which, so we refuse to pick: the cell becomes
#: undecidable instead of silently becoming 6. Note the digits must be adjacent to the bracket --
#: `140.0 (98.9-198)` and `260 (2/6)` both have a space and are handled elsewhere.
_CONCISE_UNCERTAINTY = re.compile(r'^\s*(?P<v>\d*\.?\d+)\((?P<u>\d+)\)\s*$')


class Measurement(object):
    """One parsed `value_before` / `value_after` cell."""

    __slots__ = ('raw', 'point', 'censor', 'interval', 'inline_unit', 'different_quantity',
                 'count', 'tolerance_na')

    def __init__(self, raw, point=None, censor=None, interval=None, inline_unit=None,
                 different_quantity=False, count=None, tolerance_na=False):
        self.raw = raw
        self.point = point
        self.censor = censor
        self.interval = interval
        self.inline_unit = inline_unit
        self.different_quantity = different_quantity
        #: (n, m) when the cell is a count out of a total; `point` is then the proportion n/m.
        self.count = count
        #: True when a ratio/log tolerance has no meaning on this cell -- a bounded count, or a
        #: value whose stated dispersion we cannot read. The SIGN is still comparable.
        self.tolerance_na = tolerance_na or bool(count)

    @property
    def present(self):
        return self.point is not None

    def __repr__(self):  # pragma: no cover - debugging aid
        return ('Measurement(%r, point=%r, censor=%r, interval=%r, unit=%r, diffq=%r)'
                % (self.raw, self.point, self.censor, self.interval, self.inline_unit,
                   self.different_quantity))


def _to_float(tok):
    tok = tok.replace(' ', '')
    m = re.match(r'^([-+]?\d*\.?\d+(?:[eE][-+]\d+)?)(?:[x×]10\^?(-?\d+))?$', tok)
    if not m:
        try:
            return float(tok)
        except ValueError:
            return None
    base = float(m.group(1))
    if m.group(2):
        base *= 10.0 ** int(m.group(2))
    return base


def parse_value(raw):
    """Parse one value cell. Never raises; an unparseable cell comes back with `point is None`."""
    if raw is None:
        return Measurement(raw)
    s = str(raw).strip()
    if not s or s.lower() in _NOT_A_NUMBER:
        return Measurement(raw)

    cu = _DISPERSION_IN_PARENS.match(s)
    if cu:
        return Measurement(raw, point=float(cu.group('v')), tolerance_na=True)

    cf = _COUNT_FRACTION.match(s)
    if cf:
        n, mm = int(cf.group('n')), int(cf.group('m'))
        if mm > 0 and n <= mm:
            # A proportion, so 5/5 and 4/4 are the same result and 1/5 -> 3/5 is a real rise.
            return Measurement(raw, point=float(n) / mm, count=(n, mm))
        # n > m is not a count. It is ambiguous between a ratio ('9/4'-fold) and two separate
        # measurements printed together ('9/4' under units 'nM, total/free'), and guessing either
        # way invents a number. Refuse it.
        # `count` is left unset on purpose: it means "this IS a count out of a total", and the
        # count-scale tolerance exemption keys on it. A refused cell must not claim to be one.
        return Measurement(raw, point=float(n), different_quantity=True)

    unit_hits = _INLINE_UNIT.findall(s)
    inline_unit = _canonical_unit(unit_hits[0]) if unit_hits else None
    different_quantity = bool(_ACTIVITY_AT_DOSE.search(s))

    censor = None
    for rx, c in _PROSE_CENSOR:
        if rx.search(s):
            censor = c
            break
    m = _CENSOR.match(s)
    if m:
        censor = {'≥': '>=', '≤': '<=', 'ca.': '~', 'ca': '~'}.get(m.group(1), m.group(1))
        s = s[m.end():]

    interval = None
    br = _BARE_RANGE.match(s)
    if br:
        lo, hi = float(br.group('lo')), float(br.group('hi'))
        if hi >= lo:
            return Measurement(raw, point=lo, censor=censor, interval=(lo, hi),
                               inline_unit=inline_unit, different_quantity=different_quantity)
    pm = _PM.search(s)
    if pm:
        v, e = float(pm.group('v')), float(pm.group('e'))
        interval = (v - e, v + e)
        point = v
    else:
        pr = _PAREN_RANGE.search(s)
        head = re.match(r'\s*(' + _NUM + r')', s)
        point = _to_float(head.group(1)) if head else None
        if pr:
            interval = (float(pr.group('lo')), float(pr.group('hi')))

    # More than one distinct unit inside one cell means the cell is not a single measurement.
    if len({_canonical_unit(u) for u in unit_hits}) > 1:
        different_quantity = True

    return Measurement(raw, point=point, censor=censor, interval=interval,
                       inline_unit=inline_unit, different_quantity=different_quantity)


_UNIT_CANON = {
    'um': 'uM', 'µm': 'uM', 'μm': 'uM', 'uM': 'uM', 'µM': 'uM', 'μM': 'uM',
    'nm': 'nM', 'nM': 'nM', 'mm': 'mM', 'mM': 'mM', 'pm': 'pM', 'pM': 'pM',
    'ug/ml': 'ug/mL', 'µg/ml': 'ug/mL', 'μg/ml': 'ug/mL',
}


def _canonical_unit(u):
    if u is None:
        return None
    u = str(u).strip()
    return _UNIT_CANON.get(u, _UNIT_CANON.get(u.lower(), u))


def intervals_overlap(a, b):
    """True when two stated uncertainty intervals overlap -- the one principled reason two
    different numbers may be called `unchanged`. doc_124288/e3/p1's INMAC row (6.6 -> 6.4, table
    footnote 'standard deviations are <= 0.4') is the corpus case the auditors called CORRECT, and
    it is the contrast that makes the two unchanged-should-be-increase faults faults."""
    if not a or not b:
        return False
    return max(a[0], b[0]) <= min(a[1], b[1])


#: What `numeric_direction` could not decide, and why. Returned so the caller can say which.
UNDECIDABLE = ('missing_value', 'incommensurable', 'unit_mismatch', 'censored_same_bound',
               'censored_indeterminate', 'units_field_names_two_units')


def numeric_direction(before, after, units=None, endpoint=None,
                      tolerance=None):
    """The direction OF THE NUMBER (rule 9c), or (None, why) when the numbers cannot decide it.

    Returns (direction, detail) where detail is a dict carrying `ratio` and `reason`.
    """
    b = before if isinstance(before, Measurement) else parse_value(before)
    a = after if isinstance(after, Measurement) else parse_value(after)

    if not b.present or not a.present:
        return None, {'reason': 'missing_value', 'ratio': None}
    if b.different_quantity or a.different_quantity:
        return None, {'reason': 'incommensurable', 'ratio': None}
    if b.inline_unit and a.inline_unit and b.inline_unit != a.inline_unit:
        return None, {'reason': 'unit_mismatch', 'ratio': None}
    if units_field_names_two_units(units):
        return None, {'reason': 'units_field_names_two_units', 'ratio': None}

    scale = endpoint_scale(endpoint, units)
    #: A COUNT OUT OF A TOTAL HAS NO TOLERANCE BAND. The sign is still worth checking -- cures
    #: falling 5/5 -> 1/5 recorded as an `increase` is a real fault -- but a handful of animals
    #: carries uncertainty no ratio expresses and these cells never carry error bars, so
    #: `unchanged` on a count is never an error. Without this, doc_14594/e1/p6/o2 (5/5 -> 4/4
    #: long-term cures, both 100%) takes a HARD ERROR on a record the extractor got right, which
    #: is the one thing a severity rule must never do: it teaches an extractor that a correct
    #: record is rejected, and the available workaround is to misreport the value.
    if b.tolerance_na or a.tolerance_na:
        scale = 'count' if (b.count or a.count) else 'no_tolerance'
    if tolerance is None:
        tolerance = UNCHANGED_LOG_TOLERANCE if scale == 'log' else UNCHANGED_RATIO_TOLERANCE

    bc, ac = b.censor, a.censor
    # Both censored at the same bound: increase, decrease and unchanged are ALL false.
    # doc_76467/e1/p32 records ">20 -> >20 uM" as `unchanged`; the true reading is that neither
    # compound reached the assay's range, so nothing about the change was measured.
    if bc and ac and bc == ac and b.point == a.point:
        return None, {'reason': 'censored_same_bound', 'ratio': None}

    # One-sided bounds are decidable only when the bound points AWAY from the other value and
    # the two numbers are not equal. '1 -> <1' (doc_15286/e3/p6) and '100 -> >100'
    # (doc_48493/e1/p14) are the same measurement re-reported at the assay's limit, not a change,
    # and treating them as decidable manufactures two faults out of nothing.
    if a.point != b.point:
        if ac in ('>', '>=') and a.point > b.point and not bc:
            return 'increase', {'reason': 'bounded', 'ratio': _ratio(b.point, a.point)}
        if ac in ('<', '<=') and a.point < b.point and not bc:
            return 'decrease', {'reason': 'bounded', 'ratio': _ratio(b.point, a.point)}
        if bc in ('>', '>=') and b.point > a.point and not ac:
            return 'decrease', {'reason': 'bounded', 'ratio': _ratio(b.point, a.point)}
        if bc in ('<', '<=') and b.point < a.point and not ac:
            return 'increase', {'reason': 'bounded', 'ratio': _ratio(b.point, a.point)}
    if bc in ('>', '>=', '<', '<=') or ac in ('>', '>=', '<', '<='):
        return None, {'reason': 'censored_indeterminate', 'ratio': None}

    ratio = _ratio(b.point, a.point)
    if b.point == a.point:
        return 'unchanged', {'reason': 'identical', 'ratio': 1.0, 'scale': scale}
    if intervals_overlap(b.interval, a.interval):
        return 'unchanged', {'reason': 'intervals_overlap', 'ratio': ratio, 'scale': scale}
    if scale in ('count', 'no_tolerance'):
        # The sign, but never `outside_tolerance`: `unchanged_outside_tolerance` keys on that
        # reason, so these can contradict a recorded sign and can never fail the tolerance.
        return ('increase' if a.point > b.point else 'decrease',
                {'reason': 'sign_only', 'ratio': ratio, 'scale': scale,
                 'counts': (b.count, a.count)})
    if scale == 'log':
        if abs(a.point - b.point) <= tolerance:
            return 'unchanged', {'reason': 'within_tolerance', 'ratio': ratio,
                                 'delta': abs(a.point - b.point), 'scale': 'log'}
        return ('increase' if a.point > b.point else 'decrease',
                {'reason': 'outside_tolerance', 'ratio': ratio,
                 'delta': abs(a.point - b.point), 'scale': 'log'})
    if ratio is not None and ratio <= tolerance:
        return 'unchanged', {'reason': 'within_tolerance', 'ratio': ratio, 'scale': 'ratio'}
    return ('increase' if a.point > b.point else 'decrease',
            {'reason': 'outside_tolerance', 'ratio': ratio, 'scale': 'ratio'})


def _ratio(b, a):
    if b is None or a is None or b == 0 or a == 0:
        return None
    if (b > 0) != (a > 0):
        return None
    b, a = abs(b), abs(a)
    return max(b, a) / min(b, a)


# --------------------------------------------------------------------------------------------
# Endpoint naming
# --------------------------------------------------------------------------------------------

#: Rule 9c says the direction is "the direction of the NUMBER", but extractors keep recording the
#: direction of the POTENCY. The substitution is invisible in the stored row and it caused several
#: faults: doc_57816/e15/p0 stores (endpoint='hERG channel inhibition', value_after=63 uM,
#: direction=decrease) -- an IC50 of ~2 uM rising to 63 uM is an INCREASE, and the record is
#: internally contradictory as stored. doc_122084/e3/p3 does the same with 'Colo205 cellular
#: activity', and doc_45103/e1/p0's own note says "Direction is the direction of POTENCY".
#: An endpoint that names a measured QUANTITY ('hERG IC50') cannot carry this fault at all.
QUALITY_WORD = re.compile(
    r'(?i)\b(potenc(?:y|ies)|activit(?:y|ies)|efficac(?:y|ies)|affinit(?:y|ies)|'
    r'selectivit(?:y|ies)|inhibition|binding|stability|toxicity|cytotoxicity|tolerability|'
    r'exposure|bioavailability|performance|profile)\b')

MEASURED_QUANTITY = re.compile(r"""(?xi)
  (?: p?(?:IC|EC|GI|LC|LD|TD|ED|CC)\s?\d{1,3}
    | \bp?K[idmBas]\b | \bpA2\b | \bpD2\b | \bK\s?i\b | \bK\s?d\b | \bK\s?m\b
    | \bk\s?cat\b | \bk\s?inact\b | \bk\s?obs\b | \bKI\b | kinact/K
    | \bMIC\b | \bMBC\b | \bMFC\b | \bEmax\b
    | \bt\s?1/2\b | half[- ]?life | \bAUC\b | \bC\s?max\b | \bT\s?max\b | \bCL\b | \bCL\s?int\b
    | \bCl\s?int\b | \bCli\b | \bVd\b | \bF\s?%|\%\s?F\b
    | \bPapp\b | \bP\s?app\b | logP | logD | clogP | logS | logBB | \bLE\b | \bLLE\b | \bTPSA\b
    | \bTm\b | \bdTm\b | ΔTm
    | \bratio\b | \bfold\b | \bshift\b | \bscore\b | \brating\b | semi[- ]?quantitative
    | \bqualitative\b | \bcategorical\b
    | % | percent
    | \bn[Mm]\b | \b[uµμ]M\b | \bmM\b | \bpM\b | \bnmol\b | µg/mL | ug/mL | mg/kg | mL/min
    | \bmin\b | \bhours?\b | \bsolubility\b | \bclearance\b | \bpermeability\b | \bconcentration\b
  )""")

#: One row standing for two endpoints. doc_45103/e1/p0 records `decrease` for a pair whose enzyme
#: Ki ROSE (0.013 -> 0.042 uM) while the cellular column FELL (0.12 -> 0.018): two real,
#: opposite-signed observations collapsed into one sign. The schema already supports the honest
#: shape -- 353 of 3,021 corpus pairs (11.7%) carry outcomes that disagree in sign -- so this is a
#: warning about collapsing, not a missing feature. Ratios and tool lists are exempted.
_MULTI_ENDPOINT = re.compile(
    r'(?i)\b(\w[\w\-]*)\s+and\s+(\w[\w\-]*)\s+'
    r'(?:activity|potency|affinity|binding|bioavailability|selectivity|inhibition|solubility|'
    r'permeability|clearance|half-life)\b')
_MULTI_SLASH = re.compile(r'(?i)[A-Za-z]{3,}\s+/\s+[A-Za-z]{3,}')
_MULTI_EXEMPT = re.compile(r'(?i)\bratio\b|\bselectivity\s+(?:ratio|index)\b|\(.*/.*\)')


def endpoint_names_measured_quantity(endpoint):
    """True when the endpoint names something that HAS a number, so a sign is unambiguous."""
    return bool(MEASURED_QUANTITY.search(_fold(endpoint or '')))


def endpoint_is_quality_word_only(endpoint):
    """True when the endpoint names a quality (potency, activity, ...) and no measured quantity."""
    e = _fold(endpoint or '')
    return bool(QUALITY_WORD.search(e)) and not endpoint_names_measured_quantity(e)


def endpoint_collapses_endpoints(endpoint):
    """True when one endpoint string names two assays whose numbers may move opposite ways."""
    e = _fold(endpoint or '')
    if _MULTI_EXEMPT.search(e):
        return False
    return bool(_MULTI_ENDPOINT.search(e) or _MULTI_SLASH.search(e))


# --------------------------------------------------------------------------------------------
# Hedges
# --------------------------------------------------------------------------------------------

#: A statement about whether the GOAL was met. It is an interpretation of an outcome, not a reading
#: of the endpoint, and it is the audit's largest single direction-fault group. "no further benefit
#: in p-ERK inhibition" (doc_129493/e3/p4, p5) sits on numbers that went 45 -> 92 nM; "no
#: significant increase in binding" (doc_97455/e3/p0) sits on 6.1 -> 8.6 uM; "while retaining good
#: or moderate inhibition" (doc_72701/e2/p9) sits on 38.90 -> 16.64 nM. All three were recorded
#: `unchanged`. Their home is `objective_met` (+ `objective_met_basis: author_stated`) and the note.
GOAL_INTERPRETATION = re.compile(
    r'(?i)\b(?:no\s+(?:further\s+)?(?:significant\s+|marked\s+|appreciable\s+|substantial\s+|'
    r'additional\s+)?(?:benefit|improvement|increase|gain|advantage)'
    r'|(?:while\s+)?(?:retain|maintain|preserv)(?:ing|ed|es|s)?\s+(?:good|moderate|reasonable|'
    r'acceptable|useful|significant|potent|adequate)'
    r'|without\s+(?:a\s+)?loss\s+of'
    r'|(?:did|does)\s+not\s+(?:improve|further\s+improve|translate)'
    r'|failed\s+to\s+(?:improve|increase|enhance)'
    r'|(?:was|were)\s+detrimental\s+to'
    r'|above\s+(?:our|the)\s+target(?:ed)?\s+(?:level|value)'
    r'|below\s+(?:our|the)\s+target(?:ed)?\s+(?:level|value)'
    r'|not\s+tolerated'
    r')\b')

#: A statement about the ENDPOINT's value relative to the comparator. This is admissible evidence
#: for `author_qualitative` when no numbers survived the packet -- doc_16342/e3/p15's "possessed
#: potency in the same range as amide 7" is the shape the lead's brief requires be PRESERVED.
#: A measured property, named. Used by the comparative patterns below so that "less potent" counts
#: and "less soluble in the mother liquor" does not.
_ENDPOINT_WORD = (r'(?:potenc(?:y|ies)|potent|activit(?:y|ies)|active|affinit(?:y|ies)|'
                  r'inhibition|inhibitory|selectivit(?:y|ies)|solubilit(?:y|ies)|soluble|'
                  r'permeabilit(?:y|ies)|stabilit(?:y|ies)|stable|clearance|half[- ]?life|'
                  r'exposure|bioavailab\w*|efficac(?:y|ies)|efficacious|effective(?:ness)?|'
                  r'fluorescence|binding|inhibitor\w*|antagonis\w*|agonis\w*|cytotoxic\w*|'
                  r'IC\s?50|EC\s?50|GI\s?50|CC\s?50|LD\s?50|DC\s?50|K\s?[id]\b|Ki\b|MIC|'
                  r't\s?1/2|AUC|CL\b)')

#: A statement about the ENDPOINT's value relative to the comparator. This is admissible evidence
#: for `author_qualitative` when no numbers survived the packet -- doc_16342/e3/p15's "possessed
#: potency in the same range as amide 7" is the shape the lead's brief requires be PRESERVED.
#:
#: WIDENED after workstream D measured the first draft against every outcome-level quote in the
#: 120-submission run: of the 27 quotes sitting on rows where the numbers do not decide the sign,
#: **21 (78%) classified as None**, and 12 of the 21 state a comparison in plain words. Each of
#: those raised `direction_without_evidence` -- a hard ERROR -- on an honest record, and they are
#: precisely the rows the narrowed `observed_direction_basis` predicate routes to
#: `author_qualitative`. The first draft recognised only fold-changes and equivalence phrasings
#: ("10-fold more active", "in the same range as"), which is not how the literature writes. Real
#: examples it rejected: "Compound 3 is slightly more potent than 2", "H1k showed much stronger
#: fluorescence than H1l", "led to a reduction in cardioprotective potency", "is devoid of
#: antiischemic activity", "shows diminished potency relative to the parent ester 6".
#:
#: This is the same defect class as the `5/5` parse and the 8c corroboration predicate: a check
#: that fires on correct records teaches the extractor that candour is punished. The class is
#: widened rather than the code downgraded, because `direction_without_evidence` is a genuine
#: content check when it fires correctly -- a quote that names a table, repeats a synthesis step or
#: cross-references another pair really is not evidence of a direction.
#:
#: GOAL_INTERPRETATION is still tested FIRST and still wins, so "no further improvement in the
#: antiischemic potency of 6" stays a goal claim. The two are separated by the comparator, not by
#: the verb: "retains the potency of 6" compares an endpoint, "retaining good activity" judges a
#: quality -- which is why the quality adjectives live in GOAL and the endpoint words live here.
COMPARATIVE_STATEMENT = re.compile(
    r'(?i)(?:'
    # equivalence, the original class
    r'\bin\s+the\s+same\s+range\s+as\b'
    r'|\bequipotent\b|\bequally\s+potent\b|\bas\s+potent\s+as\b'
    # "comparable inhibitory effects to 13a-h" and "similar potencies to 14": the comparator can
    # sit several words after the adjective, and the property word can be plural. The first draft
    # required them adjacent and singular.
    r'|\b(?:comparable|similar|equivalent|equipotent)\b(?:\s+\w+){0,4}?\s+(?:to|with|as)\b'
    r'|\b(?:comparable|similar|equivalent)\s+(?:\w+\s+){0,2}?' + _ENDPOINT_WORD +
    r'|\bessentially\s+(?:the\s+same|identical|unchanged)\b'
    # a fold-change
    r'|(?:\d+|\w+)[- ]fold\s+(?:more|less|higher|lower|greater|weaker|stronger|better|worse|'
    r'improv\w*|reduc\w*|increas\w*|decreas\w*)'
    # an explicit comparison to a comparator
    r'|\b(?:more|less|higher|lower|greater|weaker|stronger|better|poorer|improved|increased|'
    r'decreased|reduced|diminished|enhanced)\s+(?:\w+\s+){0,3}?'
    r'(?:than|compared\s+(?:to|with)|relative\s+to|versus|vs\.?)\b'
    # a comparative adjective ON a named endpoint, comparator implied by the pair
    r'|\b(?:more|less|higher|lower|greater|weaker|stronger|better|poorer|slightly|much|'
    r'substantially|markedly|modestly|significantly)\s+(?:\w+\s+){0,2}?' + _ENDPOINT_WORD +
    r'|\b(?:improved|increased|decreased|reduced|diminished|enhanced|attenuated|lower|higher)\s+'
    r'(?:\w+\s+){0,3}?' + _ENDPOINT_WORD + r'' +
    # a stated change IN a named endpoint
    # STEMS, not whole verbs: "reduce" + "tion" is not "reduction", and that suffix bug left four
    # real corpus quotes unclassified -- "led to a reduction in cardioprotective potency" (x3) and
    # "causes attenuation of antiischemic potency".
    r'|\b(?:improv|increas|decreas|reduc|diminish|enhanc|attenuat|abolish|lowering|loss|lose|'
    r'drop|weaken|strengthen)\w*\s*(?:\w+\s+){0,4}?' + _ENDPOINT_WORD +
    r'|' + _ENDPOINT_WORD + r'\s+(?:\w+\s+){0,6}?'
    r'(?:improv|increas|decreas|reduc|diminish|enhanc|attenuat|abolish|fell|fall|rose|rise|'
    r'drop|dropped|climb\w*|worsen\w*|suffer\w*)\w*\b'
    # "Affinity fell slightly" is caught by the clause above, which ANCHORS the motion verb to an
    # endpoint word. An unanchored `fell|rose|dropped` was tried and removed: it matched "the
    # repair detected and dropped the stray ') '", a note about character damage with no claim
    # about any endpoint in it. Anchoring is what separates a result from a remark.
    # the endpoint went to zero
    r'|\bdevoid\s+of\b|\binactive\b|\bloss\s+of\s+(?:\w+\s+){0,2}?' + _ENDPOINT_WORD +
    # retention stated against the endpoint itself (quality adjectives are GOAL's, tested first)
    r'|\b(?:retain|maintain|preserv)(?:s|ed|es|ing)?\s+(?:\w+\s+){0,3}?' + _ENDPOINT_WORD +
    r')')


#: PDF extraction leaves typographic ligatures in the prose: `aﬃnity` (U+FB03), `signiﬁcant`
#: (U+FB01), `ﬂuorescence` (U+FB02). Every pattern in this module is written in ASCII, so an
#: unfolded ligature makes a sentence invisible to it. Measured on the 120-submission run: **52
#: notes carry a real ligature**, and folding changes `classify_hedge`'s verdict on **6 outcomes**
#: -- in BOTH directions, which is why this matters more than it looks:
#:
#:   doc_97455/e3/p2/o0  None -> comparative         "led to a substantial decrease in aﬃnity"
#:   doc_97455/e8/p2/o0  None -> comparative         "a slight decrease in aﬃnity"
#:   doc_97455/e3/p0/o0  None -> goal_interpretation "provided no signiﬁcant increase in binding"
#:
#: The first kind was a hard error on an honest record. The second kind is worse: a goal hedge
#: recorded as a direction was PASSING, because the ligature hid it from the check built to catch
#: it -- and "no significant increase in binding to STAT6" is one of the brief's own examples of
#: the fault. A spelling accident was silently disabling the rule.
_LIGATURES = {'\ufb00': 'ff', '\ufb01': 'fi', '\ufb02': 'fl', '\ufb03': 'ffi',
              '\ufb04': 'ffl', '\ufb05': 'st', '\ufb06': 'st'}


def _unligature(text):
    """Expand typographic ligatures ONLY. Safe for structured fields: it cannot touch digits,
    superscripts, dashes or the micro sign, so it cannot change how a value or a unit parses."""
    if not isinstance(text, str):
        return text
    for lig, plain in _LIGATURES.items():
        if lig in text:
            text = text.replace(lig, plain)
    return text


def _fold(text):
    """Full compatibility fold, for PROSE and for ENDPOINT NAMES -- text that is read for the words
    in it and never parsed as a number. It also repairs subscripts, so `IC\u2085\u2080` and `K\u1d62` read as
    `IC50` and `Ki`; 0 of the 5,822 corpus endpoints use those forms today, so that half is
    prophylactic and is NOT claimed as a measured gain.

    NOT for `units` or `value_*`: NFKC rewrites superscript digits, so `\u00d7 10\u207b\u2076 cm s\u207b\u00b9` would turn
    into something a unit matcher reads differently. Those get `_unligature`, which touches
    nothing but the ligature block."""
    if not isinstance(text, str):
        return text
    return unicodedata.normalize('NFKC', text)


def classify_hedge(text):
    """'goal_interpretation' | 'comparative' | None. Goal interpretation wins: a sentence that
    says both ("retaining good activity, comparable to 7") is still a goal claim first."""
    t = _fold(text or '')
    if GOAL_INTERPRETATION.search(t):
        return 'goal_interpretation'
    if COMPARATIVE_STATEMENT.search(t):
        return 'comparative'
    return None


# --------------------------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------------------------

#: `units` is a MACHINE-READABLE field. 387 of the corpus's 556 `unit_suspect` rows put a sentence
#: in it ("10-8 mol as printed; see the note"), and a consumer parsing those gets nothing.
_UNITS_PROSE = re.compile(r'(?i)as\s+printed|see\s+the\s+note|see\s+note|suspect|damaged|'
                          r'\bnote\b|;|probably|likely|true\s+reading|\bfor\s+an?\b|'
                          r'\bfor\s+the\b|\bno\s+effect\b|\bfor\s+[A-Z0-9]')
#: Real compound units carry middots, multiplication signs, superscripts and typographic minus
#: signs ('h·ng/mL', '× 10−6 cm s−1', 'µM·h'). An earlier draft of this rule rejected all
#: three as prose, which would have bounced 12 correctly recorded corpus rows.
_UNIT_SHAPED = re.compile('^[\\s\\w%/µμ°\\^\\-\\+\\.\\(\\),'
                          '·×−¹²³⁰⁴⁵⁶⁷⁸⁹⁻]{1,60}$')
#: A unit that is itself damaged -- what the audit's confirmed 1000x cases stored. A bare prefix
#: with no quantity ('u', 'µ'), or a prefix-case error ('Mg/mL' for 'µg/mL').
_DAMAGED_UNIT = re.compile(r'^(?:[uµμ]|[nmp])$|^Mg/m[lL]$|^MM$|^NM$')


def units_field_is_prose(units):
    u = _unligature((units or '').strip())
    return bool(u) and bool(_UNITS_PROSE.search(u))


def unit_is_damaged(units):
    return bool(_DAMAGED_UNIT.match(_unligature((units or '').strip())))


# --------------------------------------------------------------------------------------------
# Findings
# --------------------------------------------------------------------------------------------

class Finding(object):
    """One defect. `severity` is 'error' (the submission bounces) or 'warning' (it is owed)."""

    __slots__ = ('code', 'severity', 'message')

    def __init__(self, code, severity, message):
        self.code = code
        self.severity = severity
        self.message = message

    def __repr__(self):  # pragma: no cover
        return 'Finding(%s, %s, %r)' % (self.code, self.severity, self.message)

    def __eq__(self, other):
        return (isinstance(other, Finding) and self.code == other.code
                and self.severity == other.severity and self.message == other.message)

    def __hash__(self):
        return hash((self.code, self.severity, self.message))


#: Every code this module can raise, with the rule it enforces. The test suite asserts this is
#: exactly the set `check_outcome`/`check_pair` can produce, so a new code cannot slip in silently.
CODES = {
    # direction
    'direction_not_in_vocabulary': 'rule 9',
    'direction_contradicts_values': 'rule 9c',
    'unchanged_outside_tolerance': 'rule 9c-quater',
    'direction_within_tolerance': 'rule 9c-quater',
    'both_values_censored_same_bound': 'rule 9c-quinquies',
    'direction_basis_missing': 'rule 9c',
    'direction_basis_not_in_vocabulary': 'rule 9c',
    'measured_basis_without_numbers': 'rule 9c',
    'qualitative_basis_with_numbers': 'rule 9c',
    'direction_without_evidence': 'rule 9c-quater',
    'goal_interpretation_as_direction': 'rule 9c-quater',
    'qualitative_direction_without_quote': 'rule 9c-quater',
    'not_determined_with_decidable_numbers': 'rule 9c',
    # endpoint
    'endpoint_names_no_measured_quantity': 'rule 9c',
    'endpoint_collapses_endpoints': 'rule 9c-sexies',
    # units
    'units_field_carries_prose': 'rule 9c-bis',
    'units_field_is_damaged': 'rule 9c-bis',
    'unit_suspect_without_correction': 'rule 9c-bis',
    'corrected_unit_without_flag': 'rule 9c-bis',
    'units_missing_with_values': 'rule 9c-bis',
    'mixed_units_not_normalised': 'rule 9c-bis',
    'normalised_value_not_numeric': 'rule 9c-bis',
    'normalised_values_contradict_direction': 'rule 9c-bis',
}


#: SEVERITY. Everything not listed is an error. THE LEAD'S RULING on `direction_basis_missing` is
#: recorded here with its reasoning, so that nobody "tightens" it back later. It fires on 918
#: outcomes / 745 pairs -- 24.7% of every pair in the corpus -- and it WARNS:
#:   * every one of those 918 rows fails ONLY because the field is new. Not one is a defect in the
#:     record; it is a migration artifact, and an error would retroactively invalidate a corpus we
#:     have just spent a validation campaign measuring;
#:   * 849 of the 918 carry no comparative statement and no outcome-level quote, so "just add a
#:     quote" is not cheap -- on most of them there is nothing to quote. The realistic responses
#:     are to invent a quote or to downgrade en masse to `not_determined`, and both destroy
#:     information. A rule satisfied by DELETING content will be satisfied by deleting content,
#:     which is what the v7.2 hedge clause did: it passed its own overreach check (5.1% vs 5.3%)
#:     while usefulness collapsed 25 to 3, because it stripped half-lives, dihedral angles and SAR
#:     rankings;
#:   * the severity principle is that heuristics over natural language warn while structural
#:     violations error. This sits on the boundary -- the field's absence is structural, but what
#:     the rule asks for is a judgement about evidence -- so it warns.
#: The 3,000-paper severity is to be decided on the confirmation cohort's evidence, by measuring
#: whether the warning causes mass downgrade to `not_determined`, and not before.
#: This table moved here from `check_my_submission.py` at workstream D's request, so the checker
#: carries no override of its own and there is one severity per code in one place.
SEVERITY = {
    'direction_basis_missing': 'warning',
    'endpoint_collapses_endpoints': 'warning',
    'units_missing_with_values': 'warning',
}

#: THE THREE UNIT CODES ARE ERRORS BY RULING, NOT BY OVERSIGHT. They are absent from SEVERITY on
#: purpose, and this block exists so nobody reads their absence as a gap and "fixes" it.
#:
#: `unit_suspect_without_correction` (556 outcomes / 379 pairs), `units_field_carries_prose`
#: (398 / 266) and `units_field_is_damaged` (94 / 52) were downgraded to warnings in an earlier
#: draft of the checker on the ground that they are migration artifacts, like
#: `direction_basis_missing`. The lead reversed that. The ruling and its reasoning:
#:
#:   The severity principle is that a rule whose only available responses are INVENTING content or
#:   DELETING content will be satisfied by deleting content. That premise holds for
#:   `direction_basis_missing` -- 849 of its 918 rows have nothing to quote and the fix needs the
#:   PDF -- and FAILS for these three: the information is already in the record. In both confirmed
#:   1,000x cases the extractor diagnosed the defect correctly in the note and only the
#:   machine-readable field was wrong. Moving a unit from prose into `units_verbatim` invents
#:   nothing and deletes nothing. The earlier downgrade was coherent under the same DESCRIPTION
#:   (migration artifact) but not under the same ARGUMENT, and the argument is what the ruling
#:   rests on.
#:
#:   Two further reasons, each decisive alone. (1) This is the most dangerous defect class in the
#:   dataset: a 1,000x unit error reaches the consumer silently, with the correction sitting in
#:   free text no consumer reads -- and weakening it for the 3,000-paper external run, where there
#:   is no prose note anyone will read and no extractor we can ask, is exactly backwards.
#:   (2) Whether v9.3's existing rows can be repaired retroactively is a COHORT question, and
#:   answering a cohort question by weakening a rule for all future submissions is the wrong
#:   instrument. See V93_COHORT_EXEMPTION below.
#:
#: `endpoint_names_no_measured_quantity` (217 / 194) is likewise a hard error and is likewise not a
#: migration artifact: `endpoint` has always existed, and those records genuinely name a quality
#: word where a metric belongs. `mixed_units_not_normalised` (8 / 8) is the latent 1000x class --
#: small, specific and dangerous. The discriminator is "does this fail ONLY because the field is
#: new", never the share alone.
ERRORS_BY_RULING = ('unit_suspect_without_correction', 'units_field_carries_prose',
                    'units_field_is_damaged', 'endpoint_names_no_measured_quantity',
                    'mixed_units_not_normalised')

#: THE DECLARED COHORT EXEMPTION, so the v9.3 backlog reads as a scope decision and not a quiet
#: pass. The three unit rules above are errors for every submission from v9.3.1 onward. They are
#: NOT applied retroactively to the 120-submission v9.3 validation run, where **556 outcomes across
#: 379 pairs and 10 papers** carry `unit_suspect: true` and **none** can satisfy them, because
#: `units_verbatim` did not exist when those records were written. Those 556 rows are exempt by
#: declaration, not by passing: the defect is real, it is recorded, and the per-outcome
#: `unit_suspect` flag already propagates through the export and the scorer so no consumer reads
#: them as clean. Re-running the cohort against the new rule is a separate, costed decision; this
#: exemption does not prejudge it, and it expires with the v9.3 cohort.
V93_COHORT_EXEMPTION = {
    'applies_to': 'the 120-submission v9.3 validation run only',
    'codes': ('unit_suspect_without_correction', 'units_field_carries_prose',
              'units_field_is_damaged'),
    'outcomes': 556, 'pairs': 379, 'papers': 10,
    'reason': 'units_verbatim did not exist when those records were written, so no v9.3 record '
              'can satisfy the rule; the defect is recorded and unit_suspect already propagates.',
}


def _evidence_text(outcome):
    return ' '.join(str(outcome.get(k) or '') for k in
                    ('direction_quote', 'quote', 'note'))


def check_outcome(outcome, where='outcome'):
    """Every numerical-axis finding for one outcome dict. Pure; the record is never modified."""
    F = []
    o = outcome
    d = o.get('observed_direction')
    basis = o.get('observed_direction_basis')
    endpoint = o.get('endpoint') or ''

    def add(code, msg):
        F.append(Finding(code, SEVERITY.get(code, 'error'), '%s: %s' % (where, msg)))

    if d not in OBSERVED_DIRECTIONS:
        add('direction_not_in_vocabulary',
            'observed_direction=%r is not one of %s (rule 9).' % (d, list(OBSERVED_DIRECTIONS)))
        return F

    b = parse_value(o.get('value_before'))
    a = parse_value(o.get('value_after'))
    nd, detail = numeric_direction(b, a, units=o.get('units'), endpoint=endpoint)
    reason = detail['reason']

    # ---- 1. the numbers, where there are numbers ---------------------------------------------
    if nd is not None:
        if d == 'not_determined':
            add('not_determined_with_decidable_numbers',
                'the two values decide the direction (%s, ratio %s), so not_determined hides a '
                'measurement that is present (rule 9c).'
                % (nd, 'n/a' if detail['ratio'] is None else '%.2fx' % detail['ratio']))
        elif d != nd:
            if d == 'unchanged' and reason == 'outside_tolerance':
                if detail.get('scale') == 'log':
                    add('unchanged_outside_tolerance',
                        'unchanged, but %r -> %r is %.2f log units with no overlapping error bars; '
                        'the tolerance is %.2f log units (= 1.26x). Either the numbers decide it '
                        '(%s) or the error bars do, and then they belong in the note '
                        '(rule 9c-quater).'
                        % (o.get('value_before'), o.get('value_after'), detail['delta'],
                           UNCHANGED_LOG_TOLERANCE, nd))
                else:
                    add('unchanged_outside_tolerance',
                        'unchanged, but %r -> %r is a %.2fx change with no overlapping error bars; '
                        'the tolerance is %.2fx. Either the numbers decide it (%s) or the error '
                        'bars do, and then they belong in the note (rule 9c-quater).'
                        % (o.get('value_before'), o.get('value_after'), detail['ratio'],
                           UNCHANGED_RATIO_TOLERANCE, nd))
            elif nd == 'unchanged' and reason in ('within_tolerance', 'intervals_overlap',
                                                  'identical'):
                # NOT a finding. Rule 9c makes the sign of a small-but-real move defensible, so an
                # `increase` on a 1.05x change is as legal as `unchanged`; the tolerance bounds
                # only the OPPOSITE claim. An earlier draft raised a warning here, it fired on 607
                # corpus outcomes and it contradicted 9c -- it is deliberately gone.
                pass
            else:
                add('direction_contradicts_values',
                    'observed_direction=%s but %r -> %r is a %s. observed_direction is the '
                    'direction of the NUMBER (rule 9c).'
                    % (d, o.get('value_before'), o.get('value_after'), nd))
        if basis is not None and basis != 'measured_values' and d != 'not_determined':
            add('qualitative_basis_with_numbers',
                'observed_direction_basis=%r, but both values are present and decide the '
                'direction. An author\'s wording cannot override a measurement (rule 9c).' % basis)
    else:
        # ---- 2. no usable numeric comparison --------------------------------------------------
        if reason == 'units_field_names_two_units':
            pass  # handled by _check_units: a direction here is a unit defect, not a sign defect
        elif reason == 'censored_same_bound' and d != 'not_determined':
            add('both_values_censored_same_bound',
                'both values are censored at the same bound (%r -> %r), so increase, decrease and '
                'unchanged are all false; record not_determined (rule 9c-quinquies).'
                % (o.get('value_before'), o.get('value_after')))
        elif d in ('increase', 'decrease', 'unchanged'):
            hedge = classify_hedge(_evidence_text(o))
            if hedge == 'goal_interpretation':
                add('goal_interpretation_as_direction',
                    'the only evidence for %s is a statement about whether the GOAL was met, not '
                    'about the endpoint\'s value. Record it in objective_met with '
                    'objective_met_basis=author_stated and set observed_direction=not_determined '
                    '(rule 9c-quater).' % d)
            elif basis == 'author_qualitative':
                if not (o.get('direction_quote') or '').strip():
                    add('qualitative_direction_without_quote',
                        'observed_direction_basis=author_qualitative requires direction_quote: the '
                        'author\'s comparative sentence, verbatim (rule 9c-quater).')
                elif classify_hedge(o.get('direction_quote')) != 'comparative':
                    add('direction_without_evidence',
                        'direction_quote %r does not compare this endpoint with the comparator. A '
                        'direction may not rest on a hedge (rule 9c-quater).'
                        % (o.get('direction_quote') or '')[:80])
            elif basis == 'measured_values':
                add('measured_basis_without_numbers',
                    'observed_direction_basis=measured_values but the values do not decide a '
                    'direction (%s). Either record the values or change the basis (rule 9c).'
                    % reason)
            elif basis is None:
                add('direction_basis_missing',
                    'observed_direction=%s with no usable numeric comparison (%s) and no '
                    'observed_direction_basis. Set author_qualitative with direction_quote, or '
                    'record not_determined (rule 9c-quater).' % (d, reason))
            else:
                add('direction_basis_not_in_vocabulary',
                    'observed_direction_basis=%r is not one of %s (rule 9c).'
                    % (basis, list(OBSERVED_DIRECTION_BASIS)))

    if basis is not None and basis not in OBSERVED_DIRECTION_BASIS:
        if not any(f.code == 'direction_basis_not_in_vocabulary' for f in F):
            add('direction_basis_not_in_vocabulary',
                'observed_direction_basis=%r is not one of %s (rule 9c).'
                % (basis, list(OBSERVED_DIRECTION_BASIS)))

    # ---- 3. the endpoint must name something that has a number -------------------------------
    if endpoint_is_quality_word_only(endpoint):
        add('endpoint_names_no_measured_quantity',
            'endpoint %r names a quality, not a measured quantity, so a recorded direction is '
            'ambiguous between the number and the potency. Name the metric -- "hERG IC50", not '
            '"hERG channel inhibition" (rule 9c).' % endpoint[:70])
    if endpoint_collapses_endpoints(endpoint):
        add('endpoint_collapses_endpoints',
            'endpoint %r names more than one assay in one row; their numbers can move in opposite '
            'directions, and one sign cannot carry both. Split them (rule 9c-sexies).'
            % endpoint[:70])

    # ---- 4. units ----------------------------------------------------------------------------
    F.extend(_check_units(o, b, a, where))
    return F


def _check_units(o, b, a, where):
    F = []

    def add(code, msg):
        F.append(Finding(code, SEVERITY.get(code, 'error'), '%s: %s' % (where, msg)))

    units = (o.get('units') or '').strip()
    verbatim = (o.get('units_verbatim') or '').strip()
    suspect = o.get('unit_suspect') is True

    if units_field_names_two_units(units):
        nb, na = o.get('value_before_normalised'), o.get('value_after_normalised')
        if nb is None or na is None:
            add('mixed_units_not_normalised',
                'units=%r names two different units, so value_before and value_after are on '
                'different scales and the bare numbers cannot be compared. Keep both verbatim and '
                'add value_before_normalised / value_after_normalised in one unit (rule 9c-bis).'
                % units[:60])

    if units_field_is_prose(units):
        add('units_field_carries_prose',
            'units=%r is a sentence. `units` must hold the corrected, machine-readable unit; what '
            'the packet printed goes in units_verbatim and the explanation in the note '
            '(rule 9c-bis).' % units[:60])
    elif units and not _UNIT_SHAPED.match(units):
        add('units_field_carries_prose',
            'units=%r is not unit-shaped (rule 9c-bis).' % units[:60])
    elif unit_is_damaged(units):
        add('units_field_is_damaged',
            'units=%r is the damaged unit itself, not a unit. Record the corrected unit and put '
            'the printed form in units_verbatim with unit_suspect=true (rule 9c-bis).' % units)

    if suspect:
        if not verbatim:
            add('unit_suspect_without_correction',
                'unit_suspect=true without units_verbatim: the printed unit is lost, so nothing '
                'records WHAT was wrong (rule 9c-bis).')
        elif units and units == verbatim:
            add('unit_suspect_without_correction',
                'unit_suspect=true but units==units_verbatim==%r, so the machine-readable field '
                'still carries the damaged unit. Record the CORRECTED unit in `units` '
                '(rule 9c-bis).' % units)
        elif not units:
            add('unit_suspect_without_correction',
                'unit_suspect=true with an empty `units`: flagging the defect without recording '
                'the correction leaves the consumer nothing to use (rule 9c-bis).')
    elif verbatim and units and verbatim != units:
        # The check the lead asked for: a corrected unit must always carry its flag.
        add('corrected_unit_without_flag',
            'units=%r differs from units_verbatim=%r but unit_suspect is not true, so a silent '
            'correction reaches the consumer unmarked and the uncertainty does not propagate '
            '(rule 9c-bis).' % (units, verbatim))

    has_value = b.present or a.present
    if has_value and not units:
        add('units_missing_with_values',
            'a value is recorded with no `units`. A consumer reading value_before/value_after '
            'against an empty unit cannot know the scale (rule 9c-bis).')

    if b.inline_unit and a.inline_unit and b.inline_unit != a.inline_unit:
        nb, na = o.get('value_before_normalised'), o.get('value_after_normalised')
        if nb is None or na is None or not units:
            add('mixed_units_not_normalised',
                'value_before is in %s and value_after in %s. Keep both verbatim, and add '
                'value_before_normalised and value_after_normalised in a single `units`; a '
                'consumer reading the two values naively produces a 1000x error (rule 9c-bis).'
                % (b.inline_unit, a.inline_unit))

    for key in ('value_before_normalised', 'value_after_normalised'):
        v = o.get(key)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            try:
                float(v)
            except (TypeError, ValueError):
                add('normalised_value_not_numeric',
                    '%s=%r must be a number in `units`, not a string (rule 9c-bis).' % (key, v))

    nb, na = o.get('value_before_normalised'), o.get('value_after_normalised')
    try:
        nb, na = float(nb), float(na)
    except (TypeError, ValueError):
        nb = na = None
    if nb is not None and na is not None:
        d = o.get('observed_direction')
        ratio = _ratio(nb, na)
        if d == 'increase' and na < nb:
            bad = True
        elif d == 'decrease' and na > nb:
            bad = True
        elif d == 'unchanged' and ratio is not None and ratio > UNCHANGED_RATIO_TOLERANCE:
            bad = True
        else:
            bad = False
        if bad:
            add('normalised_values_contradict_direction',
                'observed_direction=%s but the normalised values are %s -> %s (rule 9c-bis).'
                % (d, nb, na))
    return F


def check_pair(pair, where='pair'):
    """Pair-level findings. Outcomes are checked individually; this adds only what needs the set."""
    F = []
    for i, o in enumerate(pair.get('outcomes') or []):
        F.extend(check_outcome(o, where='%s outcome %d' % (where, i)))
    return F


def summarise(records):
    """Count findings by code over an iterable of (uid, outcome) pairs. Used by the tests to
    report measured impact on the real corpus rather than asserting it."""
    import collections
    counts = collections.Counter()
    hits = collections.defaultdict(set)
    for uid, o in records:
        for f in check_outcome(o):
            counts[f.code] += 1
            hits[f.code].add(uid)
    return counts, hits
