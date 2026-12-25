#!/usr/bin/env python3
"""Does a record's own prose contradict its `units` field?

WHY
---
doc_117214 stores `units: mM || mM || mM` for three antiproliferative IC50s while Tables 1-3 all
print `IC50 (uM)` -- a 1000-fold error. What makes it the interesting failure rather than an
ordinary slip is that **the record's own `outcome_note` says the printed unit is uM**. The
extractor saw the discrepancy, wrote it down, and shipped the wrong value anyway. Two independent
audit panels found it; no mechanical check did, because nothing compared a record's prose against
its own structured fields.

This module is that comparison. It needs no PDF, no render and no paper text: a record that
contradicts itself is detectable from the record alone, which is what makes it cheap enough to run
over every batch of a 3,000-paper production run.

WHAT IT IS NOT
--------------
It cannot tell you the unit is wrong. `mM` and `uM` are both valid units and a closed vocabulary
cannot separate them -- that was established and is not revisited here. It tells you the record
disagrees with ITSELF, which is a strictly weaker claim and a much stronger signal: there is no
benign reason for a note to name a different unit than the field.

A note that merely MENTIONS a unit is not a contradiction. "values converted from ug/mL to uM"
names two units and contradicts nothing. The check therefore fires only when a unit appears in the
note in a frame that asserts what the SOURCE prints -- "table prints", "reported in", "as printed",
"header reads" -- and that unit differs from the field after normalisation.
"""
import argparse, collections, csv, json, os, re, sys

#: Normalise the spellings that mean the same thing. The micro sign has three common encodings
#: (U+00B5 MICRO SIGN, U+03BC GREEK SMALL MU, and a bare `u` from a damaged text layer), and a
#: damaged PDF often yields `lM` for `uM` because the glyph is read as a lowercase L.
_MICRO = 'µμ'
def canon(u):
    if not u:
        return ''
    s = u.strip()
    for ch in _MICRO:
        s = s.replace(ch, 'u')
    s = re.sub(r'^lM$', 'uM', s)              # lM -> uM, the classic text-layer corruption
    s = re.sub(r'\s+', '', s)
    # case matters between mM and MM but not between nM and nm
    low = s.lower()
    table = {'um': 'uM', 'nm': 'nM', 'mm': 'mM', 'pm': 'pM', 'm': 'M',
             'ug/ml': 'ug/mL', 'mg/ml': 'mg/mL', 'ng/ml': 'ng/mL',
             'umol/l': 'uM', 'nmol/l': 'nM', 'mmol/l': 'mM',
             'umol/ml': 'umol/mL', '%': '%'}
    return table.get(low, s)


#: A unit token as it appears in prose.
_UNIT_IN_TEXT = re.compile(
    r'(?<![A-Za-z0-9])('
    r'[' + _MICRO + r'u]M|nM|mM|pM|lM|'
    r'[' + _MICRO + r'u]g/mL|mg/mL|ng/mL|'
    r'[' + _MICRO + r'u]mol/L|nmol/L|mmol/L|[' + _MICRO + r'u]mol/mL'
    r')(?![A-Za-z0-9])')

#: Frames in which a note is ASSERTING what the source prints, rather than mentioning a unit in
#: passing. Without this the check fires on every note that documents a conversion.
_ASSERTION = re.compile(
    r'\b(table|header|column|axis|caption|figure|paper|source|original|printed|prints|'
    r'reported|reports|states|stated|reads|shown|given)\b', re.I)

#: Frames that EXPLAIN a difference, so a mismatch is intentional and must not be flagged.
_BENIGN = re.compile(
    r'\b(convert|converted|conversion|recalculat|normalis|normaliz|expressed as|'
    r'equivalent to|corresponds to|i\.e\.|that is)\b', re.I)


#: A unit NAMED AS WHAT THE SOURCE PRINTS: an assertion word, then a unit within a short window.
#: Built because the first version of this check MISSED doc_117214 -- the case it exists for. That
#: note reads "The packet prints mM ... the rendered PDF Table 3 header reads uM", so it names BOTH
#: the field's unit and the printed one, and a rule that accepted any overlap called it consistent.
#: What matters is not whether the note mentions the field's unit but what it says the SOURCE
#: prints, so the unit is taken from beside the assertion.
_ASSERTED_UNIT = re.compile(
    r'\b(?:table|header|column|axis|caption|figure|paper|source|original|rendered|pdf)\b'
    r'[^.;]{0,60}?\b(?:reads?|prints?|printed|reported|states?|shows?|given|is|are|uses?)\b'
    r'[^.;]{0,30}?(?<![A-Za-z0-9])('
    r'[' + _MICRO + r'u]M|nM|mM|pM|lM|[' + _MICRO + r'u]g/mL|mg/mL|ng/mL|'
    r'[' + _MICRO + r'u]mol/L|nmol/L|mmol/L'
    r')(?![A-Za-z0-9])', re.I)

#: A bare micro sign with no magnitude letter is a DAMAGED spelling of the same unit, not a
#: different one: the text layer lost the `M`. Treating `u` as distinct from `uM` produced 40+
#: false contradictions on doc_11189 alone.
_INCOMPLETE = {'u', 'U', 'l', 'n', 'm', 'p'}


def check_row(units_field, notes):
    """-> (verdict, detail). verdict in {ok, contradiction, note_names_no_unit, no_note}."""
    note = ' '.join(n for n in notes if n)
    if not note.strip():
        return 'no_note', None
    fields = {canon(u) for u in re.split(r'\|\||,|;', units_field or '') if canon(u)}
    fields = {f for f in fields if f not in _INCOMPLETE}
    if not fields:
        return 'note_names_no_unit', None
    # A RESPONSE and a CONCENTRATION are different quantities, so a concentration named in the
    # note cannot contradict a response in the field. doc_122885 reads "the article prints the
    # test concentration as 1 mM" beside a field of `%` inhibition: both are correct and describe
    # different things. 23 rows of that paper were flagged until this case was separated out.
    if fields <= {'%'}:
        return 'ok', 'field holds a response, not a concentration'

    # What does the note say the SOURCE prints? That is the only claim that can contradict.
    asserted = {canon(m.group(1)) for m in _ASSERTED_UNIT.finditer(note)}
    asserted = {a for a in asserted if a not in _INCOMPLETE}
    if asserted:
        if asserted & fields:
            return 'ok', None
        if _BENIGN.search(note):
            return 'ok', 'difference explained in the note'
        return 'contradiction', dict(field_units=sorted(fields),
                                     note_units=sorted(asserted),
                                     basis='note states what the source prints',
                                     note=note[:300])

    found = {canon(m.group(1)) for m in _UNIT_IN_TEXT.finditer(note)}
    found = {f for f in found if f not in _INCOMPLETE}
    if not found:
        return 'note_names_no_unit', None
    if found & fields:
        return 'ok', None
    if _BENIGN.search(note):
        return 'ok', 'difference explained in the note'
    if not _ASSERTION.search(note):
        return 'ok', 'unit mentioned without asserting the source'
    return 'contradiction', dict(field_units=sorted(fields), note_units=sorted(found),
                                basis='note asserts a different unit',
                                note=note[:300])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--annotate', action='store_true',
                    help='write unit_self_contradiction back into --pairs')
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.pairs, encoding='utf-8')))
    if not rows:
        sys.exit('no rows in %s' % a.pairs)

    stats, hits = collections.Counter(), []
    for r in rows:
        notes = [r.get('outcome_note'), r.get('pair_note'), r.get('note'),
                 r.get('units_verbatim')]
        v, d = check_row(r.get('units'), notes)
        stats[v] += 1
        r['unit_self_contradiction'] = int(v == 'contradiction')
        if v == 'contradiction':
            hits.append(dict(pair_uid=r.get('pair_uid'), paper_id=r.get('paper_id'), **d))

    json.dump(dict(stats=dict(sorted(stats.items())), n_rows=len(rows), findings=hits),
              open(a.out, 'w', encoding='utf-8'), indent=1)
    if a.annotate:
        with open(a.pairs, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print('rows checked              %d' % len(rows))
    for k in sorted(stats):
        print('  %-24s %5d' % (k, stats[k]))
    print()
    print('CONTRADICTIONS: %d over %d paper(s)'
          % (len(hits), len({h['paper_id'] for h in hits})))
    for h in hits[:10]:
        print('  %-22s field=%s note=%s' % (h['pair_uid'], h['field_units'], h['note_units']))
    print()
    print('written -> %s' % a.out)


if __name__ == '__main__':
    main()
