#!/usr/bin/env python
"""Cross-check the resolved ChEMBL potencies against the numbers the paper itself reports.

WHY THIS EXISTS. The six-judge round found a failure mode I had no check for: the resolver picks
ONE assay out of the several a paper contains, and sometimes it is not the assay the paper argues
about. judge_6 confirmed 4 of its 50 rows outright --

    doc_63035   resolved 1590 -> 1630 nM   paper ~34 -> 3.4 nM     ("not the same measurement")
    doc_127752  resolved 572 / 3.0 nM      paper 223 / 2 nM
    doc_58782   resolved 16020 / 7880 nM   printed 5.07 / 5.26 mM
    doc_50107   resolved EC50 REVERSES the paper's IC50 claim that 72 beats 77

-- plus 3 more unverifiable, and judge_1 independently hit doc_63035#2 (paper claims 10-fold for
Me->Et, the resolved same-assay pair gives 1.2-fold) and judge_3 hit doc_122967#0 (paper's free
energies imply ~100x better, resolved pair is 20x worse). A wrong assay does not look wrong: the
molecules are right, the labels are right, the value is a real ChEMBL measurement. It is simply a
delta the paper never claimed, and training on it teaches a potency change that did not happen.

THE CHECK WAS ALREADY POSSIBLE AND I MISSED IT. judge_6's observation: `outcome_as_reported`
carries the paper's own numbers for ~80% of rows, and in its sample 36 of ~40 checkable rows
matched the resolved values exactly, several to three significant figures. So the corpus can
verify itself -- pull every number out of the outcome text, unit-normalise to nM, and require the
resolved value_before/value_after to appear. That is what this does.

WHAT IT CANNOT DO. A row whose outcome text carries no number is unverifiable, not wrong; it goes
to its own tier rather than being dropped. And a match on ONE side only is weaker than both, so
the tiers are reported separately rather than collapsed into a pass rate.

    python experiments/covalentformer/verify_delta_vs_outcome.py \
        --pairs data/lit_extract/v6_pairs_resolved.csv --intents data/lit_extract/v6_intents \
        --out data/lit_extract/v6_delta_verification.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter

# 5.07 mM | 3.4 nM | 0.32 uM | 190 mM | 8.6 nM | 23 nM. The unit may be attached or spaced, and
# the micro sign comes in two codepoints -- MICRO SIGN U+00B5 and GREEK SMALL MU U+03BC. Missing
# the second one is not hypothetical: it made a 1000x error in my own ChEMBL potency check and
# turned a true 86.5% agreement into a reported 59.7%.
UNIT = r'(nM|n\s*M|[µμu]\s*M|mM|pM|nmol|M)'
NUM = r'\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?'

TO_NM = {'pm': 1e-3, 'nm': 1.0, 'um': 1e3, 'µm': 1e3, 'μm': 1e3, 'mm': 1e6, 'm': 1e9,
         'nmol': 1.0}

# A UNIT IS SHARED ACROSS A LIST, and missing that is what made this check useless on its first
# run. judge_6 cited 14483 as an exact match in doc_117402; my first parser found only 2252,
# because the paper writes "IC50 values of 13 and 14,483 nM" -- the first number has no adjacent
# unit and the second carries a thousands separator. On judge_6's own 50 rows that single-number
# reading reported 15 conflicts where a chemist found 4. So: strip separators, and let every
# number in a run inherit the unit that terminates the run.
RUN = re.compile(r'((?:' + NUM + r')(?:\s*(?:,|and|to|vs\.?|/|–|-)\s*(?:' + NUM + r'))*)'
                 r'\s*' + UNIT, re.I)
BARE = re.compile(NUM)


def numbers_nM(text):
    """-> set of values in nM mentioned anywhere in the text, units shared across a list."""
    out = set()
    for run, unit in RUN.findall(text or ''):
        f = TO_NM.get(unit.lower().replace(' ', ''))
        if f is None:
            continue
        for v in BARE.findall(run.replace(',', '') if ',' in run else run):
            try:
                out.add(float(v) * f)
            except ValueError:
                pass
    return out


def near(v, cands, tol):
    return any(abs(v - c) <= tol * max(abs(v), abs(c)) for c in cands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--intents', required=True)
    ap.add_argument('--tol', type=float, default=0.20)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    epi = {}
    for fn in os.listdir(a.intents):
        if fn.endswith('.json'):
            d = json.load(open(os.path.join(a.intents, fn)))
            for i, e in enumerate(d.get('episodes') or []):
                epi['%s#%d' % (fn[:-5], i)] = e

    st = Counter()
    w = csv.writer(open(a.out, 'w', newline=''))
    w.writerow(['intent_id', 'doc_id', 'label_a', 'label_b', 'std_type', 'value_a', 'value_b',
                'delta', 'verdict', 'paper_numbers_nM'])

    for r in csv.DictReader(open(a.pairs)):
        if r['delta'] in ('', 'None'):
            continue
        d = float(r['delta'])
        if d == 0:
            continue
        e = epi.get(r['intent_id'], {})
        txt = ' '.join(str(e.get(k) or '') for k in ('outcome', 'reason_verbatim', 'purpose'))
        cands = numbers_nM(txt)
        va, vb = float(r['value_a']), float(r['value_b'])
        if not cands:
            verdict = 'no_number_in_text'
        else:
            ha, hb = near(va, cands, a.tol), near(vb, cands, a.tol)
            if ha and hb:
                verdict = 'both_match'
            elif ha or hb:
                verdict = 'one_match'
            else:
                # the paper quotes numbers and NEITHER resolved value is among them. This is the
                # wrong-assay signature the judges found.
                verdict = 'CONFLICT'
        st[verdict] += 1
        if verdict in ('CONFLICT', 'one_match'):
            w.writerow([r['intent_id'], r['doc_id'], r['label_a'], r['label_b'], r['std_type'],
                        va, vb, d, verdict,
                        ';'.join('%g' % x for x in sorted(cands)[:12])])

    tot = sum(st.values())
    print('pairs with a signed delta : %d' % tot)
    for k in ('both_match', 'one_match', 'CONFLICT', 'no_number_in_text'):
        print('  %-20s %6d  %5.1f%%' % (k, st[k], 100 * st[k] / tot))
    chk = st['both_match'] + st['one_match'] + st['CONFLICT']
    if chk:
        print('among CHECKABLE rows (%d): conflict rate %.1f%%' % (chk, 100 * st['CONFLICT'] / chk))
    print('wrote %s  (conflicts and one-sided matches only)' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
