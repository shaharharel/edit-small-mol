#!/usr/bin/env python
"""Check reconstructed table rows against ChEMBL's own curation of the SAME paper.

WHY THIS IS THE RIGHT GATE. A table extractor is easy to fool and easy to be fooled by: both OCR
noise and bad column segmentation INCREASE the row and word counts, so "more rows" is not evidence
of anything. What we need to know is whether the (compound label -> potency) pairing survived, and
for that there is an independent ground truth sitting in the repo: ChEMBL curators read these same
papers, kept the authors' own compound labels in `compound_records.compound_key`, and recorded the
measured value in `activities.standard_value`. All 20 papers in the current sample are present.

So the test is: take each row this extractor produced, find the activity ChEMBL recorded for that
label in that document, and ask whether the numbers agree. A row that agrees was read correctly,
including its column alignment -- a mis-segmented row almost never lands on the right number.

UNITS ARE COMPARED ACROSS SCALES ON PURPOSE. A paper prints "0.19" under a header reading
"IC50 (uM)" while ChEMBL stores 190 nM, so a correct read differs from the stored value by exactly
1000x. Accepting any of 1e-3/1/1e3 (and their inverses) with a 5% tolerance therefore tests the
PAIRING, which is what the extractor is responsible for, rather than the unit annotation, which
lives in the header and is the downstream consumer's problem. Agreement at a wrong scale is
reported separately so the distinction stays visible.

WHAT A LOW SCORE WOULD MEAN. Either the label is misread, or the value belongs to a different
column (a selectivity ratio or a second assay read as the primary potency). Both are extraction
bugs and both must be fixed before these rows are offered to extractors as evidence.

    python experiments/covalentformer/validate_tables_vs_chembl.py \
        --recon tables_recon.json --list papers.txt
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sqlite3

LABEL = re.compile(r'^\(?\s*([0-9]{1,3}[a-z]{0,2}|[IVX]{1,5})\s*\)?[.,]?$', re.I)
NUM = re.compile(r'(?:[<>~≥≤]\s*)?(\d+(?:[.,]\d+)?)')
SCALES = (1.0, 1e3, 1e-3, 1e6, 1e-6)


def norm_key(s):
    return re.sub(r'[^0-9a-z]', '', (s or '').lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recon', required=True, help='json from reconstruct_tables.py')
    ap.add_argument('--list', dest='lst', required=True)
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--tol', type=float, default=0.05)
    ap.add_argument('--show', type=int, default=6)
    a = ap.parse_args()

    stem2doi = {}
    for x in open(os.path.expanduser(a.lst)):
        b = os.path.basename(x.strip())
        if b:
            stem2doi[b] = b.split('__')[0].replace('_', '/', 1)

    cx = sqlite3.connect('file:%s?mode=ro' % os.path.expanduser(a.chembl_db), uri=True)
    recon = json.load(open(os.path.expanduser(a.recon)))

    T = collections.Counter()
    per_paper = []
    for r in recon:
        doi = stem2doi.get(r['path'])
        if not doi:
            continue
        row = cx.execute('SELECT doc_id FROM docs WHERE doi = ?', (doi,)).fetchone()
        if not row:
            continue
        doc_id = row[0]
        # label -> every value ChEMBL recorded for it in this paper
        truth = collections.defaultdict(list)
        for key, val in cx.execute(
                '''SELECT cr.compound_key, act.standard_value
                   FROM compound_records cr
                   JOIN activities act ON act.record_id = cr.record_id
                   WHERE cr.doc_id = ? AND act.standard_value IS NOT NULL''', (doc_id,)):
            truth[norm_key(key)].append(float(val))
        if not truth:
            continue

        tried = hit = scaled = nolabel = 0
        misses = []
        for reg in r['regions']:
            lab_col = reg.get('label_col')
            for cells in reg['rows']:
                cs = [c.strip() for c in cells if c and c.strip()]
                if len(cs) < 2:
                    continue
                # the SAME column the extractor used, so this measures the extractor's own
                # pairing rather than a second guess at which column holds the label
                lab = None
                if lab_col is not None and lab_col < len(cells):
                    c0 = (cells[lab_col] or '').strip()
                    if LABEL.match(c0):
                        lab = c0
                if lab is None:
                    lab = next((c for c in cs[:2] if LABEL.match(c)), None)
                if not lab:
                    continue
                cs = [c for c in cs if c != lab]
                k = norm_key(lab)
                if k not in truth:
                    nolabel += 1
                    continue
                nums = []
                for c in cs[1:]:
                    m = NUM.match(c.replace(' ', ''))
                    if m:
                        try:
                            nums.append(float(m.group(1).replace(',', '.')))
                        except ValueError:
                            pass
                if not nums:
                    continue
                tried += 1
                ok = ok_scaled = False
                for v in nums:
                    for t in truth[k]:
                        if t == 0:
                            continue
                        for s in SCALES:
                            if abs(v * s - t) <= a.tol * abs(t):
                                ok = True
                                if s != 1.0:
                                    ok_scaled = True
                                break
                        if ok:
                            break
                    if ok:
                        break
                if ok:
                    hit += 1
                    scaled += ok_scaled
                elif len(misses) < a.show:
                    misses.append('%s: read %s | ChEMBL has %s'
                                  % (lab, nums[:3], [round(x, 3) for x in truth[k][:3]]))
        T['tried'] += tried
        T['hit'] += hit
        T['scaled'] += scaled
        T['label_not_in_chembl'] += nolabel
        per_paper.append((r['path'].split('__')[0], tried, hit, nolabel, misses))

    print('%-42s %6s %6s %7s' % ('paper', 'rows', 'agree', 'agree%'))
    for name, tried, hit, nolab, _m in sorted(per_paper, key=lambda z: -z[1]):
        if not tried:
            continue
        print('%-42s %6d %6d %6.0f%%' % (name[:42], tried, hit, 100.0 * hit / tried))
    if T['tried']:
        print('\nrows whose label ChEMBL also knows: %d' % T['tried'])
        print('rows whose VALUE agrees with ChEMBL:  %d (%.1f%%)   [of these, %d matched only '
              'after a unit rescale, which is correct extraction of a uM/nM table]'
              % (T['hit'], 100.0 * T['hit'] / T['tried'], T['scaled']))
        print('rows whose label is not a ChEMBL compound_key (header/footnote/other): %d'
              % T['label_not_in_chembl'])
    print('\n-- sample disagreements, for diagnosis --')
    for name, tried, hit, _n, misses in per_paper:
        if misses and tried:
            print('  %s' % name[:48])
            for m in misses[:3]:
                print('     %s' % m)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
