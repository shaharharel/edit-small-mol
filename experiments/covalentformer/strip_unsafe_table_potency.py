#!/usr/bin/env python
"""Remove `table_potency` from a built package, and record why, keeping `table_rows`.

WHY IT IS BEING PULLED RATHER THAN PATCHED. Six independent extractors ran the 20-paper v6 round
and four distinct failure modes came back, each of which produces data that looks correct:

  * doc_30c663d5 -- all 57 entries are CC50, a CYTOTOXICITY column, shipped as the potency. The
    values are accurately transcribed, so nothing looks broken; an extractor following the brief
    would have recorded cytotoxicity as antiviral potency, wrong by ~3 orders of magnitude.
  * doc_7bb0e84e -- 19 entries keyed on the table's `Entry` index column instead of the compound
    id, so any join on `label` pairs the WRONG MOLECULES. Compound ids a1-1...a27-2 never appear.
  * doc_72705e77 -- `label` is "2F", a wrapped substituent cell, and the values are the +/-SD
    halves of three EC50 cells rather than the EC50s.
  * doc_1a1a4fb9 -- two assays merged into one string: endpoint "IC50 (nM)", value "0.5 7".

The spanning-header bug behind the first of these is fixed in reconstruct_tables.py (every column
is now emitted with its target composed into `endpoint`). The other three are not one bug: they
are the general problem that a reconstructed grid does not know which of its numeric columns is
the assay the paper argues about, nor which column holds the compound id. Guessing is what caused
all four, and a wrong guess here is invisible downstream.

MY OWN VALIDATION DID NOT CATCH ANY OF THEM. The 95.3% ChEMBL agreement compared each value
against the list of ALL activities ChEMBL holds for that compound in that paper, so an off-target
column, a cytotoxicity column, or a value keyed to the wrong label still matched something. It
measured "this number is in ChEMBL for this compound", not "this is the activity". Three
extractors said so independently before I did.

WHAT STAYS. `table_rows` -- the reconstructed grid -- is kept: it is the field extractors said
earns its place (it repairs scrambled R-group blocks, and it caught three errors in the papers
themselves). It carries no claim about which column means what, so reading it is the extractor's
judgement, which is where that decision belongs.

    python experiments/covalentformer/strip_unsafe_table_potency.py --pkg <package dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import os

NOTE = ('WITHDRAWN before this package was issued. A reconstructed grid cannot tell which of its '
        'numeric columns is the assay a paper argues about, nor which column holds the compound '
        'id; guessing produced a cytotoxicity column shipped as potency, entries keyed on an '
        'Entry-index column, and standard-deviation halves shipped as values. Read the numbers '
        'off `table_rows` yourself and say in the record which column you used.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--keep-grid', action='store_true', default=True)
    a = ap.parse_args()
    pkg = os.path.expanduser(a.pkg)

    n = stripped = trips = kept_grid = 0
    for f in sorted(glob.glob(os.path.join(pkg, 'tasks', '*.json'))):
        n += 1
        try:
            d = json.load(open(f))
        except ValueError:
            continue
        if 'table_potency' in d:
            trips += len(d.get('table_potency') or [])
            if d.get('table_potency'):
                stripped += 1
            del d['table_potency']
        if (d.get('table_rows') or '').strip():
            kept_grid += 1
        d['table_potency_withdrawn'] = NOTE
        with open(f, 'w') as fh:
            json.dump(d, fh, indent=1)

    bj = os.path.join(pkg, 'BUILD.json')
    if os.path.exists(bj):
        b = json.load(open(bj))
        b['table_potency'] = 'withdrawn before issue'
        b['table_potency_withdrawn_reason'] = NOTE
        b['table_triples_withdrawn'] = trips
        b['papers_with_table_grid'] = kept_grid
        with open(bj, 'w') as fh:
            json.dump(b, fh, indent=1)

    print('tasks            : %d' % n)
    print('had table_potency: %d  (%d entries withdrawn)' % (stripped, trips))
    print('keep table_rows  : %d papers' % kept_grid)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
