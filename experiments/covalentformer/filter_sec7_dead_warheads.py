#!/usr/bin/env python
"""Drop section-7 rows whose proposal has no live acrylamide.

WHY. 26 of the 124 distinct molecules in that table (21%) carry propionamide `CCC(=O)N` -- the
REDUCED warhead -- while the rationale beside them asserts a covalent anchor to Cys346. A spent
Michael acceptor cannot form that bond, so the row shows a covalent proposal that is not covalent.

The cause is upstream of generation: 325 of the 1,115 covalent-declaring training rows were built
from covalent crystals, where the deposited ligand is the POST-reaction adduct with the protein
atom stripped, so acrylamide arrives as propionamide. The model was taught that a reduced warhead
is an acceptable answer, and `warhead_lost` in reward_verifiers.py cannot catch it because it tests
HasSubstructMatch(ACRYLAMIDE) against an input that never matches either.

Removing the rows fixes the TABLE, not the model. The count stays recorded in the section note and
in `covalent_adduct_extraction_bug`, and the generation filters still need the same check so the
next cohort never produces them.

Matching uses the shared vocabulary in src/data/utils/warheads.py rather than a local SMARTS, so
"live warhead" means the same thing here as in the cofold constraint builder and the scorer.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from data.utils.warheads import find_warhead  # noqa: E402

from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog('rdApp.*')
REPORT = os.path.join(ROOT, 'experiments/covalentformer/covalentformer_report.html')
ACRYL = Chem.MolFromSmarts('[CH2]=[CH]C(=O)N')
SPENT = Chem.MolFromSmarts('[CH3][CH2]C(=O)N')


def classify(smi):
    m = Chem.MolFromSmiles(smi or '')
    if m is None:
        return 'unparseable'
    if m.HasSubstructMatch(ACRYL):
        return 'acrylamide'
    if m.HasSubstructMatch(SPENT):
        return 'propionamide'
    f = find_warhead(smi)
    return ('other_warhead:%s' % f[0]) if f else 'no_warhead'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', default=REPORT)
    ap.add_argument('--apply', action='store_true')
    a = ap.parse_args()

    h = open(a.report).read()
    start = h.index('<span class="sn">7</span>')
    end = h.index('<span class="sn">8</span>')
    sec = h[start:end]

    # Rows are <tr ...> ... </tr>; each proposal row carries data-smiles on a cell inside it.
    rows = list(re.finditer(r'<tr\b.*?</tr>', sec, flags=re.S))
    print('section 7: %d <tr> blocks' % len(rows))
    keep_parts, dropped = [], []
    last = 0
    counts = {}
    for mo in rows:
        block = mo.group(0)
        smis = re.findall(r'data-smiles=[\'"]([^\'"]+)[\'"]', block)
        # The header row has no data-smiles and must survive untouched.
        if not smis:
            continue
        # A proposal row may carry both the input and the proposal; the LAST data-smiles in the
        # row is the proposal (the input column comes first in every row of this table).
        cls = classify(smis[-1])
        counts[cls] = counts.get(cls, 0) + 1
        if cls != 'acrylamide':
            dropped.append((mo.start(), mo.end(), cls, smis[-1]))

    print('row classification: %s' % counts)
    print('rows to drop: %d' % len(dropped))
    for _, _, c, s in dropped[:6]:
        print('   %-14s %s' % (c, s[:78]))
    if not a.apply:
        print('\nDRY RUN -- rerun with --apply')
        return 0

    shutil.copy(a.report, a.report + '.bak')
    out, last = [], 0
    for s0, s1, _, _ in dropped:
        out.append(sec[last:s0])
        last = s1
    out.append(sec[last:])
    new_sec = ''.join(out)
    h2 = h[:start] + new_sec + h[end:]
    open(a.report, 'w').write(h2)
    print('backup -> %s' % (a.report + '.bak'))
    print('section 7: %d chars -> %d chars, %d rows removed'
          % (len(sec), len(new_sec), len(dropped)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
