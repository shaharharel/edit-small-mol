#!/usr/bin/env python
"""Cap rows per rationale WITHOUT throwing away input molecules.

WHY THIS EXISTS. Two separate redundancies live in the R corpus, and they are not the same size:

  axis B  one rationale attached to many analogues   3.08 rows/rationale, 87.4% of rows
  axis A  one input molecule with many rationales    1.62 rationales/molecule, 31% of molecules

`cap_rationale_multiplicity.py --cap 1` removes axis B completely (87.4% -> 0.0%) and extends the
productive training window 13.7x on v6. But it keeps all 6,247 rationales while dropping input
molecules from 6,328 to 3,908 -- it discards 38% of the MOLECULES, because each rationale keeps
only its single most structurally distinctive analogue. For a model whose input is the molecule,
that is a real loss of input diversity, and it is the obvious suspect for why cap-1 bought a much
longer schedule without buying specificity (+0.0065 same-doc against the incumbent's +0.0077).

WHAT THIS DOES INSTEAD. One row per rationale, as cap-1, but the row is chosen so that every input
molecule survives somewhere in the corpus. Greedy over rationales, preferring a row whose molecule
is not yet covered; any molecule still uncovered afterwards is added back with its own best row.
The result keeps axis B at ~1 and axis A intact, so the two levers are finally separable.

VAL IS NEVER TOUCHED, for the same reason as the original cap: it is the measuring instrument, and
changing it between arms would make their losses incomparable.
"""
from __future__ import annotations

import argparse
import collections
import json
import os


def distinctness(row, group):
    """How unlike the group's other analogues this row's molecule is, by token overlap.

    The original cap uses an RDKit fingerprint distance. This deliberately uses a cheap
    character-trigram distance instead so the script runs where rdkit is not installed; the
    choice only breaks ties INSIDE a rationale group, and the molecule-coverage rule below
    dominates the selection anyway.
    """
    def tri(s):
        s = s or ''
        return {s[i:i + 3] for i in range(max(0, len(s) - 2))}
    mine = tri(row.get('analogue_smiles'))
    if not mine:
        return 0.0
    others = [tri(r.get('analogue_smiles')) for r in group if r is not row]
    if not others:
        return 1.0
    sim = max((len(mine & o) / len(mine | o)) if (mine | o) else 0.0 for o in others)
    return 1.0 - sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.src) if l.strip()]
    train = [r for r in rows if r.get('split') == 'train']
    other = [r for r in rows if r.get('split') != 'train']

    groups = collections.defaultdict(list)
    for r in train:
        groups[(r.get('sentence') or '').strip()].append(r)

    all_mols = {(r.get('input_smiles') or '').strip() for r in train}
    all_mols.discard('')

    # pass 1: one row per rationale, preferring a molecule nothing has covered yet
    covered, kept = set(), []
    for sent, g in sorted(groups.items()):
        fresh = [r for r in g if (r.get('input_smiles') or '').strip() not in covered]
        pool = fresh or g
        pick = max(pool, key=lambda r: distinctness(r, g))
        kept.append(pick)
        covered.add((pick.get('input_smiles') or '').strip())

    # pass 2: add back any molecule still missing, using its most distinctive row
    missing = all_mols - covered
    by_mol = collections.defaultdict(list)
    for r in train:
        by_mol[(r.get('input_smiles') or '').strip()].append(r)
    added = 0
    for m in sorted(missing):
        g = by_mol[m]
        kept.append(max(g, key=lambda r: distinctness(r, groups[(r.get('sentence') or '').strip()])))
        added += 1

    out = kept + other
    os.makedirs(os.path.dirname(a.dst), exist_ok=True)
    with open(a.dst, 'w') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')

    ratk = collections.Counter((r.get('sentence') or '').strip() for r in kept)
    molk = collections.defaultdict(set)
    for r in kept:
        molk[(r.get('input_smiles') or '').strip()].add((r.get('sentence') or '').strip())
    print('  train %d -> %d rows (+%d added back for molecule coverage)'
          % (len(train), len(kept), added))
    print('  rationales %d -> %d  (all kept: %s)'
          % (len(groups), len(ratk), len(ratk) == len(groups)))
    print('  molecules  %d -> %d  (all kept: %s)'
          % (len(all_mols), len(molk), len(molk) == len(all_mols)))
    print('  axis B rows/rationale mean %.2f max %d'
          % (sum(ratk.values()) / len(ratk), max(ratk.values())))
    print('  wrote %s (%d rows incl. %d non-train)' % (a.dst, len(out), len(other)))


if __name__ == '__main__':
    main()
