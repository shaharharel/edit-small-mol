#!/usr/bin/env python
"""Build the CovRXN feature file: SMILES pair + REACTION (pre/post) + POCKET, per row.

ARCHITECTURE THIS FEEDS (the one that was asked for, and that I drifted away from twice):
    SMILES encoder (pretrained Mol2Mol, takes the HIT)
  + REACTION encoder (pre-covalent state -> post-covalent state, as a TRANSFORMATION)
  + POCKET arm      (directional, lateral)
  --> SMILES decoder (emits the analogue)

THE REACTION CHANNEL IS THE POINT. We hold BOTH complexes for every pair, so the reaction is
observable as two states of one event rather than a static snapshot:
    pre  = the hit's covalent state      (electrophile element, nucleophile residue/atom,
                                          attack angle, dihedral)
    post = the analogue's covalent state (same fields, from the analogue's own crystal)
    delta = post - pre for the continuous fields, plus change flags for the categorical ones
That delta is what "pre/post reactive understanding" means concretely, and nothing in the 2D
SMILES of the hit contains it.

POCKET CHANNEL, per the measurements:
  * LATERAL only. Under 0.3 A jitter the y-direction retains 95.8% of its predictive signal
    (+0.2529 of +0.2641) while z retains 68% (+0.0789, below gate). The attack axis is short and
    tightly constrained, so coordinate error dominates there.
  * Signed-z is kept ONLY as a coarse buriedness sign (grow into protein vs out to solvent),
    which is the single most consequential axis in hit-to-lead and which fine-z noise does not
    invalidate.
"""
from __future__ import annotations
import os, sys, json, math, argparse, collections
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NUC_RES = ['CYS', 'SER', 'THR', 'TYR', 'LYS', 'ASP', 'GLU', 'HIS', 'SEC']
ELEMS = ['C', 'B', 'P', 'S', 'N', 'SE']
HYDRO = {'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PRO', 'GLY', 'CYS'}
AROM = {'PHE', 'TYR', 'TRP', 'HIS'}
CHG = {'ASP', 'GLU', 'LYS', 'ARG'}
SHELLS = (4.0, 7.0, 10.0)


def res_class(r):
    return 1 if r in AROM else (2 if r in CHG else (0 if r in HYDRO else 3))


def pocket_lateral(pk):
    """4 lateral quadrants x 3 shells x 4 residue classes (48) + 4 quadrant free depths
    + 4 signed-z buriedness fractions = 56. z is MARGINALISED for occupancy, kept only as the
    coarse sign, because fine z does not survive crystallographic noise."""
    occ = np.zeros((4, len(SHELLS), 4), np.float32)
    near = np.full(4, 12.0, np.float32)
    zsgn = np.zeros((4, 2), np.float32)
    for p in pk:
        x, y, z = p['xyz']
        r = math.sqrt(x * x + y * y + z * z)
        q = (1 if x >= 0 else 0) + 2 * (1 if y >= 0 else 0)   # LATERAL quadrant, z dropped
        c = res_class(p.get('res', ''))
        for si, s in enumerate(SHELLS):
            if r <= s:
                occ[q, si, c] += 1.0
                break
        if r < near[q]:
            near[q] = r
        zsgn[q, 0 if z >= 0 else 1] += 1.0
    tot = zsgn.sum(1, keepdims=True); tot[tot == 0] = 1.0
    return np.concatenate([occ.ravel(), near, (zsgn / tot)[:, 0]])


def rxn_state(c):
    """The covalent state of ONE complex: what reacted with what, and in what geometry."""
    e = np.zeros(len(ELEMS), np.float32)
    el = (c.get('elec', {}).get('element') or '').upper()
    if el in ELEMS:
        e[ELEMS.index(el)] = 1.0
    n = np.zeros(len(NUC_RES), np.float32)
    nr = c.get('nuc', {}).get('res')
    if nr in NUC_RES:
        n[NUC_RES.index(nr)] = 1.0
    b = c.get('bond', {})
    ang = b.get('angle_elec_nuc_cb')
    dih = b.get('dihedral_nbr_elec_nuc_cb')
    g = np.array([
        (ang or 0.0) / 180.0, 1.0 if ang is not None else 0.0,
        math.sin(math.radians(dih or 0.0)), math.cos(math.radians(dih or 0.0)),
        1.0 if dih is not None else 0.0,
        float(c.get('n_ifp', 0)) / 50.0,
    ], np.float32)
    return np.concatenate([e, n, g])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cdl', default='data/cdl.jsonl')
    ap.add_argument('--complexes', default='data/complexes.jsonl')
    ap.add_argument('--splits', default='data/splits')
    ap.add_argument('--out', default='data/covrxn')
    a = ap.parse_args()

    cx = {}
    for l in open(a.complexes):
        r = json.loads(l)
        if r.get('status') == 'ok':
            cx[r['pdb']] = r

    keyset = {}
    for fold in ('train', 'valid', 'test', 'mpro'):
        p = os.path.join(a.splits, '%s.jsonl' % fold)
        if not os.path.exists(p):
            continue
        for l in open(p):
            r = json.loads(l)
            keyset[(r['pdb_a'], r['pdb_b'], r['hit'], r['analogue'])] = fold

    os.makedirs(a.out, exist_ok=True)
    out = collections.defaultdict(list)
    # DE-LEAK, added after the omission was found. Until now these splits were PROTEIN-DISJOINT
    # AND NOTHING MORE: valid was 19.4% leaked at molecule level and 13.5% of its rows had the
    # ANALOGUE -- the half the model must GENERATE -- already in train. build_training_data.py
    # applies this filter for the baseline; this file never did. The clean counts it produces
    # (mpro 1895 exactly, valid 407, test 387) are the ones every standing fact was quoting, so
    # the filed numbers could not be reproduced from anything this pipeline wrote.
    skipped = collections.Counter()
    for l in open(a.cdl):
        r = json.loads(l)
        ca, cb = cx.get(r.get('pdb_a')), cx.get(r.get('pdb_b'))
        if not ca or not cb:
            skipped['no_complex'] += 1; continue
        fold = keyset.get((r.get('pdb_a'), r.get('pdb_b'), r['hit'], r['analogue']))
        if fold is None:
            skipped['no_fold'] += 1; continue
        pre, post = rxn_state(ca), rxn_state(cb)
        # THE REACTION CHANNEL: pre, post, AND the delta between them.
        rxn = np.concatenate([pre, post, post - pre]).astype(np.float32)
        pocket = pocket_lateral(ca.get('pocket', [])).astype(np.float32)
        out[fold].append({
            'hit': r['hit'], 'analogue': r['analogue'], 'protein': r.get('protein'),
            'op': r['cdl']['OP'],
            'warhead': 'KEEP' if r['cdl']['WARHEAD'] == 'KEEP' else 'SWAP',
            'rxn': rxn.tolist(), 'pocket': pocket.tolist(),
        })

    print('feature dims: reaction %d (pre %d + post %d + delta %d), pocket %d'
          % (len(out['train'][0]['rxn']) if out['train'] else 0,
             len(rxn_state(list(cx.values())[0])), len(rxn_state(list(cx.values())[0])),
             len(rxn_state(list(cx.values())[0])),
             len(out['train'][0]['pocket']) if out['train'] else 0))
    # Train defines what counts as SEEN; eval folds are filtered against it. A row is dropped if
    # EITHER molecule was seen, because a memorised hit leaks through the encoder just as a
    # memorised analogue leaks through the decoder.
    # CANONICALISE BEFORE COMPARING. 59.3% of train SMILES strings in this corpus are NOT already
    # canonical, and 760 raw-distinct molecules collapse to 745 canonical ones -- so a raw-string
    # filter lets the same molecule through under a second writing. Measured residue of the
    # raw-only version: valid 1 row (0.2%), test 14 (3.6%), mpro 0 (0.0%). Every conclusion
    # survived that residue (change rate +31.0->+30.9, +14.4->+14.2, +18.8->+18.2; obedience
    # null either way), but the filter should not depend on how a string happened to be written.
    from rdkit import Chem as _C, RDLogger as _R
    _R.DisableLog('rdApp.*')

    def _canon(x):
        m = _C.MolFromSmiles(x) if x else None
        return _C.MolToSmiles(m) if m is not None else x

    seen = {_canon(r['hit']) for r in out['train']} | {_canon(r['analogue']) for r in out['train']}
    dropped = {}
    for fold in ('valid', 'test', 'mpro'):
        before = len(out[fold])
        out[fold] = [r for r in out[fold]
                     if _canon(r['hit']) not in seen and _canon(r['analogue']) not in seen]
        dropped[fold] = (before, before - len(out[fold]))
    for fold in ('train', 'valid', 'test', 'mpro'):
        p = os.path.join(a.out, '%s.jsonl' % fold)
        with open(p, 'w') as fo:
            for o in out[fold]:
                fo.write(json.dumps(o) + '\n')
        if fold in dropped:
            b, d = dropped[fold]
            print('  %-6s %5d rows (de-leaked: %d -> %d, dropped %d = %.1f%%) -> %s'
                  % (fold, len(out[fold]), b, len(out[fold]), d, 100.0 * d / max(b, 1), p))
        else:
            print('  %-6s %5d rows -> %s' % (fold, len(out[fold]), p))
    print('skipped: %s' % dict(skipped))


if __name__ == '__main__':
    main()
