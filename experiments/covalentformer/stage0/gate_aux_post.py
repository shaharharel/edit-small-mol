#!/usr/bin/env python
"""FEASIBILITY GATE for the auxiliary post-reaction head, BEFORE building anything.

THE PROPOSAL: force the conditioning to matter by making the model predict the POST-REACTION
state, not just the analogue SMILES.

THE TRAP THIS GATE EXISTS TO AVOID. The reaction vector is [pre(21), post(21), delta(21)] --
the post state is ALREADY INSIDE the input. An auxiliary head that reads the reaction encoder
and predicts post-state is an IDENTITY MAP: it trains to ~100% and proves nothing. That is the
INTENT failure again (H(INTENT | other fields) = 0.0000), one level up. So the head must predict
post-state from HIT + POCKET ONLY, with the reaction vector withheld.

WHAT THIS GATE MEASURES, and it is the question that decides whether the build is worth doing:
    does POCKET add anything over the HIT ALONE for predicting the post-reaction state?
If the hit's own 2D structure already determines the nucleophile and the electrophile, the
auxiliary head will learn the 2D prior and the pocket will stay decorative -- we would have
rebuilt the same null with more machinery.

TARGETS (post-reaction state, from the analogue's own crystal):
    nuc_post   which residue the analogue reacts with      (9 classes)
    elec_post  the electrophile element                    (6 classes)
    nuc_change did the nucleophile CHANGE from hit to analogue (binary, the delta)
Leave-Mpro-out, grouped inner lambda selection -- the same protocol as G3, because a random
inner split against a protein-disjoint outer split was worth 0.60 R2 the last time it was done
wrong.
"""
from __future__ import annotations
import os, sys, json, argparse, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdkit import Chem, RDLogger                                     # noqa: E402
from rdkit.Chem import AllChem, DataStructs                          # noqa: E402
RDLogger.DisableLog('rdApp.*')
from run_gates import ridge_cv                                       # noqa: E402
from run_gate3_v2 import pocket_features, MPRO                       # noqa: E402

NUC = ['CYS', 'SER', 'THR', 'TYR', 'LYS', 'ASP', 'GLU', 'HIS', 'SEC']
ELEM = ['C', 'B', 'P', 'S', 'N', 'SE']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cdl', default='data/cdl.jsonl')
    ap.add_argument('--complexes', default='data/complexes.jsonl')
    ap.add_argument('--nbits', type=int, default=512)
    ap.add_argument('--out', default='results/gates/AUX_POST.json')
    a = ap.parse_args()

    cx = {}
    for l in open(a.complexes):
        r = json.loads(l)
        if r.get('status') == 'ok':
            cx[r['pdb']] = r

    X2, X3, grp = [], [], []
    ys = collections.defaultdict(list)
    skip = collections.Counter()
    for l in open(a.cdl):
        r = json.loads(l)
        ca, cb = cx.get(r.get('pdb_a')), cx.get(r.get('pdb_b'))
        if not ca or not cb:
            skip['no_complex'] += 1; continue
        na = (ca.get('nuc') or {}).get('res')
        nb = (cb.get('nuc') or {}).get('res')
        eb = ((cb.get('elec') or {}).get('element') or '').upper()
        if nb not in NUC or eb not in ELEM or na not in NUC:
            skip['bad_state'] += 1; continue
        m = Chem.MolFromSmiles(r['hit'])
        if m is None:
            skip['bad_smiles'] += 1; continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, a.nbits)
        v = np.zeros(a.nbits, np.int8); DataStructs.ConvertToNumpyArray(fp, v)
        pf = pocket_features(ca.get('pocket', []))
        X2.append(np.concatenate([v, [1.0]]))                 # HIT ALONE (2D)
        X3.append(np.concatenate([v, pf, [1.0]]))             # HIT + POCKET
        ys['nuc_post'].append(float(NUC.index(nb)))
        ys['elec_post'].append(float(ELEM.index(eb)))
        ys['nuc_change'].append(1.0 if na != nb else 0.0)
        grp.append(MPRO if r.get('protein') == MPRO else 'other_%d' % (len(grp) % 5))

    nm = sum(1 for g in grp if g == MPRO)
    print('AUX-POST gate | rows %d (Mpro %d = %.1f%%) | skipped %s'
          % (len(X2), nm, 100.0 * nm / max(len(X2), 1), dict(skip)))
    print('  features: hit-alone %d | hit+pocket %d (+%d pocket cells)\n'
          % (len(X2[0]), len(X3[0]), len(X3[0]) - len(X2[0])))
    out = {'n': len(X2), 'n_mpro': nm, 'targets': {}}
    print('  %-12s %10s %10s %12s %10s  %s'
          % ('target', 'majority', 'R2(hit)', 'R2(hit+pkt)', 'delta', 'verdict'))
    for t in ('nuc_post', 'elec_post', 'nuc_change'):
        y = ys[t]
        cnt = collections.Counter(y)
        maj = max(cnt.values()) / len(y)
        r2 = ridge_cv(X2, y, grp); r3 = ridge_cv(X3, y, grp)
        d = r3 - r2
        v = 'POCKET ADDS' if d >= 0.05 else 'pocket adds nothing'
        out['targets'][t] = {'majority': round(maj, 4), 'R2_hit': round(r2, 4),
                             'R2_hit_pocket': round(r3, 4), 'delta': round(d, 4), 'verdict': v}
        print('  %-12s %9.1f%% %10.4f %12.4f %10.4f  %s' % (t, 100 * maj, r2, r3, d, v))
        print('               class dist: %s'
              % {(NUC[int(k)] if t == 'nuc_post' else ELEM[int(k)] if t == 'elec_post' else int(k)): vv
                 for k, vv in cnt.most_common(5)})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=2)
    print('\nwrote %s' % a.out)


if __name__ == '__main__':
    main()
