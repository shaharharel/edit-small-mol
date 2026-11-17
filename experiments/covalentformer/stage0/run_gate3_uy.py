#!/usr/bin/env python
"""G3-uy — the SIZE-AWARE pocket-direction gate, and the PRODUCER for a number that had none.

WHY THIS FILE EXISTS. The standing fact "pocket predicts lateral direction u_y at +0.1462
against a size-aware baseline" was quoted all night and existed ONLY as a prose comment at
extract_complexes.py:169. No script on disk computed it. The only artifact that did exist,
G3_v2.json, reports d_centroid_y = +0.2643 -- the RAW displacement, which is inflated because a
bigger analogue moves its centroid further in EVERY direction. That is the number the standing
fact forbids quoting, and it was the only one a reader could find.

THE FIX. Target the UNIT vector u = d / ||d||. Dividing out the magnitude removes the size
channel by construction, so what is left is DIRECTION: given the hit and its pocket, which WAY
does the analogue grow? The 2D baseline still sees the hit's ECFP4, so anything it can infer
from the hit's own chemotype is already priced in.

METHOD, matched to the rules paid for earlier:
  * leave-Mpro-out (Mpro is 38.5% of rows and ALWAYS its own fold)
  * lambda chosen on a GROUPED inner split -- a random inner split against a protein-disjoint
    outer split was worth 0.60 R2 the last time it was done wrong (#182)
  * magnitude ||d|| reported ALONGSIDE as its own target, so the size channel is visible rather
    than hidden inside the direction claim
"""
from __future__ import annotations
import os, sys, json, argparse, collections
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdkit import Chem, RDLogger                                    # noqa: E402
from rdkit.Chem import AllChem, DataStructs                         # noqa: E402
RDLogger.DisableLog('rdApp.*')
from run_gates import ridge_cv, ridge_cv_perfold                    # noqa: E402
from run_gate3_v2 import pocket_features, MPRO                      # noqa: E402


def unit_targets(ca, cb):
    """Direction of the analogue's centroid shift, in the HIT's reaction frame, as a UNIT vector.

    u_x / u_y / u_z are scale-free: doubling every atom's displacement leaves them unchanged.
    norm is kept as a separate target so the size effect is measured, not smuggled."""
    a = np.array([t['xyz'] for t in ca.get('ligand_atoms', [])], float)
    b = np.array([t['xyz'] for t in cb.get('ligand_atoms', [])], float)
    if len(a) < 3 or len(b) < 3:
        return None
    d = b.mean(0) - a.mean(0)
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return None                       # no displacement -> direction undefined, not zero
    u = d / n
    return {'u_x': float(u[0]), 'u_y': float(u[1]), 'u_z': float(u[2]), 'norm_d': n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cdl', default='data/cdl.jsonl')
    ap.add_argument('--complexes', default='data/complexes.jsonl')
    ap.add_argument('--nbits', type=int, default=512)
    ap.add_argument('--out', default='results/gates/G3_uy.json')
    a = ap.parse_args()

    cx = {}
    for line in open(a.complexes):
        r = json.loads(line)
        if r.get('status') == 'ok':
            cx[r['pdb']] = r

    X2, X3, ys, grp = [], [], collections.defaultdict(list), []
    skipped = collections.Counter()
    for line in open(a.cdl):
        r = json.loads(line)
        ca, cb = cx.get(r.get('pdb_a')), cx.get(r.get('pdb_b'))
        if not ca or not cb:
            skipped['no_complex'] += 1; continue
        tg = unit_targets(ca, cb)
        if tg is None:
            skipped['no_direction'] += 1; continue
        m = Chem.MolFromSmiles(r['hit'])
        if m is None:
            skipped['bad_smiles'] += 1; continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, a.nbits)
        v = np.zeros(a.nbits, np.int8); DataStructs.ConvertToNumpyArray(fp, v)
        pf = pocket_features(ca.get('pocket', []))
        X2.append(np.concatenate([v, [1.0]]))
        X3.append(np.concatenate([v, pf, [1.0]]))
        for k, val in tg.items():
            ys[k].append(val)
        grp.append(MPRO if r.get('protein') == MPRO else 'other_%d' % (len(grp) % 5))

    nm = sum(1 for g in grp if g == MPRO)
    print('G3-uy  rows %d  (Mpro %d = %.1f%%)  skipped %s'
          % (len(X2), nm, 100.0 * nm / max(len(X2), 1), dict(skipped)))
    out = {'n': len(X2), 'n_mpro': nm, 'gate_delta': 0.15, 'targets': {}}
    print('\n  %-10s %10s %12s %10s  %s' % ('target', 'R2(2D)', 'R2(2D+3D)', 'delta', 'verdict'))
    for tgt in ('u_x', 'u_y', 'u_z', 'norm_d'):
        y = ys[tgt]
        r2 = ridge_cv(X2, y, grp); r3 = ridge_cv(X3, y, grp)
        d = r3 - r2
        v = 'PASS' if d >= 0.15 else 'fail'
        # PER-FOLD, NOT POOLED. This file's own docstring (line 17) promises leave-Mpro-out and
        # "Mpro is ALWAYS its own fold", but every number it ever wrote came from ridge_cv, which
        # pools all OOF predictions against the GLOBAL mean. ridge_cv_perfold already existed and
        # was never imported here -- the identical dead-code defect found in run_gates.py's g3().
        # Mpro is 2,163 of 5,519 rows (39.2%), so a pooled u_y is 39% one protein by construction.
        # The pooled numbers are KEPT alongside, renamed _POOLED, so the two are never confused.
        p2, per2 = ridge_cv_perfold(X2, y, grp)
        p3, per3 = ridge_cv_perfold(X3, y, grp)
        folds = {}
        for g in per2:
            d_own = per3[g]['r2_own'] - per2[g]['r2_own']
            folds[g] = {'n': per2[g]['n'],
                        'R2_2D_own': round(per2[g]['r2_own'], 4),
                        'R2_3D_own': round(per3[g]['r2_own'], 4),
                        'delta_own': round(d_own, 4),
                        'verdict': 'PASS' if d_own >= 0.15 else 'FAIL'}
        out['targets'][tgt] = {'R2_2D_POOLED': round(r2, 4),
                               'R2_2D_plus_3D_POOLED': round(r3, 4),
                               'delta_POOLED': round(d, 4), 'verdict_POOLED': v,
                               'per_fold': folds,
                               'n_folds_PASS': sum(1 for f in folds.values()
                                                   if f['verdict'] == 'PASS')}
        print('  %-10s %10.4f %12.4f %10.4f  %s  [per-fold PASS %d/%d]'
              % (tgt, r2, r3, d, v, out['targets'][tgt]['n_folds_PASS'], len(folds)))
        for g in sorted(folds, key=lambda k: k != MPRO):
            f = folds[g]
            print('      %-10s n=%-6d 2D %+.4f  3D %+.4f  delta %+.4f  %s'
                  % (g, f['n'], f['R2_2D_own'], f['R2_3D_own'], f['delta_own'], f['verdict']))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=2)
    uy = out['targets']['u_y']['delta_POOLED']
    uyf = out['targets']['u_y']['per_fold']
    print('\nu_y delta %+.4f POOLED vs gate 0.15 -> %s'
          % (uy, 'PASS' if uy >= 0.15 else 'BELOW GATE'))
    print('u_y PER-FOLD: %d/%d folds PASS. Mpro (n=%d) delta %+.4f.'
          % (out['targets']['u_y']['n_folds_PASS'], len(uyf),
             uyf[MPRO]['n'], uyf[MPRO]['delta_own']))
    print('  Quote the PER-FOLD value. The pooled one is 39%% one protein.')
    print('  (size channel, for comparison: norm_d delta %+.4f POOLED)'
          % out['targets']['norm_d']['delta_POOLED'])
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
