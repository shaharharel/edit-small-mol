#!/usr/bin/env python
"""G3 v2 — the descriptor null, rebuilt after v1 was shown to be unable to find the effect.

WHAT WAS WRONG WITH v1 (my error, caught by the user):
  * FEATURES were a BLOB: atom count, mean/std radius, shell occupancy at 4/6/8 A, per-axis
    spread. That encodes pocket SIZE. It cannot express "there is a hydrophobic subpocket 6 A
    along +x with room for a phenyl", which is the only thing the pocket could usefully say.
  * TARGETS were INPUT-DETERMINED: heavy_delta is mostly regression-to-the-mean on the hit's own
    size; warhead_swap is chemotype prior. A 2D fingerprint reached R2 0.15 on warhead_swap with
    NO pocket input at all -- which is the tell. Asking whether a blob improves prediction of
    something the hit already determines is a test that cannot come out positive.

WHAT v2 DOES INSTEAD:
  * TARGETS ARE POSE QUANTITIES OF THE ANALOGUE, measured in the HIT's reaction frame. We hold
    both crystal structures, so we can ask: given the hit and its pocket, WHERE does the analogue
    put its atoms? Centroid displacement along each frame axis and maximum reach are things a 2D
    fingerprint of the hit cannot know and the pocket must constrain.
  * FEATURES ARE DIRECTIONAL: occupancy per (octant x shell x residue-class). 8 octants of the
    reaction frame, 3 shells, 4 residue classes = 96 cells, plus per-octant free depth. This can
    express "room along +x, wall along -z".

GATE unchanged: R2(2D+3D) - R2(2D) >= 0.15, leave-Mpro-out, grouped inner lambda selection.
"""
from __future__ import annotations
import os, sys, json, zlib, argparse, collections
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdkit import Chem, RDLogger                                    # noqa: E402
from rdkit.Chem import AllChem, DataStructs                         # noqa: E402
RDLogger.DisableLog('rdApp.*')
from run_gates import ridge_cv                                      # noqa: E402

MPRO = 'P0DTD1'


def hash_fold(pid, k=4):
    """Stable protein -> fold map. Python 3 salts hash() per process, so using it would make the
    split irreproducible between runs; crc32 over the id is deterministic across processes."""
    return zlib.crc32(str(pid).encode()) % k
HYDROPHOBIC = {'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PRO', 'GLY', 'CYS'}
AROMATIC = {'PHE', 'TYR', 'TRP', 'HIS'}
CHARGED = {'ASP', 'GLU', 'LYS', 'ARG'}
SHELLS = (4.0, 7.0, 10.0)


def res_class(r):
    if r in AROMATIC:
        return 1
    if r in CHARGED:
        return 2
    if r in HYDROPHOBIC:
        return 0
    return 3                                    # polar / other


def pocket_features(pk):
    """96 occupancy cells (8 octants x 3 shells x 4 residue classes) + 8 free-depth values.

    Free depth per octant = the distance to the NEAREST atom in that octant, i.e. how far a
    substituent could grow before hitting the wall. That is the quantity a medicinal chemist
    actually reads off a pocket, and it is exactly what the blob featurisation destroyed.
    """
    occ = np.zeros((8, len(SHELLS), 4), np.float32)
    near = np.full(8, 12.0, np.float32)
    for p in pk:
        x, y, z = p['xyz']
        r = (x*x + y*y + z*z) ** 0.5
        o = (1 if x >= 0 else 0) + 2*(1 if y >= 0 else 0) + 4*(1 if z >= 0 else 0)
        c = res_class(p.get('res', ''))
        for si, s in enumerate(SHELLS):
            if r <= s:
                occ[o, si, c] += 1.0
                break
        if r < near[o]:
            near[o] = r
    return np.concatenate([occ.ravel(), near])


def analogue_pose_targets(ca, cb):
    """Pose of the ANALOGUE expressed in ITS OWN reaction frame, vs the hit in the hit's frame.

    Both frames are anchored on the same chemistry (electrophile at origin, attack vector = +z),
    so the two are directly comparable: a difference means the analogue genuinely places atoms
    somewhere the hit did not.
    """
    a = np.array([t['xyz'] for t in ca.get('ligand_atoms', [])], float)
    b = np.array([t['xyz'] for t in cb.get('ligand_atoms', [])], float)
    if len(a) < 3 or len(b) < 3:
        return None
    da = b.mean(0) - a.mean(0)
    reach = float(np.linalg.norm(b, axis=1).max() - np.linalg.norm(a, axis=1).max())
    return {'d_centroid_x': float(da[0]), 'd_centroid_y': float(da[1]),
            'd_centroid_z': float(da[2]), 'd_max_reach': reach}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cdl', default='data/cdl.jsonl')
    ap.add_argument('--complexes', default='data/complexes.jsonl')
    ap.add_argument('--nbits', type=int, default=512)
    ap.add_argument('--out', default='results/gates/G3_v2.json')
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
        tg = analogue_pose_targets(ca, cb)
        if tg is None:
            skipped['no_pose'] += 1; continue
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
        # PROTEIN-DISJOINT FOLDS. The previous line assigned non-Mpro folds by ROW INDEX
        # (len(grp) % 5), so the SAME protein sat in train and test for four of the five folds and
        # the reported delta was inflated by within-protein leakage. Mpro was correctly its own
        # fold, so only the Mpro column was ever sound. Folds are now keyed on the PROTEIN id,
        # which is what "leave-Mpro-out with grouped inner selection" required all along.
        pid = r.get('protein')
        grp.append(MPRO if pid == MPRO else 'other_%d' % hash_fold(pid))

    print('G3 v2  rows %d  (Mpro %d)  skipped %s'
          % (len(X2), sum(1 for g in grp if g == MPRO), dict(skipped)))
    print('  2D features %d   2D+3D features %d  (+%d directional pocket cells)'
          % (len(X2[0]), len(X3[0]), len(X3[0]) - len(X2[0])))
    out = {'n': len(X2), 'gate_delta': 0.15, 'targets': {}}
    print('\n  %-16s %10s %12s %10s  %s'
          % ('target', 'R2(2D)', 'R2(2D+3D)', 'delta', 'verdict'))
    for tgt, y in ys.items():
        r2 = ridge_cv(X2, y, grp); r3 = ridge_cv(X3, y, grp)
        d = r3 - r2
        v = 'PASS' if d >= 0.15 else 'fail'
        out['targets'][tgt] = {'R2_2D': round(r2, 4), 'R2_2D_plus_3D': round(r3, 4),
                               'delta': round(d, 4), 'verdict': v}
        print('  %-16s %10.4f %12.4f %10.4f  %s' % (tgt, r2, r3, d, v))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=2)
    best = max(v['delta'] for v in out['targets'].values())
    print('\nbest delta %+.4f vs gate %.2f -> %s'
          % (best, 0.15, 'POCKET CARRIES SIGNAL' if best >= 0.15 else 'still null'))
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
