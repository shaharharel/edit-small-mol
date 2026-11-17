#!/usr/bin/env python
"""Build the 56-d lateral pocket vector for ZAP70-Cys346 from a cofold POSE + the pocket PDB.

WHY THIS EXISTS. I told the user ZAP70 was "structurally blocked" because the ChEMBL actives have
no pocket. That was WRONG and they caught it. The pocket is on disk (zap70_pocket_cys346.pdb,
249 atoms, CYS346 SG at 18.888 -3.650 -29.979) and 1,018 Cys346 pose SDFs exist. What the model
actually consumes is a 56-d vector in a LIGAND-SPECIFIC REACTION FRAME, so it needs a pose, not a
new protein -- and poses we have.

THE FRAME, identical in construction to build_covrxn_features.py so the vector is comparable to
what the model was trained on:
    origin = the ligand's ELECTROPHILE atom (the warhead carbon that attacks)
    +z     = unit vector from electrophile toward CYS346 SG      (the attack direction)
    x,y    = any orthonormal completion; the featuriser only uses LATERAL quadrant signs and
             |z| sign, both of which are invariant to the x/y choice up to quadrant relabelling.
Pocket atoms are then expressed in that frame and passed to the SAME pocket_lateral() producer.

WHAT IS NOT ASSUMED. Three guards, because a silently wrong frame would produce a plausible-looking
56-d vector that means nothing:
  1. CYS346 SG must be found by name+resnum, not by position in the file. FATAL if absent.
  2. The electrophile must be a real atom of the pose, chosen by SMARTS, and its distance to SG is
     printed. A covalent warhead should sit a few Angstrom from the nucleophile; tens of Angstrom
     means the pose is not in the reaction geometry and the row must be dropped, not featurised.
  3. THE OUT-OF-DISTRIBUTION CHECK. The emitted vector is compared, dimension by dimension, to the
     distribution of the 2,360 TRAINING pocket vectors. If ZAP70 sits far outside that range the
     model is extrapolating and any ZAP70 number is not interpretable -- that has to be known
     BEFORE generating, not explained afterwards.

DEPRECATED-DIRECTORY HAZARD, named because I nearly walked into it: data/boltz_poses also holds
_DEPRECATED_cys560_* trees. Cys560 is a DIFFERENT cysteine. Mixing them would silently featurise
the wrong reaction site. This script takes explicit paths and never globs across that directory.
"""
from __future__ import annotations
import os, sys, json, math, argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'stage0'))
from build_covrxn_features import pocket_lateral            # the SAME producer, not a copy

from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

# Electrophilic carbon patterns, ordered most-specific first. The matched atom index 0 is the
# carbon that undergoes attack.
ELECTROPHILES = [
    ('acrylamide',      Chem.MolFromSmarts('[CH2]=[CH]C(=O)[NX3]')),
    ('vinyl_sulfone',   Chem.MolFromSmarts('[CH2]=[CH]S(=O)(=O)')),
    ('chloroacetamide', Chem.MolFromSmarts('[CH2](Cl)C(=O)[NX3]')),
    ('nitrile',         Chem.MolFromSmarts('[CX2]#[NX1]')),
    ('epoxide',         Chem.MolFromSmarts('C1OC1')),
]


def read_pocket_pdb(path):
    """Return [(res3, np.array(xyz)), ...], the CYS346 SG coordinate, and its CB.

    CB is needed for the REACTION vector, not the pocket vector: the trained rxn features are
    angle(elec, SG, CB) and dihedral(nbr, elec, SG, CB), both of which reference it.
    """
    atoms, sg, cb = [], None, None
    for l in open(path):
        if not l.startswith(('ATOM', 'HETATM')):
            continue
        name = l[12:16].strip(); res = l[17:20].strip(); resi = l[22:26].strip()
        xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        atoms.append((res, xyz))
        if res == 'CYS' and resi == '346':
            if name == 'SG':
                sg = xyz
            elif name == 'CB':
                cb = xyz
    if sg is None:
        sys.exit('FATAL: CYS346 SG not found in %s. The reaction frame cannot be built without '
                 'the nucleophile atom; refusing to emit a vector.' % path)
    if cb is None:
        sys.exit('FATAL: CYS346 CB not found in %s. The reaction geometry (angle/dihedral) is '
                 'defined against CB; refusing to emit a vector with a fabricated one.' % path)
    return atoms, sg, cb


def _angle(a, b, c):
    """Angle at b, in degrees."""
    u = a - b; v = c - b
    cosv = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosv))))


def _dihedral(p0, p1, p2, p3):
    """Standard IUPAC dihedral p0-p1-p2-p3, in degrees."""
    b0 = p0 - p1; b1 = p2 - p1; b2 = p3 - p2
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    x = float(np.dot(v, w)); y = float(np.dot(np.cross(b1n, v), w))
    return math.degrees(math.atan2(y, x))


def rxn_geometry(mol, elec_idx, elec_xyz, sg, cb):
    """angle(elec,SG,CB) and dihedral(nbr,elec,SG,CB) from the POSE -- measured, not invented.

    WHY THIS EXISTS. My first version of the ZAP70 builder set both validity flags to 0, i.e.
    "geometry unknown", on the reasoning that we had no crystal structure. That was wrong twice:
    the pose IS the geometry, and 0.0% of the 2,360 training rows carry a zero flag, so
    "unknown" is an input the model has never once seen. A pose at 1.85 A from SG is exactly the
    formed-bond geometry these features were built to describe.
    """
    conf = mol.GetConformer()
    nbrs = [n.GetIdx() for n in mol.GetAtomWithIdx(elec_idx).GetNeighbors()
            if n.GetAtomicNum() > 1]
    if not nbrs:
        return None, None
    p = conf.GetAtomPosition(min(nbrs))       # deterministic choice: lowest heavy-atom index
    nbr = np.array([p.x, p.y, p.z])
    return _angle(elec_xyz, sg, cb), _dihedral(nbr, elec_xyz, sg, cb)


def electrophile_xyz(mol):
    """The attacking carbon of the pose, by SMARTS. Returns (name, idx, xyz) or (None,None,None)."""
    conf = mol.GetConformer()
    for name, patt in ELECTROPHILES:
        if patt is None:
            continue
        m = mol.GetSubstructMatch(patt)
        if m:
            p = conf.GetAtomPosition(m[0])
            return name, m[0], np.array([p.x, p.y, p.z])
    return None, None, None


def frame_vector(pocket_atoms, elec_xyz, sg_xyz):
    """Express pocket atoms in the reaction frame and run the standard featuriser."""
    z = sg_xyz - elec_xyz
    d = float(np.linalg.norm(z))
    if d < 1e-6:
        return None, d
    z = z / d
    # any orthonormal completion
    tmp = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(tmp, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])                      # rows are the frame axes
    pk = [{'res': res, 'xyz': (R @ (xyz - elec_xyz)).tolist()} for res, xyz in pocket_atoms]
    return pocket_lateral(pk), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pocket-pdb', required=True)
    ap.add_argument('--pose-sdf', required=True, help='3D ligand pose in the SAME frame as the PDB')
    ap.add_argument('--train', default='data/covrxn_clean2/train.jsonl',
                    help='training rows, for the out-of-distribution check')
    ap.add_argument('--max-d', type=float, default=12.0,
                    help='max electrophile->SG distance (A) to accept a pose as reactive')
    ap.add_argument('--require-angle-in-train', action='store_true',
                    help='DROP poses whose attack angle is outside the training 1-99th percentile')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    atoms, sg, cb = read_pocket_pdb(a.pocket_pdb)
    print('pocket atoms %d | CYS346 SG %s | CB %s'
          % (len(atoms), np.round(sg, 3).tolist(), np.round(cb, 3).tolist()))

    supp = Chem.SDMolSupplier(a.pose_sdf, removeHs=False)
    out, kept, dropped = [], 0, 0
    for i, mol in enumerate(supp):
        if mol is None or mol.GetNumConformers() == 0:
            dropped += 1; continue
        name, eidx, ex = electrophile_xyz(mol)
        if ex is None:
            dropped += 1; continue
        vec, d = frame_vector(atoms, ex, sg)
        if vec is None or d > a.max_d:
            dropped += 1; continue
        ang, dih = rxn_geometry(mol, eidx, ex, sg, cb)
        out.append({'idx': i, 'smiles': Chem.MolToSmiles(mol), 'electrophile': name,
                    'd_elec_sg': round(d, 3), 'pocket': [float(x) for x in vec],
                    'angle_elec_nuc_cb': None if ang is None else round(ang, 3),
                    'dihedral_nbr_elec_nuc_cb': None if dih is None else round(dih, 3)})
        kept += 1
    print('poses: kept %d | dropped %d (unparseable, no electrophile, or d>%.1f A)'
          % (kept, dropped, a.max_d))
    if not out:
        sys.exit('FATAL: no pose produced a usable reaction frame.')
    ds = [r['d_elec_sg'] for r in out]
    print('electrophile->SG distance: min %.2f  median %.2f  max %.2f A'
          % (min(ds), sorted(ds)[len(ds) // 2], max(ds)))
    angs = [r['angle_elec_nuc_cb'] for r in out if r['angle_elec_nuc_cb'] is not None]
    dihs = [r['dihedral_nbr_elec_nuc_cb'] for r in out if r['dihedral_nbr_elec_nuc_cb'] is not None]
    if angs:
        print('angle(elec,SG,CB)      : min %.1f  median %.1f  max %.1f deg  (n=%d)'
              % (min(angs), sorted(angs)[len(angs) // 2], max(angs), len(angs)))
    if dihs:
        print('dihedral(nbr,elec,SG,CB): min %.1f  median %.1f  max %.1f deg  (n=%d)'
              % (min(dihs), sorted(dihs)[len(dihs) // 2], max(dihs), len(dihs)))

    # ---- ATTACK-ANGLE CHECK, the guard whose absence let a physically impossible pose through --
    # The distance filter above is NOT sufficient and I learned that the hard way: the
    # constraint-projected poses satisfy d = 1.85 A and simultaneously put the electrophile
    # exactly ANTI to CB through the sulfur (angle ~179 deg). An sp3 thioether sulfur is ~100-105
    # deg, and 0 of 2,360 training rows exceed 170. A pose can be "reactive" by distance and
    # impossible by geometry, so both must be checked before anything is featurised.
    if os.path.exists(a.train) and angs:
        tra = np.array([json.loads(l)['rxn'][15] for l in open(a.train)], dtype=float) * 180.0
        lo, hi = np.percentile(tra, [1, 99])
        inside = [lo <= x <= hi for x in angs]
        print('\nATTACK-ANGLE CHECK vs training (1st-99th pct = %.1f - %.1f deg)' % (lo, hi))
        print('  poses inside : %d of %d (%.0f%%)'
              % (sum(inside), len(inside), 100 * sum(inside) / len(inside)))
        print('  train rows above 170 deg: %d of %d' % (int((tra > 170).sum()), len(tra)))
        if not any(inside):
            print('  *** NO pose has a physically trained attack angle. These poses satisfy the')
            print('      DISTANCE constraint only. Do NOT featurise them as reaction geometry.')
        if a.require_angle_in_train:
            keep = [r for r, k in zip(out, [lo <= (r['angle_elec_nuc_cb'] or -1) <= hi
                                            for r in out]) if k]
            print('  --require-angle-in-train: %d -> %d poses' % (len(out), len(keep)))
            if not keep:
                sys.exit('FATAL: no pose survives the attack-angle filter. Refusing to emit a '
                         'reaction geometry the model has never seen.')
            out = keep

    # ---- OUT-OF-DISTRIBUTION CHECK vs the pockets the model was actually trained on -----------
    if os.path.exists(a.train):
        tr = np.array([json.loads(l)['pocket'] for l in open(a.train)], dtype=float)
        zp = np.array([r['pocket'] for r in out], dtype=float)
        lo, hi = tr.min(0), tr.max(0)
        inside = ((zp >= lo) & (zp <= hi)).mean()
        mu, sd = tr.mean(0), tr.std(0) + 1e-9
        zs = np.abs((zp - mu) / sd)
        print('\nOUT-OF-DISTRIBUTION CHECK vs %d training pockets' % len(tr))
        print('  dims inside the training min/max envelope : %.1f%%' % (100 * inside))
        print('  median |z| across dims                     : %.2f' % float(np.median(zs)))
        print('  dims with |z| > 5 (per pose, mean)          : %.1f of 56'
              % float((zs > 5).sum(1).mean()))
        if inside < 0.80:
            print('  *** WARNING: ZAP70 pockets sit largely OUTSIDE the training envelope. Any')
            print('      ZAP70 generation is EXTRAPOLATION and must be reported as such.')
        else:
            print('  -> within the trained envelope; ZAP70 conditioning is interpolation.')

    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        with open(a.out, 'w') as fo:
            for r in out:
                fo.write(json.dumps(r) + '\n')
        print('\nwrote %s (%d rows)' % (a.out, len(out)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
