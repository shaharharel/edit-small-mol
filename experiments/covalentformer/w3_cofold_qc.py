#!/usr/bin/env python
"""Did the covalent constraint actually hold in the W3 cofolds, pose by pose?

This is the check sec-7 never got. That run was UNCONSTRAINED and its warheads landed 6.8-15.8 A
from Cys346 -- mol1's own at 7.49 A -- which made every covalent column unreportable. W3's covalent
rows were written with an explicit `constraints: bond` block, so the question is whether Boltz
honoured it. If it did, these prompts can carry a real covalent bond row and the k_inact-style
columns become meaningful for the first time.

Reports, per row and per diffusion sample:
    d_SG        warhead electrophilic atom -> target Cys SG distance
    the SPREAD across the 5 samples, because a constrained mean hides an unconstrained outlier
    ligand ipTM and confidence, to show whether a good distance came with a plausible pose

and ranks the rows by how close their BEST pose is to a bonded geometry (~1.8 A), because that
ranking is what decides which pose each prompt should be built from.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred-dir', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    import gemmi
    man = json.load(open(a.manifest))
    rows = []
    for d in sorted(glob.glob(os.path.join(a.pred_dir, '*'))):
        name = os.path.basename(d)
        rec = man.get(name) or {}
        con = rec.get('constraint') or {}
        cys, lig_atom = con.get('cys'), con.get('ligand_atom')
        if not cys or not lig_atom:
            continue
        per_pose = []
        for cif in sorted(glob.glob(os.path.join(d, '%s_model_*.cif' % name))):
            sample = int(cif.rsplit('_model_', 1)[1].split('.')[0])
            st = gemmi.read_structure(cif)
            sg = lg = None
            for model in st:
                for chain in model:
                    for res in chain:
                        for atom in res:
                            if chain.name == 'A' and res.seqid.num == cys and atom.name == 'SG':
                                sg = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
                            if chain.name == 'B' and atom.name == lig_atom:
                                lg = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
                break
            if sg is None or lg is None:
                per_pose.append({'sample': sample, 'd': None,
                                 'why': 'SG' if sg is None else 'ligand atom %s' % lig_atom})
                continue
            cj = os.path.join(d, 'confidence_%s_model_%d.json' % (name, sample))
            c = json.load(open(cj)) if os.path.exists(cj) else {}
            per_pose.append({'sample': sample, 'd': float(np.linalg.norm(sg - lg)),
                             'iptm': c.get('ligand_iptm'), 'conf': c.get('confidence_score')})
        ds = [p['d'] for p in per_pose if p.get('d') is not None]
        rows.append({'name': name, 'target': rec.get('target'),
                     'programme': rec.get('programme'), 'cys': cys, 'ligand_atom': lig_atom,
                     'reversible': rec.get('reversible_covalent', False),
                     'n_poses': len(per_pose), 'd_min': min(ds) if ds else None,
                     'd_median': float(np.median(ds)) if ds else None,
                     'd_max': max(ds) if ds else None,
                     'spread': (max(ds) - min(ds)) if ds else None,
                     'poses': per_pose})

    ok = [r for r in rows if r['d_min'] is not None]
    print('rows with a constraint and a measurable distance: %d of %d' % (len(ok), len(rows)))
    if ok:
        mins = np.array([r['d_min'] for r in ok])
        meds = np.array([r['d_median'] for r in ok])
        print('BEST pose per row  : min %.2f  median %.2f  max %.2f A'
              % (mins.min(), np.median(mins), mins.max()))
        print('MEDIAN pose per row: min %.2f  median %.2f  max %.2f A'
              % (meds.min(), np.median(meds), meds.max()))
        for lab, thr in (('bonded (<2.2 A)', 2.2), ('near-bonded (<3.0)', 3.0),
                         ('BD window (2.5-5.5)', 5.5), ('loose (<7.0)', 7.0)):
            print('  rows whose BEST pose is %-22s %3d / %d'
                  % (lab, int((mins <= thr).sum()), len(ok)))
        print('\nper row, sorted by best pose:')
        for r in sorted(ok, key=lambda r: r['d_min'])[:30]:
            print('  %-9s %-34s Cys%-5s %-5s best %5.2f  median %5.2f  spread %5.2f  %s'
                  % (r['name'], (r['programme'] or '')[:34], r['cys'], r['ligand_atom'],
                     r['d_min'], r['d_median'], r['spread'],
                     'reversible' if r['reversible'] else ''))
    if a.out:
        json.dump(rows, open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
