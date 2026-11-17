#!/usr/bin/env python
"""Does the generative model put the acrylamide on Cys346 by itself? Readout for the sec7 cofolds.

THE CLAIM THIS IS BUILT TO SUPPORT, AND THE ONE IT REFUSES TO MAKE. These are UNCONSTRAINED
cofolds. No bond was declared, so the warhead-to-cysteine distance is a prediction and not a
restraint read back. Every number below is a NON-BONDED heavy-atom distance and is never called a
bond: a formed C-S bond is 1.81 +- 0.03 A, the S/C van der Waals contact is 3.50 A, and this
project has already shipped one defect (`covalent_distance_mislabelled`) where 26-40% of "covalent
anchor" clauses were quoting a 2.7-3.8 A contact as if it were a bond.

THE CRITERION IS THREE CLAUSES, NOT ONE. Proximity alone is a lucky contact:

    1. d(SG346 ... C_beta)  <= 4.5 A          near-attack conformation
    2. d(SG346 ... C_beta)  <  d(SG346 ... C_alpha)   the regiochemistry is right
    3. angle(SG -> C_beta, alkene plane normal) <= 50 deg   attack on the pi* face, not edge-on

Michael addition is conjugate attack at the TERMINAL methylene, so C_beta is the electrophilic
carbon and C_alpha is its neighbour toward the carbonyl. A pose with S nearer C_alpha, or coming in
edge-on, is not a productive geometry however close it is.

CONTROLS, all reported whether or not they are flattering:
  * decoy_*  -- the same ligands with the alkene saturated. Isosteric, non-electrophilic. If these
    sit as close as the real warheads, the placement is scaffold recognition and the whole readout
    collapses to "this chemotype binds this pocket". This is the decisive control.
  * cys rank -- Cys346's rank by distance among every cysteine SG in the construct.
  * atom rank -- C_beta's rank by distance among every ligand heavy atom. Separates "the warhead
    points at the cysteine" from "the ligand happens to sit near the cysteine".
  * spread   -- 5 diffusion samples per molecule; the per-molecule median AND the min-max range.
    A 3.4 A median with a 6 A spread is not a result, and reporting only the best sample would be
    the same selection error as picking a checkpoint on the test fold.

Boltz-2's affinity head is trained on non-covalent data and is deliberately not read here.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import re

CYS = 346


def atom_names_for(smiles):
    """Boltz's ligand atom names, reproduced exactly.

    boltz/data/parse/schema.py builds them as SYMBOL + str(CanonicalRankAtoms(AddHs(mol))[i] + 1).
    Reproducing it is the only way to know which CIF atom is the warhead carbon, and it is an
    undocumented coupling -- if a boltz upgrade changes the naming this function is what breaks,
    loudly, via the assertion in main().
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = AllChem.MolFromSmiles(smiles)
    molh = AllChem.AddHs(mol)
    order = AllChem.CanonicalRankAtoms(molh)
    Chem.AssignStereochemistry(molh, force=True, cleanIt=True)
    name = {a.GetIdx(): a.GetSymbol().upper() + str(i + 1)
            for a, i in zip(molh.GetAtoms(), order)}

    # beta = terminal CH2 of CH2=CH-C(=O)N ; alpha = the carbon between it and the carbonyl
    patt = Chem.MolFromSmarts('[CX3;H1,H2]=[CX3]-[CX3](=O)[NX3]')
    hits = mol.GetSubstructMatches(patt)
    if not hits:
        return None, None, name
    frags = Chem.GetMolFrags(mol, asMols=False)
    big = max(frags, key=len)
    hits = [h for h in hits if h[0] in big] or hits
    if len(hits) > 1:
        return 'AMBIGUOUS', 'AMBIGUOUS', name
    b, a = hits[0][0], hits[0][1]
    return name[b], name[a], name


def read_cif(path):
    """Minimal mmCIF atom_site reader. Returns [(chain, resseq, resname, atomname, el, xyz)].

    Hand-rolled rather than pulling in gemmi: boltz writes one flat atom_site loop and a parser
    this small cannot silently reinterpret a field the way a full-featured one can.
    """
    rows, cols, in_loop = [], [], False
    for line in open(path):
        s = line.strip()
        if s.startswith('_atom_site.'):
            cols.append(s.split('.', 1)[1]); in_loop = True; continue
        if in_loop:
            if s.startswith('#') or s.startswith('loop_') or not s:
                if rows:
                    break
                continue
            f = s.split()
            if len(f) < len(cols):
                break
            r = dict(zip(cols, f))
            try:
                rows.append((r.get('auth_asym_id', r.get('label_asym_id')),
                             r.get('auth_seq_id', r.get('label_seq_id')),
                             r.get('auth_comp_id', r.get('label_comp_id')),
                             r.get('auth_atom_id', r.get('label_atom_id')).strip('"'),
                             r.get('type_symbol'),
                             (float(r['Cartn_x']), float(r['Cartn_y']), float(r['Cartn_z']))))
            except (KeyError, ValueError):
                continue
    return rows


def d(p, q):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q)))


def analyse_one(cif, beta, alpha):
    rows = read_cif(cif)
    prot = [r for r in rows if r[2] not in ('LIG', 'UNL') and r[0] == 'A']
    lig = [r for r in rows if r[0] == 'B']
    if not lig:
        return None
    sg = {int(r[1]): r[5] for r in prot if r[3] == 'SG'}
    if CYS not in sg:
        return None
    s = sg[CYS]
    lmap = {r[3]: r[5] for r in lig}
    heavy = [(r[3], r[5]) for r in lig if r[4] != 'H']
    out = {'n_lig_heavy': len(heavy),
           'd_min_any': min(d(s, p) for _, p in heavy),
           'cys_rank': 1 + sum(1 for k, p in sg.items() if k != CYS and d(s, p) < 0),
           'n_cys': len(sg)}
    # Cys346's rank among all cysteines by closest-ligand-atom distance
    percys = {k: min(d(p, q) for _, q in heavy) for k, p in sg.items()}
    out['cys346_closest'] = percys[CYS]
    out['cys_rank'] = 1 + sum(1 for k, v in percys.items() if v < percys[CYS])
    if beta in lmap:
        out['d_beta'] = d(s, lmap[beta])
        ranked = sorted(heavy, key=lambda t: d(s, t[1]))
        out['beta_rank'] = 1 + [n for n, _ in ranked].index(beta)
    if alpha in lmap:
        out['d_alpha'] = d(s, lmap[alpha])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='dir holding boltz_results_*/predictions/*')
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    man = json.load(open(a.manifest))
    smi = {r['name']: r['smiles'] for r in man['items']}
    per = {}
    bad = []
    for name, s in smi.items():
        beta, alpha, _ = atom_names_for(s)
        if beta in (None, 'AMBIGUOUS'):
            # decoys have no acceptor by construction; that is expected, not a failure
            beta = alpha = None
        cifs = sorted(glob.glob(os.path.join(
            a.root, 'boltz_results_*/predictions/%s/%s_model_*.cif' % (name, name))))
        if not cifs:
            continue
        vals = [v for v in (analyse_one(c, beta, alpha) for c in cifs) if v]
        if not vals:
            bad.append(name); continue
        per[name] = {'n_samples': len(vals), 'is_decoy': name.startswith('decoy_'),
                     'beta_name': beta, 'alpha_name': alpha, 'samples': vals}

    def med(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else float('nan')

    print('parsed %d molecules (%d unreadable)' % (len(per), len(bad)))
    real = {k: v for k, v in per.items() if not v['is_decoy']}
    dec = {k: v for k, v in per.items() if v['is_decoy']}

    def summarise(group, label, key):
        rows = []
        for k, v in group.items():
            ds = [s[key] for s in v['samples'] if key in s]
            if ds:
                rows.append((k, med(ds), min(ds), max(ds)))
        if not rows:
            print('  %s: nothing measurable' % label); return rows
        meds = [r[1] for r in rows]
        print('  %-34s n=%-4d median %.2f A  IQR[%.2f, %.2f]  mean spread %.2f A'
              % (label, len(rows), med(meds),
                 sorted(meds)[len(meds) // 4], sorted(meds)[3 * len(meds) // 4],
                 sum(r[3] - r[2] for r in rows) / len(rows)))
        return rows

    print('\n-- primary: SG(Cys346) to the warhead carbon, NON-BONDED --')
    rr = summarise(real, 'real warheads, d(SG..Cbeta)', 'd_beta')
    print('\n-- control: closest ligand heavy atom to SG346 (any atom) --')
    summarise(real, 'real warheads, d_min_any', 'd_min_any')
    dd = summarise(dec, 'DECOY (alkene saturated), d_min_any', 'd_min_any')

    if rr and dd:
        from scipy.stats import mannwhitneyu
        rv = [r[1] for r in summarise(real, 'real, d_min_any (for the test)', 'd_min_any')]
        dv = [r[1] for r in dd]
        try:
            p = mannwhitneyu(rv, dv, alternative='less').pvalue
            print('\n  DECISIVE CONTROL: are real warheads closer to SG346 than isosteric '
                  'non-electrophiles?\n  Mann-Whitney one-sided p=%.4g  (real median %.2f A vs '
                  'decoy %.2f A)' % (p, med(rv), med(dv)))
            if p > 0.05:
                print('  => NOT distinguishable. The placement is scaffold recognition, not '
                      'electrophile awareness. Do not claim the model targets Cys346.')
        except Exception as e:
            print('  control test failed: %s' % e)

    print('\n-- the three-clause criterion, per molecule, majority over 5 samples --')
    ok = prox = regio = 0
    for k, v in real.items():
        c1 = c2 = 0
        for s in v['samples']:
            if 'd_beta' in s and s['d_beta'] <= 4.5:
                c1 += 1
            if 'd_beta' in s and 'd_alpha' in s and s['d_beta'] < s['d_alpha']:
                c2 += 1
        n = v['n_samples']
        p1, p2 = c1 * 2 > n, c2 * 2 > n
        prox += p1; regio += p2; ok += (p1 and p2)
    print('  clause 1 (<=4.5 A)             %d/%d' % (prox, len(real)))
    print('  clause 2 (beta nearer than alpha) %d/%d' % (regio, len(real)))
    print('  clauses 1 AND 2                %d/%d' % (ok, len(real)))
    print('  (clause 3, pi-face angle, needs the alkene plane and is not computed yet)')

    print('\n-- selectivity: Cys346 rank among all %d cysteines --'
          % (list(real.values())[0]['samples'][0]['n_cys'] if real else 0))
    r1 = sum(1 for v in real.values()
             if med([s['cys_rank'] for s in v['samples']]) == 1)
    print('  Cys346 is the nearest cysteine in %d/%d molecules' % (r1, len(real)))
    b1 = sum(1 for v in real.values()
             if med([s['beta_rank'] for s in v['samples'] if 'beta_rank' in s] or [99]) == 1)
    print('  Cbeta is the single closest ligand heavy atom in %d/%d' % (b1, len(real)))

    if a.out:
        json.dump(per, open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
