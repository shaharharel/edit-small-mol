#!/usr/bin/env python
"""Is the model replacing R-groups or hopping scaffolds -- and did the training data teach it that?

The mol1 cohort showed edits bounded at +-6 heavy atoms out of 24, median 2, with the warhead and
chassis retained in 94% of gate survivors. The one-step gate is NOT responsible: it never binds
(identical pass counts at budget 6, 10, 15 and 20). So the bound comes from the model, and the
question is whether it came from the corpus.

WHAT IS MEASURED, per (input -> analogue) pair, identically for generations and for training pairs
so the two distributions are directly comparable:

    d_heavy          analogue heavy atoms - input heavy atoms
    tanimoto         Morgan r2 2048 bit, analogue vs input
    murcko_same      identical Bemis-Murcko scaffold SMILES
    murcko_generic   identical element- and bond-order-flattened Murcko skeleton. This is the
                     scaffold-hop test proper: a true hop changes the skeleton, an R-group swap
                     cannot.
    n_rings_delta    ring count change
    ring_systems     number of distinct ring systems, and whether it changed
    mcs_frac         MCS heavy atoms / input heavy atoms -- how much of the input survives
    edit_in_ring     does any atom NOT in the MCS belong to a ring? An R-group replacement edits
                     acyclic substituents; touching ring atoms is the first sign of a real hop.

A scaffold HOP is declared only when `murcko_generic` differs. Changing an imidazole for a pyridine
alters `murcko_same` but not the skeleton, and calling that a hop is how a generator gets credit for
novelty it did not produce.

Cohorts are discovered from the jsonl/json generation dumps and from the SFT corpora, so adding an
arm later needs no code change.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
V6 = os.path.join(HERE, 'v6')


def _rd():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, rdFMCS
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    return Chem, AllChem, rdFMCS, MurckoScaffold


def pair_metrics(inp_smi, gen_smi, mcs_timeout=5):
    Chem, AllChem, rdFMCS, Murcko = _rd()
    a, b = Chem.MolFromSmiles(inp_smi), Chem.MolFromSmiles(gen_smi)
    if a is None or b is None:
        return None
    out = {'d_heavy': b.GetNumHeavyAtoms() - a.GetNumHeavyAtoms(),
           'n_heavy_in': a.GetNumHeavyAtoms(), 'n_heavy_out': b.GetNumHeavyAtoms()}
    from rdkit.Chem import rdFingerprintGenerator as rfg
    g = rfg.GetMorganGenerator(radius=2, fpSize=2048)
    from rdkit import DataStructs
    out['tanimoto'] = DataStructs.TanimotoSimilarity(g.GetFingerprint(a), g.GetFingerprint(b))

    sa = Murcko.GetScaffoldForMol(a)
    sb = Murcko.GetScaffoldForMol(b)
    out['murcko_same'] = Chem.MolToSmiles(sa) == Chem.MolToSmiles(sb)
    try:
        out['murcko_generic_same'] = (Chem.MolToSmiles(Murcko.MakeScaffoldGeneric(sa))
                                      == Chem.MolToSmiles(Murcko.MakeScaffoldGeneric(sb)))
    except Exception:
        out['murcko_generic_same'] = None

    ria, rib = a.GetRingInfo(), b.GetRingInfo()
    out['n_rings_delta'] = rib.NumRings() - ria.NumRings()
    out['n_rings_in'], out['n_rings_out'] = ria.NumRings(), rib.NumRings()

    try:
        r = rdFMCS.FindMCS([a, b], timeout=mcs_timeout, ringMatchesRingOnly=True,
                           completeRingsOnly=True)
        out['mcs_atoms'] = r.numAtoms
        out['mcs_frac'] = r.numAtoms / max(1, a.GetNumHeavyAtoms())
        out['mcs_canceled'] = bool(r.canceled)
        q = Chem.MolFromSmarts(r.smartsString) if r.smartsString else None
        if q is not None:
            hit = set(b.GetSubstructMatch(q))
            outside = [at for at in b.GetAtoms() if at.GetIdx() not in hit]
            out['edit_in_ring'] = any(at.IsInRing() for at in outside)
            out['n_atoms_outside_mcs'] = len(outside)
        else:
            out['edit_in_ring'] = None
    except Exception:
        out['mcs_frac'] = None
        out['edit_in_ring'] = None
    return out


# ------------------------------------------------------------------ cohort loaders

def load_generation_cohorts():
    """(name, [(input_smiles, generated_smiles), ...]) for every generation dump we can find."""
    out = []

    f = os.path.join(V6, 'mol1_funnel.json')
    if os.path.exists(f):
        d = json.load(open(f))
        MOL1 = 'C=CC(=O)N1Cc2cccc(C(=O)Nc3cn(C(C)C)cn3)c2C1'
        rows = [(MOL1, x['smiles']) for x in d.get('kept', []) + d.get('rejected', [])
                if x.get('smiles')]
        out.append(('gen:mol1_unfiltered', rows))

    # the blind judgement cohort: several targets, input travels with each candidate
    key = os.path.join(V6, 'cohort_judgement_KEY_DO_NOT_SHIP.json')
    if os.path.exists(key):
        items = json.load(open(key))['items']
        by_t = collections.defaultdict(list)
        for _i, r in items.items():
            inp = r.get('input_smiles')
            if inp and r.get('smiles'):
                by_t['gen:cohort_%s' % (r.get('target') or 'unknown')].append((inp, r['smiles']))
        out.extend(sorted(by_t.items()))

    for pat, tag in [('programme_gens_v*.jsonl', 'gen:programmes'),
                     ('mol1_gens_vdw.jsonl', 'gen:mol1_vdw')]:
        rows = []
        for p in sorted(glob.glob(os.path.join(V6, pat))):
            for line in open(p):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                inp = r.get('input_smiles')
                gen = r.get('analogue_smiles') or r.get('generated_smiles')
                if inp and gen and gen != inp:
                    rows.append((inp, gen))
        if rows:
            out.append((tag, rows))
    return out


def load_training_corpora(limit):
    """The SFT corpora. The target is the REFERENCE analogue, i.e. what the model was taught to emit."""
    out = []
    for d in sorted(glob.glob(os.path.join(V6, 'sft_out_*'))):
        rows = []
        for fn in ('sft_pocket.jsonl', 'sft_blind.jsonl'):
            p = os.path.join(d, fn)
            if not os.path.exists(p):
                continue
            for line in open(p):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                inp = r.get('input_smiles')
                ana = r.get('analogue_smiles')
                if not (inp and ana):          # fall back to parsing the completion text
                    txt = r.get('completion') or ''
                    m = [x for x in txt.split('SMILES:')[1:]]
                    ana = ana or (m[0].strip().split()[0] if m else None)
                if inp and ana and ana != inp:
                    rows.append((inp, ana))
            if rows:
                break
        if rows:
            out.append(('train:%s' % os.path.basename(d), rows[:limit] if limit else rows))
    return out


def summarise(name, rows, limit, mcs_timeout):
    import numpy as np
    rows = rows[:limit] if limit else rows
    vals = [m for m in (pair_metrics(i, g, mcs_timeout) for i, g in rows) if m]
    if not vals:
        return None
    def arr(k):
        return np.array([v[k] for v in vals if v.get(k) is not None], dtype=float)
    dh, tc, mf = arr('d_heavy'), arr('tanimoto'), arr('mcs_frac')
    gen_same = [v['murcko_generic_same'] for v in vals if v.get('murcko_generic_same') is not None]
    s = {'cohort': name, 'n_pairs': len(vals),
         'd_heavy_median': float(np.median(np.abs(dh))),
         'd_heavy_p99': float(np.percentile(np.abs(dh), 99)),
         'd_heavy_max': float(np.abs(dh).max()),
         'frac_abs_d_gt6': float((np.abs(dh) > 6).mean()),
         'tanimoto_median': float(np.median(tc)) if len(tc) else None,
         'mcs_frac_median': float(np.median(mf)) if len(mf) else None,
         'murcko_same_frac': float(np.mean([v['murcko_same'] for v in vals])),
         'murcko_generic_same_frac': float(np.mean(gen_same)) if gen_same else None,
         'scaffold_hop_frac': float(1 - np.mean(gen_same)) if gen_same else None,
         'ring_count_changed_frac': float(np.mean([v['n_rings_delta'] != 0 for v in vals])),
         'edit_touches_ring_frac': float(np.mean([v['edit_in_ring'] for v in vals
                                                  if v.get('edit_in_ring') is not None]))
         if any(v.get('edit_in_ring') is not None for v in vals) else None}
    return s


def main():
    ap = argparse.ArgumentParser()
    # 0 = no cap. The default WAS 400, which silently truncated every training corpus to
    # its first 400 pairs and produced two wrong results: the g3g4 / g3g4_ether0_v2 /
    # g3g4_intent / g3g4_intent_int_ext arms looked byte-identical (their first 400 rows are
    # identical; the full corpora differ by 4,700 pairs), and the corpus edit-size tail was
    # reported as 6.75% with a max of 14 heavy atoms when the true figures over all 12,654
    # pairs are 7.73% and 52. Capping a DISTRIBUTIONAL comparison is not a speed knob.
    ap.add_argument('--limit', type=int, default=0,
                    help='max pairs per cohort; 0 = all (default)')
    ap.add_argument('--mcs-timeout', type=int, default=5)
    ap.add_argument('--out', default=os.path.join(
        ROOT, 'results/paper_evaluation/sec7_edit_geometry.json'))
    a = ap.parse_args()
    sys.path.insert(0, V6)

    cohorts = load_generation_cohorts() + load_training_corpora(a.limit)
    print('discovered %d cohorts' % len(cohorts), flush=True)
    res = []
    for name, rows in cohorts:
        print('  %-34s %5d pairs ...' % (name, len(rows)), end='', flush=True)
        s = summarise(name, rows, a.limit, a.mcs_timeout)
        if s:
            res.append(s)
            print(' |d|med %.0f  Tc %.2f  MCS %.2f  hop %.1f%%'
                  % (s['d_heavy_median'], s['tanimoto_median'] or -1,
                     s['mcs_frac_median'] or -1, 100 * (s['scaffold_hop_frac'] or 0)), flush=True)
        else:
            print(' no usable pairs', flush=True)

    hdr = ('cohort', 'n', '|dH|med', '|dH|max', '>6', 'Tc', 'MCSfrac', 'murcko=', 'skeleton=',
           'HOP%', 'ringchg', 'editring')
    print('\n%-34s %5s %7s %7s %6s %5s %7s %8s %9s %6s %7s %8s' % hdr)
    for s in res:
        print('%-34s %5d %7.1f %7.0f %5.0f%% %5.2f %7.2f %7.0f%% %8s %5.0f%% %6.0f%% %7s'
              % (s['cohort'], s['n_pairs'], s['d_heavy_median'], s['d_heavy_max'],
                 100 * s['frac_abs_d_gt6'], s['tanimoto_median'] or 0, s['mcs_frac_median'] or 0,
                 100 * s['murcko_same_frac'],
                 ('%.0f%%' % (100 * s['murcko_generic_same_frac']))
                 if s['murcko_generic_same_frac'] is not None else '-',
                 100 * (s['scaffold_hop_frac'] or 0), 100 * s['ring_count_changed_frac'],
                 ('%.0f%%' % (100 * s['edit_touches_ring_frac']))
                 if s['edit_touches_ring_frac'] is not None else '-'))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'cohorts': res, 'limit': a.limit}, open(a.out, 'w'), indent=1)
    print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
