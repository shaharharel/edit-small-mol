#!/usr/bin/env python
"""Build PocketPair-Stereo-1.5k: the stereoisomer pair set, and its cofold queue.

    python experiments/covalentformer/pocketpair_stereo_build.py --out-dir data/pocketpair_stereo

WHY THIS SET IS WORTH ITS OWN PIPELINE. A stereoisomer pair holds the molecular formula, the
connectivity, the lipophilicity and the heavy-atom count exactly constant -- measured, not adjusted
for: delta clogP is 0.000 on every pair by construction. Whatever potency difference remains can
only come from how the molecule sits in the site. It is the one class of pair in this corpus where
a pocket explanation is not merely preferred but forced, which makes it both the cleanest training
signal for a pocket-conditioned model and the cleanest held-out probe of whether a model has
actually used the pocket: given two molecules a blind model cannot even tell apart, it must score
at chance.

WHY THEY WERE MISSING. w4 selected 4,000 anchors ranked by how many analogues each carried, to
amortise one cofold over many pairs. A compound whose only partner is its own epimer carries a pair
count of one and never survives that ranking. 3,650 within-assay stereoisomer pairs exist; 471
reached w4_pairs.csv. The loss was the ranking, not the chemistry filters -- Tanimoto is 1.0 for a
stereoisomer, delta LipE is positive whenever the gain is, and neither the ionisable-group nor the
chelator filter touches them.

ORIENTATION. The anchor is the WEAKER member, as in w4: it is the molecule the model is shown, so
it is the one whose pocket must be cofolded. For a stereoisomer pair that choice matters more than
usual, because the two molecules differ only in configuration and an unoriented pair would teach
the model nothing about direction.

WHAT IS AND IS NOT FILTERED. The potency floor is kept at 0.5 log, matching w4, so the signal is
above assay noise. The ionisable-group and chelator filters are NOT applied: they exist to catch
pairs whose potency difference comes from a charge-state or coordination change, and neither can
differ between stereoisomers. Pairs are deduplicated unordered, so (A,B) and (B,A) count once.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

YAML = """version: 1
sequences:
  - protein:
      id: A
      sequence: {seq}{msa}
  - ligand:
      id: B
      smiles: '{smi}'
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=os.path.join(ROOT, 'data/overlapping_assays/extracted/shared_pairs_deduped.csv'))
    ap.add_argument('--seqs', default=os.path.join(ROOT, 'data/w4_pairs/w4_target_seqs.json'))
    ap.add_argument('--cif-dir', default=os.path.join(ROOT, 'data/w4_cifs'))
    ap.add_argument('--db', default=os.path.join(ROOT, 'data/chembl_db/chembl/36/chembl_36.db'))
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'data/pocketpair_stereo'))
    ap.add_argument('--min-delta', type=float, default=0.5)
    ap.add_argument('--chunk', type=int, default=50)
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors
    RDLogger.DisableLog('rdApp.*')
    os.makedirs(a.out_dir, exist_ok=True)

    flat_cache, iso_cache = {}, {}

    def flat(s):
        if s not in flat_cache:
            m = Chem.MolFromSmiles(s)
            flat_cache[s] = Chem.MolToSmiles(m, isomericSmiles=False) if m else None
        return flat_cache[s]

    def iso(s):
        if s not in iso_cache:
            m = Chem.MolFromSmiles(s)
            iso_cache[s] = Chem.MolToSmiles(m, isomericSmiles=True) if m else None
        return iso_cache[s]

    funnel = []
    rows = list(csv.DictReader(open(a.pairs)))
    funnel.append(('pairs in source', len(rows)))

    within = [r for r in rows if str(r.get('is_within_assay')).lower() in ('true', '1')]
    funnel.append(('within-assay', len(within)))

    stereo = []
    for r in within:
        A, B = r.get('mol_a'), r.get('mol_b')
        if not (A and B):
            continue
        fa, fb = flat(A), flat(B)
        if fa and fb and fa == fb and iso(A) != iso(B):
            stereo.append(r)
    funnel.append(('stereoisomer pairs', len(stereo)))

    keep = [r for r in stereo if abs(float(r.get('delta', 0) or 0)) >= a.min_delta]
    funnel.append(('|delta| >= %.1f log' % a.min_delta, len(keep)))

    # unordered dedup: (A,B) and (B,A) are one pair
    seen, uniq = set(), []
    for r in keep:
        k = (r.get('target_chembl_id'), tuple(sorted((iso(r['mol_a']), iso(r['mol_b'])))))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    funnel.append(('deduplicated unordered', len(uniq)))

    # ORIENT weak -> strong. value_a / value_b are the measurements behind `delta`.
    out = []
    for r in uniq:
        try:
            va, vb = float(r['value_a']), float(r['value_b'])
        except Exception:
            continue
        if va == vb:
            continue
        if va < vb:
            anc, ana, gain = r['mol_a'], r['mol_b'], vb - va
            aid, bid = r.get('mol_a_id'), r.get('mol_b_id')
        else:
            anc, ana, gain = r['mol_b'], r['mol_a'], va - vb
            aid, bid = r.get('mol_b_id'), r.get('mol_a_id')
        ma, mb = Chem.MolFromSmiles(anc), Chem.MolFromSmiles(ana)
        if ma is None or mb is None:
            continue
        out.append({'anchor_id': aid, 'anchor_smiles': anc,
                    'analogue_id': bid, 'analogue_smiles': ana,
                    'target_chembl_id': r.get('target_chembl_id'),
                    'gain': round(gain, 3),
                    # Recorded rather than assumed: for a true stereoisomer pair both are 0 and any
                    # non-zero value means the pair is not what this file claims it is.
                    'dclogp': round(Crippen.MolLogP(mb) - Crippen.MolLogP(ma), 4),
                    'dhac': mb.GetNumHeavyAtoms() - ma.GetNumHeavyAtoms(),
                    'assay_id_a': r.get('assay_id_a')})
    funnel.append(('oriented weak -> strong', len(out)))

    bad = [r for r in out if abs(r['dclogp']) > 1e-6 or r['dhac'] != 0]
    if bad:
        print('WARNING: %d pair(s) are not constitutionally identical -- investigate' % len(bad))

    pf = os.path.join(a.out_dir, 'pocketpair_stereo_pairs.csv')
    cols = list(out[0]) if out else []
    with open(pf, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(out)

    print('FUNNEL')
    for k, v in funnel:
        print('  %-34s %7d' % (k, v))
    print('\n  wrote %s' % pf)

    # ---- cofold queue: one job per (anchor, target), skipping anything already folded ----
    cifs = set()
    for d, _, fs in os.walk(a.cif_dir):
        for f in fs:
            if f.endswith('_model_0.cif'):
                cifs.add(f[:-len('_model_0.cif')])

    jobs = {}
    for r in out:
        jobs.setdefault((r['anchor_id'], r['target_chembl_id']), []).append(r)

    seqs = json.load(open(a.seqs)) if os.path.exists(a.seqs) else {}
    if not isinstance(seqs, dict):
        seqs = {}

    have, need, noseq = [], [], []
    for (anc, tgt), rs in jobs.items():
        if '%s__%s' % (anc, tgt) in cifs:
            have.append((anc, tgt, rs))
        elif tgt in seqs:
            need.append((anc, tgt, rs))
        else:
            noseq.append((anc, tgt, rs))

    print('\nCOFOLD QUEUE')
    print('  %-34s %7d' % ('anchor-target jobs', len(jobs)))
    print('  %-34s %7d  (%d pairs ready to use now)'
          % ('already cofolded', len(have), sum(len(r) for _, _, r in have)))
    print('  %-34s %7d  (%d pairs)' % ('to cofold, sequence available', len(need),
                                       sum(len(r) for _, _, r in need)))
    print('  %-34s %7d  (%d pairs) -- target sequence missing'
          % ('blocked', len(noseq), sum(len(r) for _, _, r in noseq)))

    # Chunked YAMLs, the layout the w4 driver walks in order.
    qdir = os.path.join(a.out_dir, 'cofold')
    os.makedirs(qdir, exist_ok=True)
    need.sort(key=lambda x: -len(x[2]))          # most pairs per cofold first
    n = 0
    for i, (anc, tgt, rs) in enumerate(need):
        cd = os.path.join(qdir, 'chunk_%03d' % (i // a.chunk))
        os.makedirs(cd, exist_ok=True)
        seq = seqs[tgt]
        if isinstance(seq, dict):
            seq = seq.get('seq')
        if not isinstance(seq, str):
            continue
        with open(os.path.join(cd, '%s__%s.yaml' % (anc, tgt)), 'w') as fh:
            fh.write(YAML.format(seq=seq, msa='', smi=rs[0]['anchor_smiles']))
        n += 1
    print('  wrote %d YAML(s) under %s' % (n, qdir))

    json.dump({'funnel': funnel, 'n_pairs': len(out), 'n_jobs': len(jobs),
               'cofolded': len(have), 'to_cofold': len(need), 'blocked': len(noseq),
               'args': vars(a)},
              open(os.path.join(a.out_dir, 'pocketpair_stereo_selection.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
