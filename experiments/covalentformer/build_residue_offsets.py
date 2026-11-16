#!/usr/bin/env python
"""Calibrate one residue-numbering offset per target, and write it as an auditable table.

WHY THERE IS AN OFFSET AT ALL. Medicinal chemists do not number by UniProt. Whole fields have a
legacy convention and keep it for comparability with thirty years of prior papers:

  serine proteases   chymotrypsin numbering. Ser195 is THE catalytic serine in every protease
                     paper ever written; in factor X's UniProt sequence that residue is 419.
  neuraminidase      N2 subtype numbering, whatever subtype was actually assayed.
  acetylcholinesterase   Torpedo californica numbering.
  nuclear receptors  often the paralogue's numbering (ER-beta papers quoting ER-alpha positions).

Our cofolds are numbered 1..N along the canonical sequence they were folded from -- verified:
245 of 255 place onto that sequence at offset 0. So the mismatch is entirely on the paper's side
and a single integer per target reconciles it.

HOW THE OFFSET IS ACCEPTED. Scanned per target, and taken only when it
  (a) explains at least `--min-frac` of that target's clashing mentions, AND
  (b) puts at least `--min-pocket-frac` of those inside `--pocket` angstrom of the ligand.
The pocket test is the one that matters. With 20 amino acids a random shift matches one claim in
twenty by chance, so identity agreement alone is numerology -- 5-HT1A finds a shift that matches
8 of 8 amino acids and places only 2 of them anywhere near the ligand, and is correctly refused.

Peptide-ligand rows are excluded before the scan. When the ligand is a 20-residue peptide, "the
Ile5-Thr7 domain" is a span of the LIGAND, and feeding those into an offset fit would fit noise.

    python experiments/covalentformer/build_residue_offsets.py --out data/pocketpair_lit/residue_offsets.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

from qa_renumber_by_alignment import chain_a, cited  # noqa: E402


def peptide_filter():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    patt = Chem.MolFromSmarts('[NX3][CX4H1,CX4H2][CX3](=O)[NX3]')
    cache = {}

    def is_peptide(smi, min_units=5):
        if smi not in cache:
            m = Chem.MolFromSmiles(smi or '')
            cache[smi] = bool(m) and len(m.GetSubstructMatches(patt)) >= min_units
        return cache[smi]
    return is_peptide


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='data/pocketpair_lit')
    ap.add_argument('--corpus', default='sft_pocket_9k.jsonl')
    ap.add_argument('--out', default='data/pocketpair_lit/residue_offsets.json')
    ap.add_argument('--cap', type=int, default=600)
    ap.add_argument('--pocket', type=float, default=5.0)
    ap.add_argument('--min-mentions', dest='min_mentions', type=int, default=3)
    ap.add_argument('--min-frac', dest='min_frac', type=float, default=0.6)
    ap.add_argument('--min-pocket-frac', dest='min_pocket_frac', type=float, default=0.6)
    a = ap.parse_args()

    is_peptide = peptide_filter()
    rows = [r for r in (json.loads(l) for l in open(os.path.join(ROOT, a.dir, a.corpus)))
            if r.get('split') in ('train', 'val') and cited(r.get('sentence'))]

    poses = {}
    for p in glob.glob(os.path.join(ROOT, 'data/complexes/*/*/*/*/predictions/*/*_model_0.cif')):
        job = os.path.basename(p)[:-len('_model_0.cif')]
        if '__' in job:
            poses.setdefault(tuple(job.split('__', 1)), p)
    con = sqlite3.connect(os.path.join(ROOT, 'data/chembl_db/chembl/36/chembl_36.db'))
    want, ids = sorted({r['input_smiles'] for r in rows}), {}
    for i in range(0, len(want), 900):
        c = want[i:i + 900]
        for smi, cid in con.execute(
                'SELECT cs.canonical_smiles, md.chembl_id FROM compound_structures cs '
                'JOIN molecule_dictionary md USING (molregno) '
                'WHERE cs.canonical_smiles IN (%s)' % ','.join('?' * len(c)), c):
            ids.setdefault(smi, cid)

    cache, clash, names, seen = {}, collections.defaultdict(list), {}, collections.Counter()
    for r in rows:
        if is_peptide(r['input_smiles']):
            continue
        cif = poses.get((ids.get(r['input_smiles']), r.get('target_chembl_id')))
        if not cif:
            continue
        if cif not in cache:
            try:
                cache[cif] = chain_a(cif)
            except Exception:
                cache[cif] = None
        if not cache[cif]:
            continue
        _, _, name, _ = cache[cif]
        names[r['target_chembl_id']] = r.get('target')
        for num, waa in cited(r['sentence']).items():
            seen[r['target_chembl_id']] += 1
            if name.get(num) != waa:
                clash[r['target_chembl_id']].append((num, waa, cif))

    table, rejected = {}, []
    for t, items in clash.items():
        if len(items) < a.min_mentions:
            continue
        best = {'k': 0, 'explained': 0, 'in_pocket': 0}
        for k in range(-a.cap, a.cap + 1):
            if k == 0:
                continue
            hit = pk = 0
            for num, waa, cif in items:
                _, _, name, dist = cache[cif]
                if name.get(num + k) == waa:
                    hit += 1
                    if dist.get(num + k, 1e9) <= a.pocket:
                        pk += 1
            if (pk, hit) > (best['in_pocket'], best['explained']):
                best = {'k': k, 'explained': hit, 'in_pocket': pk}
        rec = {'target': names.get(t), 'offset': best['k'], 'clashing_mentions': len(items),
               'explained': best['explained'], 'in_pocket': best['in_pocket'],
               'frac_explained': round(best['explained'] / len(items), 3),
               'frac_in_pocket': round(best['in_pocket'] / len(items), 3)}
        if (rec['frac_explained'] >= a.min_frac and rec['frac_in_pocket'] >= a.min_pocket_frac):
            table[t] = rec
        else:
            rejected.append(rec)

    gain = sum(v['in_pocket'] for v in table.values())
    allc = sum(len(v) for v in clash.values())
    print('targets with >=%d clashing mentions: %d' % (a.min_mentions, len(clash)))
    print('offsets accepted: %d | rejected: %d' % (len(table), len(rejected)))
    print('clashing mentions: %d -> rescued into the pocket: %d (%.0f%%)'
          % (allc, gain, 100.0 * gain / max(1, allc)))
    print('\n%-14s %-40s %6s %6s %7s' % ('target', 'name', 'offset', 'n', 'rescued'))
    for t, v in sorted(table.items(), key=lambda kv: -kv[1]['in_pocket']):
        print('%-14s %-40s %+6d %6d %7d' % (t, str(v['target'])[:40], v['offset'],
                                            v['clashing_mentions'], v['in_pocket']))
    if rejected:
        print('\nREFUSED (a shift that matches amino acids but not the pocket is numerology):')
        for v in sorted(rejected, key=lambda x: -x['clashing_mentions'])[:8]:
            print('  %-40s offset %+5d  explained %.0f%%  in pocket %.0f%%'
                  % (str(v['target'])[:40], v['offset'], 100 * v['frac_explained'],
                     100 * v['frac_in_pocket']))

    path = os.path.join(ROOT, a.out)
    json.dump({'pocket_angstrom': a.pocket, 'min_frac': a.min_frac,
               'min_pocket_frac': a.min_pocket_frac, 'offsets': table,
               'refused': rejected}, open(path, 'w'), indent=1)
    print('\nwrote %s' % path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
