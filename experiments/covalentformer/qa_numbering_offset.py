#!/usr/bin/env python
"""Is the 45% NUMBER CLASH a per-target numbering offset, or is the claim simply wrong?

45% of the residue claims in the PocketPair-literature corpora name a number that exists in the
cofold but carries a DIFFERENT amino acid. Two stories fit that, and they lead opposite ways:

  AN OFFSET. The paper numbers the mature protein or a construct, Boltz numbers the UniProt
  sequence it was given. Then one shift k makes the author's residues land on the right amino
  acids, and the claims are correct -- our table is just mislabelled. Fixable, and worth fixing,
  because it would move ~45% of the mentions back into the supportable band.

  NO OFFSET. The claims scatter, no single k helps, and the mismatch is per-mention: a different
  isoform, a homologue, or an author writing about a protein we did not fold.

This scans k in [-cap, +cap] per target and reports, for each, the best k and how much it buys
over k=0. A shift is only believed when it explains a clear majority of that target's clashes AND
the shifted residues land in the pocket, because a k that merely matches amino-acid identities can
be numerology: with 20 amino acids, a random shift matches 1 claim in 20 by chance.

    python experiments/covalentformer/qa_numbering_offset.py --corpus sft_pocket_9k.jsonl
"""
from __future__ import annotations

import argparse
import collections
import glob
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
AA3 = ('Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val').split()
AA = {a.upper() for a in AA3}
RES_RE = re.compile(r'\b(%s)[\s\-]?(\d{1,4})\b' % '|'.join(AA3 + [a.upper() for a in AA3]), re.I)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', default='sft_pocket_9k.jsonl')
    ap.add_argument('--dir', default='data/pocketpair_lit')
    ap.add_argument('--cap', type=int, default=60)
    ap.add_argument('--near', type=float, default=8.0)
    a = ap.parse_args()

    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    w3 = load(os.path.join(HERE, 'build_w3_pocket_prompts.py'), 'w3pp')

    rows = [json.loads(l) for l in open(os.path.join(ROOT, a.dir, a.corpus))]
    used = [r for r in rows if r.get('verdict') != 'REJECT' and r.get('split') in ('train', 'val')]

    pose = {}
    for p in glob.glob(os.path.join(ROOT, 'data/complexes/*/*/*/*/predictions/*/*_model_0.cif')):
        job = os.path.basename(p)[:-len('_model_0.cif')]
        if '__' in job:
            anchor, tgt = job.split('__', 1)
            pose.setdefault((anchor, tgt), p)
    import sqlite3
    con = sqlite3.connect(os.path.join(ROOT, 'data/chembl_db/chembl/36/chembl_36.db'))
    idmap = {}
    want = sorted({r['input_smiles'] for r in used})
    for i in range(0, len(want), 900):
        c = want[i:i + 900]
        for smi, cid in con.execute(
                'SELECT cs.canonical_smiles, md.chembl_id FROM compound_structures cs '
                'JOIN molecule_dictionary md USING (molregno) '
                'WHERE cs.canonical_smiles IN (%s)' % ','.join('?' * len(c)), c):
            idmap.setdefault(smi, cid)

    geo = {}

    def geometry(cif):
        if cif not in geo:
            try:
                prot, lig = w3.read_cofold(cif)
            except Exception:
                geo[cif] = None
                return None
            lxyz = [L['xyz'] for L in lig]
            present, dist = {}, {}
            for p in prot:
                n = int(p['rn'])
                present[n] = p['res'].upper()
                x, y, z = p['xyz']
                d = min(((x - q[0]) ** 2 + (y - q[1]) ** 2 + (z - q[2]) ** 2) ** 0.5
                        for q in lxyz) if lxyz else 1e9
                if n not in dist or d < dist[n]:
                    dist[n] = d
            geo[cif] = (present, dist)
        return geo[cif]

    # clashes, grouped by target: (claimed AA, claimed number, cif)
    clash = collections.defaultdict(list)
    for r in used:
        cif = pose.get((idmap.get(r['input_smiles']), r.get('target_chembl_id')))
        if not cif:
            continue
        g = geometry(cif)
        if not g:
            continue
        present, _ = g
        for m in RES_RE.finditer(r['sentence'] or ''):
            aa, n = m.group(1).upper(), int(m.group(2))
            if aa not in AA:
                continue
            if present.get(n) == aa:
                continue                      # resolves directly; not a clash
            if n not in present:
                continue                      # absent, a different problem
            clash[(r.get('target_chembl_id'), r['target'])].append((aa, n, cif))

    tot = sum(len(v) for v in clash.values())
    print('%s: %d clashing mentions over %d targets, scanning k in [-%d, +%d]'
          % (a.corpus, tot, len(clash), a.cap, a.cap))

    rescued, believed = 0, []
    print('\n%-40s %6s %5s %6s %8s %7s' % ('target', 'clash', 'bestk', 'match', 'frac', '<=8A'))
    for (tid, tname), items in sorted(clash.items(), key=lambda kv: -len(kv[1])):
        best = (0, 0, 0)
        for k in range(-a.cap, a.cap + 1):
            if k == 0:
                continue
            hit = near = 0
            for aa, n, cif in items:
                present, dist = geometry(cif)
                if present.get(n + k) == aa:
                    hit += 1
                    if dist.get(n + k, 1e9) <= a.near:
                        near += 1
            if hit > best[1]:
                best = (k, hit, near)
        k, hit, near = best
        frac = hit / float(len(items))
        # BELIEVED only when one shift explains most of the target's clashes and the shifted
        # residues are actually in the site. Either half alone is numerology.
        ok = frac >= 0.6 and len(items) >= 3 and near >= max(1, int(0.5 * hit))
        if len(items) >= 3:
            print('%-40s %6d %5d %6d %7.0f%% %7d %s'
                  % ((tname or tid)[:40], len(items), k, hit, 100 * frac, near,
                     'BELIEVED' if ok else ''))
        if ok:
            rescued += hit
            believed.append({'target_chembl_id': tid, 'target': tname, 'offset': k,
                             'clashes': len(items), 'explained': hit, 'in_pocket': near})

    print('\n%d targets carry a believable offset; it would rescue %d of %d clashing mentions '
          '(%.1f%%)' % (len(believed), rescued, tot, 100.0 * rescued / max(1, tot)))
    out = os.path.join(ROOT, a.dir, a.corpus.replace('.jsonl', '.offsets.json'))
    json.dump({'believed': believed, 'clashing_mentions': tot, 'rescued': rescued,
               'cap': a.cap, 'near_A': a.near}, open(out, 'w'), indent=1)
    print('wrote %s' % out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
