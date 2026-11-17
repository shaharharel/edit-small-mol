#!/usr/bin/env python
"""Give the common eval a P2 form, and label which residues only the block could have supplied.

THE BUG THIS FIXES. `lit_common_eval.jsonl` was built for P1 and carries no `POCKET RESIDUES
WITHIN 5.0 A` block -- 0 of its 202 prompts have one. Scoring chemdfm_21k_P2 on it therefore asks
the P2 model to use a section that is not there. Whatever that run reports, it cannot be evidence
about whether the block is used, because the block is absent. The comparison that answers the
question is each arm on ITS OWN prompt form, plus P2 on the P1 form as an ablation.

WHAT MAKES THE UPTAKE MEASURABLE. The 4 A contact table lists one protein atom per LIGAND atom,
so it names about 11.5 residues; the block names every residue within 5 A, about 22.9. The set
difference -- residues that are genuinely in the pocket and genuinely absent from the table -- is
the only place a model can get them from. So each eval row is annotated with three sets:

    table_residues   what the 4 A table names. Available to BOTH arms.
    block_only       within 5 A, not in the table. Available to P2 ONLY, and only in the P2 form.
    (everything else a model names is neither, and is unsupported by its prompt)

A P2 model that is reading the block names block_only residues at a materially higher rate than
P1 does. If both arms name them equally often, P2 is not using the block and its loss advantage
is coming from somewhere else -- which is a result, just not the hoped-for one.

    python experiments/covalentformer/build_p2_eval.py \
        --in data/pocketpair_lit/lit_common_eval.jsonl \
        --out data/pocketpair_lit/lit_common_eval_P2.jsonl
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

RESP = '### Response:'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--radius', type=float, default=5.0)
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    a = ap.parse_args()

    from build_w3_pocket_prompts import read_cofold
    from qa_renumber_by_alignment import AA  # 3-letter standard residues

    rows = [json.loads(l) for l in open(a.src)]
    print('eval rows: %d' % len(rows))

    poses = {}
    for p in glob.glob(os.path.join(ROOT, 'data/complexes/*/*/*/*/predictions/*/*_model_0.cif')):
        job = os.path.basename(p)[:-len('_model_0.cif')]
        if '__' in job:
            poses.setdefault(tuple(job.split('__', 1)), p)
    con = sqlite3.connect(os.path.join(ROOT, a.chembl_db))
    want, ids = sorted({r['input_smiles'] for r in rows}), {}
    for i in range(0, len(want), 900):
        c = want[i:i + 900]
        for smi, cid in con.execute(
                'SELECT cs.canonical_smiles, md.chembl_id FROM compound_structures cs '
                'JOIN molecule_dictionary md USING (molregno) '
                'WHERE cs.canonical_smiles IN (%s)' % ','.join('?' * len(c)), c):
            ids.setdefault(smi, cid)

    def near(cif, radius):
        prot, lig = read_cofold(cif)
        if not prot or not lig:
            return None
        out = {}
        for p in prot:
            if p['res'].upper() not in AA:
                continue
            x, y, z = p['xyz']
            d = min(((x - L['xyz'][0]) ** 2 + (y - L['xyz'][1]) ** 2
                     + (z - L['xyz'][2]) ** 2) ** .5 for L in lig)
            if d <= radius:
                k = '%s%s' % (p['res'], p['rn'])
                out[k] = min(out.get(k, 9.9), round(d, 2))
        return out

    def table_set(prompt):
        """Residues the 4 A table names, read off the prompt itself."""
        s = set()
        for line in prompt.splitlines():
            parts = line.split()
            if len(parts) >= 3 and '.' in parts[2]:
                res = parts[2].split('.')[0]
                if res[:3].upper() in AA:
                    s.add(res)
        return s

    tally = collections.Counter()
    out = []
    for r in rows:
        cif = poses.get((ids.get(r['input_smiles']), r.get('target_chembl_id')))
        r = dict(r)
        tbl = table_set(r['prompt'])
        r['table_residues'] = sorted(tbl)
        if not cif:
            tally['no cofold -- prompt unchanged, no block-only set'] += 1
            r['block_only_residues'] = []
            out.append(r)
            continue
        try:
            n = near(cif, a.radius)
        except Exception:
            n = None
        if not n:
            tally['cofold unreadable'] += 1
            r['block_only_residues'] = []
            out.append(r)
            continue
        blk = ('POCKET RESIDUES WITHIN %.1f A of any ligand atom, with closest approach:\n%s\n'
               % (a.radius, ', '.join('%s %.1f' % (k, v)
                                      for k, v in sorted(n.items(), key=lambda kv: kv[1]))))
        i = r['prompt'].find(RESP)
        r['prompt'] = r['prompt'][:i] + blk + '\n' + r['prompt'][i:]
        r['block_only_residues'] = sorted(set(n) - tbl)
        r['pocket_repr'] = 'table+block%.0fA' % a.radius
        tally['block added'] += 1
        out.append(r)

    with open(a.dst, 'w') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')
    for k, v in tally.most_common():
        print('  %-44s %4d' % (k, v))
    t = [len(r['table_residues']) for r in out]
    b = [len(r['block_only_residues']) for r in out]
    print('residues per prompt: table %.1f | block-only %.1f | total %.1f'
          % (sum(t) / len(t), sum(b) / len(b), (sum(t) + sum(b)) / len(t)))
    print('block-only is %.0f%% of the pocket, and is reachable ONLY from the block'
          % (100.0 * sum(b) / max(1, sum(t) + sum(b))))
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
