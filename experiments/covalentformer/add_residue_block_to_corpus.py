#!/usr/bin/env python
"""Add the 5 A residue block to an existing SFT corpus, changing nothing else.

POCKET REPRESENTATION IS A MODEL-WIDE CHANGE, NOT A PROPERTY OF ONE DATASET. The block was first
tried inside a literature-corpus rebuild, which tangled it with four other filters and made it
impossible to say what the representation itself was worth. This script isolates it: same rows,
same split, same completion, same instruction -- only the prompt's pocket section differs. Run it
on the 21k and you get the controlled A/B that decides whether the block ships everywhere.

WHAT THE BLOCK IS FOR. The contact table has ONE ROW PER LIGAND HEAVY ATOM and names only that
atom's single nearest protein atom. A residue lining the pocket but never closest to any one atom
cannot appear at any cutoff -- measured over 60 pockets, the table shows 11.5 of the 22.9 residues
actually within 5 A, and widening the table to 5 A only reaches 12.1. The block is the other
projection of the same data, one row per RESIDUE with its closest approach, and reaches 22.9.

    python experiments/covalentformer/add_residue_block_to_corpus.py \
        --in sft_out_potency_21k/sft_pocket.jsonl --out sft_out_21k_block/sft_pocket.jsonl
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
sys.path.insert(0, HERE)

RESP = '### Response:'


def block_for(cif, radius, read_cofold):
    prot, lig = read_cofold(cif)
    if not prot or not lig:
        return None
    near = {}
    for p in prot:
        x, y, z = p['xyz']
        d = min(((x - L['xyz'][0]) ** 2 + (y - L['xyz'][1]) ** 2 + (z - L['xyz'][2]) ** 2) ** .5
                for L in lig)
        if d <= radius:
            k = (p['res'], p['rn'])
            if k not in near or d < near[k]:
                near[k] = d
    if not near:
        return None
    return ('POCKET RESIDUES WITHIN %.1f A of any ligand atom, with closest approach:\n%s\n'
            % (radius, ', '.join('%s%s %.1f' % (k[0], k[1], v)
                                 for k, v in sorted(near.items(), key=lambda kv: kv[1]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--radius', type=float, default=5.0)
    ap.add_argument('--complexes', default='data/complexes')
    a = ap.parse_args()

    from build_w3_pocket_prompts import read_cofold

    poses = {}
    for p in glob.glob(os.path.join(ROOT, a.complexes, '*/*/*/*/predictions/*/*_model_0.cif')):
        job = os.path.basename(p)[:-len('_model_0.cif')]
        poses.setdefault(job, p)
    print('cofold jobs indexed: %d' % len(poses))

    rows = [json.loads(l) for l in open(a.src)]
    cache, tally = {}, collections.Counter()
    out = []
    for r in rows:
        p = r.get('prompt') or ''
        job = (r.get('pair') or '').split('::')[0]
        i = p.find(RESP)
        if r.get('split') not in ('train', 'val') or not job or i < 0:
            tally['passed through unchanged'] += 1
            out.append(r)
            continue
        if job not in cache:
            cif = poses.get(job)
            try:
                cache[job] = block_for(cif, a.radius, read_cofold) if cif else None
            except Exception:
                cache[job] = None
        blk = cache[job]
        if not blk:
            tally['no cofold / no residues -- prompt unchanged'] += 1
            out.append(r)
            continue
        # inserted immediately before "### Response:", so the instruction, the TARGET and INPUT
        # lines and the contact table are all byte-identical to the corpus this is compared against
        r = dict(r)
        r['prompt'] = p[:i] + blk + '\n' + p[i:]
        r['pocket_repr'] = 'table+block%.0fA' % a.radius
        tally['block added'] += 1
        out.append(r)

    os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
    with open(a.dst, 'w') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')
    for k, v in tally.most_common():
        print('  %-44s %6d' % (k, v))
    w0 = [len(r['prompt'].split()) for r in rows if r.get('split') in ('train', 'val')]
    w1 = [len(r['prompt'].split()) for r in out if r.get('split') in ('train', 'val')]
    w0.sort(); w1.sort()
    print('prompt words  median %d -> %d | p95 %d -> %d | max %d -> %d'
          % (w0[len(w0) // 2], w1[len(w1) // 2], w0[int(.95 * len(w0))], w1[int(.95 * len(w1))],
             w0[-1], w1[-1]))
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
