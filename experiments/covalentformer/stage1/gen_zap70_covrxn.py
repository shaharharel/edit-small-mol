#!/usr/bin/env python
"""Generate a ZAP70 cohort from a CovRXN checkpoint, k samples per seed.

generate_covrxn.py answers a DIFFERENT question (does conditioning change the molecule) and emits
exactly one generation per row. The ZAP70 test is retrieval, so it needs k samples per seed and
the record shape candidate_quality.py consumes: input / ref / gen_smiles_k.

SEEDING. Each of the k draws gets its own torch seed (base + j), so the k samples are genuinely
distinct draws rather than k copies of one. That is not cosmetic: #227 is on the books because a
generation effect flipped sign with seed, and #24 because a best-of-N harness had no torch seed
at all. The seeds used are written into the output.

WHAT THIS DOES NOT DO. It does not score. The reference in the ZAP70 files is the SEED ITSELF,
so exact-match against it measures COPYING, not retrieval; the leave-one-out scoring against the
other 279 actives lives in score_zap70_loo.py and must be run separately.
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'stage0'))
from generate_covrxn import decode, canon, load_model               # noqa: E402  SAME code path
from rdkit import RDLogger                                          # noqa: E402
RDLogger.DisableLog('rdApp.*')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', required=True, help='a zap70_covrxn_p*.jsonl built by build_zap70_eval')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--temp', type=float, default=0.7)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--seed', type=int, default=20260922)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--n', type=int, default=0, help='0 = all rows')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    if a.k > 1 and a.temp <= 0:
        sys.exit('FATAL: --k %d with --temp 0 would return k IDENTICAL greedy decodes and the '
                 'top-k metric would be a k=1 metric wearing a k=%d label.' % (a.k, a.k))

    rows = [json.loads(l) for l in open(a.data)]
    if a.n:
        rows = rows[:a.n]
    print('rows %d | k %d | temp %.2f | ckpt %s' % (len(rows), a.k, a.temp, a.ckpt))

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model, vocab, tok, use_rxn, use_pocket = load_model(a.ckpt, a.device)
    if not (use_rxn or use_pocket):
        print('NOTE: this checkpoint has NO conditioning channel, so the ZAP70 pocket and '
              'reaction vectors cannot reach it. Its cohort is a pure hit-conditioned baseline '
              'and must be labelled as one.')

    gens = [[] for _ in rows]
    seeds = [a.seed + j for j in range(a.k)]
    for j, s in enumerate(seeds):
        for i0 in range(0, len(rows), a.bs):
            chunk = rows[i0:i0 + a.bs]
            rxn = torch.tensor([r['rxn'] for r in chunk], dtype=torch.float)
            pk_ = torch.tensor([r['pocket'] for r in chunk], dtype=torch.float)
            out = decode(model, vocab, tok, chunk, rxn, pk_, a.device, temp=a.temp, seed=s)
            for t, g in zip(range(i0, i0 + len(chunk)), out):
                gens[t].append(g)
        print('  draw %d/%d done (seed %d)' % (j + 1, a.k, s))

    recs = []
    for r, gs in zip(rows, gens):
        recs.append({'input': r['hit'], 'ref': r['analogue'], 'protein': 'ZAP70',
                     'op': r.get('op'), 'chembl': r.get('chembl'), 'pIC50': r.get('pIC50'),
                     'pocket_pose': r.get('pocket_pose'),
                     'gen_smiles_k': gs,
                     'canon_k': [canon(g) for g in gs]})
    nv = sum(1 for r in recs if any(r['canon_k']))
    print('rows with >=1 parseable generation: %d/%d (%.1f%%)'
          % (nv, len(recs), 100.0 * nv / max(len(recs), 1)))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump({'summary': {'ckpt': a.ckpt, 'data': a.data, 'k': a.k, 'temp': a.temp,
                           'seeds': seeds, 'n': len(recs)}, 'records': recs},
              open(a.out, 'w'), indent=1)
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
