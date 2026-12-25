#!/usr/bin/env python3
"""Turn a large multi-sample generation into a coverage curve: exact / series / retrieval at
best-of-N for N = 1, 2, 4, ... up to the budget actually generated.

WHY A CURVE. A single best-of-8 number cannot separate "the model cannot produce this molecule"
from "it produces it rarely". The curve can. A flat curve that stays at the null means the analogue
is not in the model's reachable set at any budget we can afford. A curve that climbs with N means
the molecule IS reachable and the failure is RANKING -- the model cannot tell its good proposal
from its bad ones -- which is a different problem with different fixes (a scorer, a reranker)
than "train R harder".

HOW N IS SUBSAMPLED. For a given N the generations for each row are shuffled with a fixed seed and
the first N taken, repeated --reps times and averaged, so the curve is not an artifact of the order
chunks happened to be concatenated in. Rows with fewer than N generations are skipped AT THAT N
only, and the row count per N is reported -- a curve whose support shrinks at high N is reporting
on a different, smaller set of rows and must not be read as a trend.
"""
import argparse, collections, json, random
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

_C = {}


def canon(s):
    if s in _C:
        return _C[s]
    m = Chem.MolFromSmiles(s) if s else None
    v = Chem.MolToSmiles(m) if m else None
    if len(_C) < 400000:
        _C[s] = v
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True)
    ap.add_argument('--bench', required=True, help='eval_bench.json, for the per-paper series pool')
    ap.add_argument('--reps', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--json', default=None)
    a = ap.parse_args()

    bench = json.load(open(a.bench))
    # series pool per paper, minus the row's own input: the same rule score_bench.py uses.
    # The field is analogue_pool. Reading a key that does not exist yields an empty set and a
    # series rate of exactly 0.00% at every N -- a number that looks like a finding and is a typo.
    pool = {d: {canon(x) for x in p.get('analogue_pool', [])} for d, p in bench['papers'].items()}
    for d, p in bench['papers'].items():
        if not pool[d]:
            raise SystemExit('paper %s has an empty analogue pool: wrong key or wrong bench' % d)

    rows = collections.defaultdict(list)
    meta = {}
    for l in open(a.gens):
        g = json.loads(l)
        k = g['pair']
        rows[k].append(canon(g.get('gen_smiles')))
        if k not in meta:
            meta[k] = (canon(g.get('ref_analogue')), g.get('doc_id'), canon(g.get('input_smiles')))
    budget = min(len(v) for v in rows.values())
    print('rows %d | generations %d | min per row %d'
          % (len(rows), sum(len(v) for v in rows.values()), budget))

    Ns = [n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256) if n <= budget]
    rng = random.Random(a.seed)
    print('%6s %8s %9s %9s %11s' % ('N', 'rows', 'exact%', 'series%', 'retrieval%'))
    out = []
    for N in Ns:
        ex = se = 0.0
        # Retrieval is per PAPER and must be averaged over reps, not maxed across them: taking the
        # max turned "hit in any of 8 reshuffles" into the score, which inflated it towards 100%.
        rep_ret = []
        used = [k for k, v in rows.items() if len(v) >= N]
        docs = {meta[k][1] for k in used}
        for _ in range(a.reps):
            papers_hit = set()
            for k in used:
                ref, doc, inp = meta[k]
                v = rows[k][:]
                rng.shuffle(v)
                take = set(v[:N]) - {None}
                e = ref in take
                s = bool((take & pool.get(doc, set())) - {ref, inp})
                ex += e; se += s
                if e:
                    papers_hit.add(doc)
            rep_ret.append(100.0 * len(papers_hit) / max(1, len(docs)))
        d = a.reps * len(used)
        ret = sum(rep_ret) / len(rep_ret)
        print('%6d %8d %8.2f%% %8.2f%% %10.2f%%' % (N, len(used), 100 * ex / d, 100 * se / d, ret))
        out.append(dict(N=N, rows=len(used), exact=100 * ex / d, series=100 * se / d, retrieval=ret))
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=2)
        print('wrote', a.json)


if __name__ == '__main__':
    main()
