#!/usr/bin/env python
"""SCORE covalent-program leave-one-out by SET MEMBERSHIP, per program, never pooled.

THE RULE THAT MAKES THIS THE RIGHT SCORER. The task is "given member m of program P, propose the
next analogue in the series", so a generation is correct if it equals ANY member of P other than m.
Scoring against the single `analogue` field would be a strictly harder task than the one being
claimed, and would understate every arm by an unknown amount. The query itself is ALWAYS excluded:
echoing the input back is a copy, not a retrieval, and #235 is what happens when a scorer cannot
tell the difference.

WHY PER PROGRAM. Pooling six programs would let BTK (2840 members, 200 queries) and FGFR4 (282
members) contribute equally to a single number while having very different set sizes -- and set
size directly changes the chance of hitting SOMETHING, since a bigger answer set is easier. The
per-program table is the result; the mean of it is not.

THE SET-SIZE CONFOUND, NAMED. |P| - 1 differs 10x across programs, so exact@k is NOT comparable
across rows without noting it. The table prints set_size beside every score for exactly that
reason, and a program's own COPY rate is printed as its floor.
"""
from __future__ import annotations
import os, sys, json, argparse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from score_test_k import canon                                       # noqa: E402  ONE canonicaliser


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', default='results/covprog')
    ap.add_argument('--loo', default='data/covprog_loo')
    ap.add_argument('--prefix', default='M2M')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')

    rows = []
    for fn in sorted(os.listdir(a.gen)):
        if not (fn.startswith(a.prefix) and fn.endswith('.json')):
            continue
        prog = fn[len(a.prefix) + 1:].rsplit('_k', 1)[0]
        mem_p = os.path.join(a.loo, '%s_members.json' % prog)
        if not os.path.exists(mem_p):
            print('  SKIP %s: no member set on disk -- cannot score by membership' % prog)
            continue
        members = {canon(s) for s in json.load(open(mem_p))}
        members.discard(None)
        d = json.load(open(os.path.join(a.gen, fn)))
        recs = d['records']

        n = len(recs)
        hit1 = hitk = copy = 0
        for r in recs:
            q = canon(r['input'])
            # The answer set EXCLUDES the query. Recomputed per row, not once, because the query
            # is a different member each time.
            answers = members - {q}
            gens = r.get('canon_k') or []
            gens = [g if g else None for g in gens]          # order preserved, #239
            if gens and gens[0] in answers:
                hit1 += 1
            if any(g in answers for g in gens if g):
                hitk += 1
            if any(g == q for g in gens if g):
                copy += 1
        rows.append({'program': prog, 'n_queries': n, 'set_size': len(members),
                     'exact_at_1': hit1 / max(n, 1), 'exact_at_10': hitk / max(n, 1),
                     'copy_rate': copy / max(n, 1)})

    print('%-14s %8s %9s %9s %10s %9s' % ('program', 'queries', 'set_size', 'exact@1',
                                          'exact@10', 'copy'))
    print('-' * 64)
    for r in sorted(rows, key=lambda x: -x['exact_at_10']):
        print('%-14s %8d %9d %9.4f %10.4f %9.4f'
              % (r['program'], r['n_queries'], r['set_size'],
                 r['exact_at_1'], r['exact_at_10'], r['copy_rate']))
    print('-' * 64)
    print('ZAP70 reference (same framing, same prior): EXACT 0.3643-0.3750')
    # INTEGER DIVISION HERE PRINTED "1x" FOR A REAL 1.84x SPREAD on the first run -- a wrong number
    # emitted by a producer, which is the exact class of defect this build keeps paying for.
    print('set_size varies %.2fx across programs -- a bigger answer set is EASIER, so read down the'
          % (max(r['set_size'] for r in rows) / max(1.0, min(r['set_size'] for r in rows))
             if rows else 1.0))
    print('column with that in mind. This table is the result; its mean is NOT.')
    if a.out and rows:
        json.dump({'arm': a.prefix, 'programs': rows,
                   'zap70_reference': [0.3643, 0.3750]}, open(a.out, 'w'), indent=1)
        print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
