#!/usr/bin/env python
"""LEAVE-ONE-OUT QUERIES over the covalent programs, in the shape every generator already eats.

THE QUESTION THIS IS BUILT TO ANSWER, stated before any number exists. The bare Mol2Mol prior
scores 36-37% EXACT on ZAP70 leave-one-out -- far above CovRXN (7-18%) and CovLLM (1.07%). Two
explanations fit that equally well:
  H1  the prior is genuinely excellent at congeneric analogue generation;
  H2  ZAP70's 280 actives are ONE congeneric series (median within-set Tanimoto 0.803) drawn from
      ChEMBL 28, which IS the prior's training set (same-publication, same-Murcko-scaffold pairs at
      T >= 0.5), so it is reciting memorised training pairs.
These make OPPOSITE predictions here. Under H1 the prior should score comparably on BTK, JAK3,
KRAS-G12C, EGFR and Cathepsin-K. Under H2 it should fall sharply, because ten programs cannot all
sit inside its memorised pair set as neatly as one hand-picked series does. The test can fail
either way, which is the point.

THE FRAMING. For each member m of a program P, the query is m and the ANSWER SET is P \\ {m}. A
generation counts as a hit if it equals ANY other member -- that is the honest form of "give me the
next analogue in this series", and it is the same framing ZAP70 was scored under, so the numbers
are comparable to the 36-37% they are being tested against.

THE `analogue` FIELD IS A CONVENIENCE, NOT THE SCORE. Downstream generators want a single `ref`
per row, so each row carries its NEAREST other member. Scoring against that one molecule would be
strictly harder than the real task, so the companion scorer uses SET MEMBERSHIP and this field is
used only for the nn_true column. Stated here because a single-ref score would silently understate
every arm.

CAPPING. Programs are capped to --max-queries by a SEEDED sample, never a prefix: these files are
written in ChEMBL activity order, which correlates with publication and therefore with series, so
rows[:n] would take one sub-series and call it the program.
"""
from __future__ import annotations
import os, sys, json, random, argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='data/covprog')
    ap.add_argument('--out', default='data/covprog_loo')
    ap.add_argument('--max-queries', type=int, default=200)
    ap.add_argument('--min-members', type=int, default=200,
                    help='programs smaller than this are SKIPPED as folds -- my builder called a '
                         '15-molecule program "usable" at a bar of 8, which it is not')
    ap.add_argument('--seed', type=int, default=20260923)
    a = ap.parse_args()

    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    # Morgan r=2 WITH COUNTS -- the same fingerprint the prior was trained under and the same one
    # every other Tanimoto in this build uses. A different fingerprint here would make the
    # comparison to ZAP70's 0.803 meaningless.
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, countSimulation=True)

    os.makedirs(a.out, exist_ok=True)
    manifest = []
    for fn in sorted(os.listdir(a.dir)):
        if not fn.endswith('.jsonl'):
            continue
        prog = fn[:-6]
        rows = [json.loads(l) for l in open(os.path.join(a.dir, fn))]
        mols, fps, smis = [], [], []
        for r in rows:
            m = Chem.MolFromSmiles(r['canon'])
            if m is None:
                continue
            mols.append(m); fps.append(gen.GetCountFingerprint(m)); smis.append(r['canon'])
        n = len(smis)
        if n < a.min_members:
            print('%-14s n=%-5d SKIPPED (< %d members)' % (prog, n, a.min_members))
            continue

        rnd = random.Random(a.seed)
        idx = list(range(n))
        rnd.shuffle(idx)
        idx = idx[:a.max_queries]

        # Within-set similarity, the statistic that decides whether this program is congeneric in
        # the same way ZAP70 is. Reported per program so H2 can be argued from data, not vibes.
        nn_sims, out = [], []
        for i in idx:
            best, bj = -1.0, None
            for j in range(n):
                if j == i:
                    continue
                s = DataStructs.TanimotoSimilarity(fps[i], fps[j])
                if s > best:
                    best, bj = s, j
            if bj is None:
                continue
            nn_sims.append(best)
            out.append({'hit': smis[i], 'analogue': smis[bj], 'program': prog,
                        'protein': prog, 'nn_in_set': best, 'set_size': n})
        med = sorted(nn_sims)[len(nn_sims) // 2] if nn_sims else float('nan')
        with open(os.path.join(a.out, '%s_loo.jsonl' % prog), 'w') as fo:
            for r in out:
                fo.write(json.dumps(r) + '\n')
        # The FULL member set goes beside the queries: the scorer needs P \ {m}, not one ref.
        json.dump(smis, open(os.path.join(a.out, '%s_members.json' % prog), 'w'))
        print('%-14s n=%-5d queries=%-4d median NN-in-set T=%.3f  (ZAP70 was 0.803)'
              % (prog, n, len(out), med))
        manifest.append({'program': prog, 'n_members': n, 'n_queries': len(out),
                         'median_nn_in_set': med})

    json.dump({'programs': manifest, 'seed': a.seed, 'max_queries': a.max_queries,
               'min_members': a.min_members,
               'NOTE': 'score by SET MEMBERSHIP (P minus the query), never against `analogue` alone'},
              open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print('\n%d programs written to %s' % (len(manifest), a.out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
